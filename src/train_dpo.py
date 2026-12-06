"""LoRA DPO (and optional SFT) fine-tuning script for Qwen3.5-9B on RLHF-V.

Uses QLoRA/LoRA with TRL DPOTrainer to suppress visual hallucinations and
align model responses strictly to image evidence.

AI Attribution: Initial TRL DPO script was drafted with AI assistance and manually debugged
for TRL 1.19.0 API compatibility (top-level `images` schema for DataCollatorForVisionPreference,
`warmup_steps`), plus custom high-contrast VLFeedback Visual-Faithfulness pair curation.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, Features, Image as HFImage, Sequence, Value
from peft import LoraConfig
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer


def decode_pil_image(raw_img: Any, max_edge: int = 768) -> Image.Image:
    """Decode PIL, bytes-dict, or path-dict image and bound max edge resolution."""
    if isinstance(raw_img, Image.Image):
        img = raw_img.convert("RGB")
    elif isinstance(raw_img, dict) and raw_img.get("bytes") is not None:
        img = Image.open(io.BytesIO(raw_img["bytes"])).convert("RGB")
    else:
        img = Image.open(raw_img["path"]).convert("RGB")

    w, h = img.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        img = img.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BICUBIC)
    return img


def build_vlfeedback_records(
    vlfeedback_path: Path,
    max_samples: int = 600,
    seed: int = 42,
    max_edge: int = 768,
) -> list[dict[str, Any]]:
    """Filter VLFeedback for high visual-faithfulness contrast pairs (prioritizing verification prompts)."""
    raw_ds = Dataset.from_parquet(str(vlfeedback_path))
    raw_ds = raw_ds.shuffle(seed=seed)

    yesno_records: list[dict[str, Any]] = []
    other_records: list[dict[str, Any]] = []
    yesno_prefixes = ("is ", "are ", "does ", "do ", "can ", "has ", "have ", "was ", "were ")

    for row in raw_ds:
        prompt_text = (row.get("prompt") or "").strip()
        if not prompt_text or row.get("image") is None:
            continue
        comp = row["completions"]
        resps = comp.get("response", [])
        anns = comp.get("annotations", [])
        scored: list[tuple[int, str]] = []
        for resp, ann in zip(resps, anns):
            if not resp or not ann:
                continue
            vf = ann.get("Visual Faithfulness", {})
            try:
                rating = int(vf.get("Rating", 0))
            except (TypeError, ValueError):
                continue
            clean_resp = resp.strip()
            if 8 <= len(clean_resp) <= 700:
                scored.append((rating, clean_resp))
        if len(scored) < 2:
            continue
        scored.sort(key=lambda x: x[0])
        low_r, rejected_text = scored[0]
        high_r, chosen_text = scored[-1]
        if high_r < 4 or low_r > 2 or (high_r - low_r) < 3 or chosen_text == rejected_text:
            continue

        rec = {
            "images": [decode_pil_image(row["image"], max_edge=max_edge)],
            "prompt": [{"role": "user", "content": prompt_text}],
            "chosen": [{"role": "assistant", "content": chosen_text}],
            "rejected": [{"role": "assistant", "content": rejected_text}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if prompt_text.lower().startswith(yesno_prefixes):
            yesno_records.append(rec)
        else:
            other_records.append(rec)

        if len(yesno_records) >= max_samples and len(other_records) >= max_samples // 2:
            break

    combined = yesno_records[:max_samples]
    if len(combined) < max_samples:
        combined.extend(other_records[: max_samples - len(combined)])
    return combined


def build_hadpo_records(
    hadpo_path: Path,
    max_samples: int = 1500,
    seed: int = 42,
    max_edge: int = 768,
) -> list[dict[str, Any]]:
    """Load HA-DPO binary_qa preference pairs directly from Parquet."""
    ds = Dataset.from_parquet(str(hadpo_path)).shuffle(seed=seed)
    records: list[dict[str, Any]] = []
    for row in ds:
        q = str(row.get("question") or "").strip()
        chosen = str(row.get("chosen") or "").strip()
        rejected = str(row.get("rejected") or "").strip()
        if not q or not chosen or not rejected or chosen == rejected:
            continue
        records.append(
            {
                "images": [decode_pil_image(row["image"], max_edge=max_edge)],
                "prompt": [{"role": "user", "content": q}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        if len(records) >= max_samples:
            break
    return records


def build_rlaif_records(
    rlaif_path: Path,
    max_samples: int = 800,
    seed: int = 42,
    max_edge: int = 768,
) -> list[dict[str, Any]]:
    """Load pre-formatted RLAIF-V pairs from trl-lib/rlaif-v."""
    ds = Dataset.from_parquet(str(rlaif_path)).shuffle(seed=seed)
    records: list[dict[str, Any]] = []
    for row in ds:
        imgs = row.get("images") or []
        if not imgs:
            continue
        p_parts = row["prompt"][0]["content"] if isinstance(row["prompt"], list) else []
        prompt_text = " ".join(x.get("text") or "" for x in p_parts if isinstance(x, dict) and x.get("text")).strip()
        c_parts = row["chosen"][0]["content"] if isinstance(row["chosen"], list) else []
        chosen_text = " ".join(x.get("text") or "" for x in c_parts if isinstance(x, dict) and x.get("text")).strip()
        r_parts = row["rejected"][0]["content"] if isinstance(row["rejected"], list) else []
        rejected_text = " ".join(x.get("text") or "" for x in r_parts if isinstance(x, dict) and x.get("text")).strip()
        if not prompt_text or not chosen_text or not rejected_text or chosen_text == rejected_text:
            continue
        records.append(
            {
                "images": [decode_pil_image(imgs[0], max_edge=max_edge)],
                "prompt": [{"role": "user", "content": prompt_text}],
                "chosen": [{"role": "assistant", "content": chosen_text}],
                "rejected": [{"role": "assistant", "content": rejected_text}],
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        if len(records) >= max_samples:
            break
    return records


def build_chartqa_yesno_records(
    chartqa_path: Path,
    max_samples: int = 800,
    seed: int = 42,
    max_edge: int = 768,
) -> list[dict[str, Any]]:
    """Create binary visual-truth preference pairs from ChartQA Yes/No questions."""
    ds = Dataset.from_parquet(str(chartqa_path)).shuffle(seed=seed)
    records: list[dict[str, Any]] = []
    for row in ds:
        lbl = row.get("label")
        if isinstance(lbl, str) and lbl.startswith("["):
            try:
                lbl = ast.literal_eval(lbl)
            except Exception:
                pass
        if isinstance(lbl, list) and lbl:
            lbl = lbl[0]
        ans = str(lbl or "").strip().lower()
        if ans not in ("yes", "no"):
            continue
        q = str(row.get("query") or "").strip()
        if not q:
            continue
        chosen_text = "Yes." if ans == "yes" else "No."
        rejected_text = "No." if ans == "yes" else "Yes."
        prompt_text = (
            f"{q}\n"
            "Inspect the chart carefully and answer strictly based on visual evidence. "
            "Begin your answer with 'Yes' or 'No'."
        )
        records.append(
            {
                "images": [decode_pil_image(row["image"], max_edge=max_edge)],
                "prompt": [{"role": "user", "content": prompt_text}],
                "chosen": [{"role": "assistant", "content": chosen_text}],
                "rejected": [{"role": "assistant", "content": rejected_text}],
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        if len(records) >= max_samples:
            break
    return records


def build_nlvr2_records(
    nlvr2_path: Path,
    max_samples: int = 800,
    seed: int = 42,
    max_edge: int = 768,
) -> list[dict[str, Any]]:
    """Stitch NLVR2 left/right images side-by-side as binary visual-comparison DPO pairs."""
    ds = Dataset.from_parquet(str(nlvr2_path)).shuffle(seed=seed)
    records: list[dict[str, Any]] = []
    for row in ds:
        ans = str(row.get("answer") or "").strip().lower()
        if ans not in ("true", "false"):
            continue
        q = str(row.get("question") or "").strip()
        if not q:
            continue
        left = row["left_image"].convert("RGB")
        right = row["right_image"].convert("RGB")
        h = min(448, max(left.height, right.height))
        lw = max(32, int(left.width * h / left.height))
        rw = max(32, int(right.width * h / right.height))
        left_r = left.resize((lw, h), Image.Resampling.BICUBIC)
        right_r = right.resize((rw, h), Image.Resampling.BICUBIC)
        gap = 12
        canvas = Image.new("RGB", (lw + gap + rw, h), (255, 255, 255))
        canvas.paste(left_r, (0, 0))
        canvas.paste(right_r, (lw + gap, 0))
        stitched = decode_pil_image(canvas, max_edge=max_edge)
        chosen_text = "Yes." if ans == "true" else "No."
        rejected_text = "No." if ans == "true" else "Yes."
        prompt_text = (
            f"Inspect both the left and right images carefully. Is the following statement true? '{q}'\n"
            "Begin your answer with 'Yes' or 'No'."
        )
        records.append(
            {
                "images": [stitched],
                "prompt": [{"role": "user", "content": prompt_text}],
                "chosen": [{"role": "assistant", "content": chosen_text}],
                "rejected": [{"role": "assistant", "content": rejected_text}],
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        if len(records) >= max_samples:
            break
    return records


def build_dpo_dataset(
    parquet_path: Path,
    max_samples: int = 2000,
    val_ratio: float = 0.1,
    seed: int = 42,
    max_edge: int = 768,
    vlfeedback_path: Path | None = None,
    vlfeedback_samples: int = 0,
    hadpo_path: Path | None = None,
    hadpo_samples: int = 0,
    rlaif_path: Path | None = None,
    rlaif_samples: int = 0,
    chartqa_path: Path | None = None,
    chartqa_samples: int = 0,
    nlvr2_path: Path | None = None,
    nlvr2_samples: int = 0,
) -> tuple[Dataset, Dataset]:
    """Load RLHF-V and optional VLFeedback pairs, filter noisy entries, and format for TRL DPOTrainer."""
    records: list[dict[str, Any]] = []
    if max_samples > 0:
        raw_ds = Dataset.from_parquet(str(parquet_path))
        if max_samples < len(raw_ds):
            raw_ds = raw_ds.shuffle(seed=seed).select(range(max_samples))

        for row in raw_ds:
            conv = row["conversations"]
            prompt_text = conv[0]["value"].replace("<image>", "").strip()
            chosen_text = row["chosen"]["value"].strip()
            rejected_text = row["rejected"]["value"].strip()
            if not prompt_text or not chosen_text or not rejected_text or chosen_text == rejected_text:
                continue
            if not row["images"]:
                continue
            img = decode_pil_image(row["images"][0], max_edge=max_edge)
            records.append(
                {
                    "images": [img],
                    "prompt": [{"role": "user", "content": prompt_text}],
                    "chosen": [{"role": "assistant", "content": chosen_text}],
                    "rejected": [{"role": "assistant", "content": rejected_text}],
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            )

    if vlfeedback_path is not None and vlfeedback_samples > 0:
        vl_recs = build_vlfeedback_records(vlfeedback_path, max_samples=vlfeedback_samples, seed=seed, max_edge=max_edge)
        print(f"Added VLFeedback curated pairs: {len(vl_recs)}")
        records.extend(vl_recs)

    if hadpo_path is not None and hadpo_samples > 0:
        ha_recs = build_hadpo_records(hadpo_path, max_samples=hadpo_samples, seed=seed, max_edge=max_edge)
        print(f"Added HA-DPO pairs: {len(ha_recs)}")
        records.extend(ha_recs)

    if rlaif_path is not None and rlaif_samples > 0:
        rl_recs = build_rlaif_records(rlaif_path, max_samples=rlaif_samples, seed=seed, max_edge=max_edge)
        print(f"Added RLAIF-V pairs: {len(rl_recs)}")
        records.extend(rl_recs)

    if chartqa_path is not None and chartqa_samples > 0:
        cq_recs = build_chartqa_yesno_records(chartqa_path, max_samples=chartqa_samples, seed=seed, max_edge=max_edge)
        print(f"Added ChartQA Yes/No pairs: {len(cq_recs)}")
        records.extend(cq_recs)

    if nlvr2_path is not None and nlvr2_samples > 0:
        nl_recs = build_nlvr2_records(nlvr2_path, max_samples=nlvr2_samples, seed=seed, max_edge=max_edge)
        print(f"Added NLVR2 Yes/No comparison pairs: {len(nl_recs)}")
        records.extend(nl_recs)

    msg_feature = [{"role": Value("string"), "content": Value("string")}]
    features = Features(
        {
            "images": Sequence(HFImage()),
            "prompt": msg_feature,
            "chosen": msg_feature,
            "rejected": msg_feature,
            "chat_template_kwargs": {"enable_thinking": Value("bool")},
        }
    )
    ds = Dataset.from_list(records, features=features)
    split = ds.train_test_split(test_size=val_ratio, seed=seed)
    return split["train"], split["test"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3.5-9B with LoRA DPO on RLHF-V.")
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--parquet_path", type=str, default="data/raw/rlhf_v.parquet")
    parser.add_argument("--vlfeedback_path", type=str, default=None)
    parser.add_argument("--vlfeedback_samples", type=int, default=0)
    parser.add_argument("--hadpo_path", type=str, default=None)
    parser.add_argument("--hadpo_samples", type=int, default=0)
    parser.add_argument("--rlaif_path", type=str, default=None)
    parser.add_argument("--rlaif_samples", type=int, default=0)
    parser.add_argument("--chartqa_path", type=str, default=None)
    parser.add_argument("--chartqa_samples", type=int, default=0)
    parser.add_argument("--nlvr2_path", type=str, default=None)
    parser.add_argument("--nlvr2_samples", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="models/checkpoints/qwen35_9b_dpo")
    parser.add_argument("--max_samples", type=int, default=1500)
    parser.add_argument("--init_adapter", type=str, default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--use_4bit", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, eval_ds = build_dpo_dataset(
        Path(args.parquet_path),
        max_samples=args.max_samples,
        vlfeedback_path=Path(args.vlfeedback_path) if args.vlfeedback_path else None,
        vlfeedback_samples=args.vlfeedback_samples,
        hadpo_path=Path(args.hadpo_path) if args.hadpo_path else None,
        hadpo_samples=args.hadpo_samples,
        rlaif_path=Path(args.rlaif_path) if args.rlaif_path else None,
        rlaif_samples=args.rlaif_samples,
        chartqa_path=Path(args.chartqa_path) if args.chartqa_path else None,
        chartqa_samples=args.chartqa_samples,
        nlvr2_path=Path(args.nlvr2_path) if args.nlvr2_path else None,
        nlvr2_samples=args.nlvr2_samples,
    )
    print(f"Prepared DPO dataset: train={len(train_ds)}, eval={len(eval_ds)}")

    processor = AutoProcessor.from_pretrained(args.model_path)
    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if args.use_4bit
        else None
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quant_cfg,
        device_map="auto",
    )

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    dpo_args = DPOConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        beta=args.beta,
        max_length=1536,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=processor,
        peft_config=peft_config,
    )
    train_res = trainer.train()
    trainer.save_model(str(out_dir / "final_adapter"))
    processor.save_pretrained(str(out_dir / "final_adapter"))

    metrics = {
        "train_metrics": train_res.metrics,
        "log_history": trainer.state.log_history,
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Saved DPO adapter and metrics to", out_dir)


if __name__ == "__main__":
    main()
