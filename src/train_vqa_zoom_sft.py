"""Two-Stage Evidence Zoom-in LoRA SFT (Visual-CoT + Binary Verification) for Qwen3.5-9B.

Trains Qwen3.5-9B to:
1. Propose accurate Stage-1 evidence bounding boxes ({"bbox": [x1, y1, x2, y2]})
   for detail-sensitive visual questions using Visual-CoT annotations.
2. Verify answers cleanly in Stage 2 over [full_image, zoomed_crop], mixed with
   high-faithfulness binary Yes/No verification pairs from VLFeedback.

AI Attribution: Built with lazy JPEG byte storage and assistant-only token loss
masking aligned with zoom_verify_vqa() in src/zoom_pipeline.py.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from zoom_pipeline import compute_crop_box


def to_jpeg_bytes(raw_img: Any, max_edge: int = 1024) -> bytes:
    """Decode image and compress to bounded JPEG bytes."""
    if isinstance(raw_img, list):
        raw_img = raw_img[0]
    if isinstance(raw_img, Image.Image):
        img = raw_img.convert("RGB")
    elif isinstance(raw_img, dict) and raw_img.get("bytes") is not None:
        img = Image.open(io.BytesIO(raw_img["bytes"])).convert("RGB")
    else:
        img = Image.open(raw_img["path"]).convert("RGB")
    w, h = img.size
    if max(w, h) > max_edge:
        sc = max_edge / max(w, h)
        img = img.resize((max(64, int(w * sc)), max(64, int(h * sc))), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def load_vqa_zoom_specs(
    ext_dir: Path,
    vlfeedback_path: Path | None,
    max_viscot: int = 3000,
    max_vlf_yesno: int = 800,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Stage-1 bbox + Stage-2 evidence-crop training specs."""
    rng = random.Random(seed)
    specs: list[dict[str, Any]] = []

    shards = sorted(ext_dir.glob("viscot_27k_*.parquet"))
    viscot_count = 0
    for pq in shards:
        if viscot_count >= max_viscot:
            break
        ds = Dataset.from_parquet(str(pq)).shuffle(seed=seed)
        for row in ds:
            if viscot_count >= max_viscot:
                break
            convs = row.get("conversations") or []
            if len(convs) < 4:
                continue
            try:
                bbox_norm = ast.literal_eval(str(convs[1]["value"]).strip())
                if not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) != 4:
                    continue
                bx1, by1, bx2, by2 = [max(0.0, min(1.0, float(v))) for v in bbox_norm]
                if bx2 <= bx1 or by2 <= by1:
                    continue
            except Exception:
                continue
            q = str(row.get("question") or "").strip()
            ans = str(row.get("answer") or convs[3]["value"] or "").strip()
            if not q or not ans:
                continue
            jb = to_jpeg_bytes(row["images"], max_edge=1024)
            # Stage 1: predict JSON bbox
            specs.append(
                {
                    "jpeg_bytes": jb,
                    "mode": "stage1_box",
                    "question": q,
                    "bbox_norm": [bx1, by1, bx2, by2],
                    "target": json.dumps(
                        {"bbox": [round(bx1 * 1000), round(by1 * 1000), round(bx2 * 1000), round(by2 * 1000)]}
                    ),
                }
            )
            # Stage 2: answer using [full, zoomed crop]
            specs.append(
                {
                    "jpeg_bytes": jb,
                    "mode": "stage2_vqa",
                    "question": q,
                    "bbox_norm": [bx1, by1, bx2, by2],
                    "target": ans,
                }
            )
            viscot_count += 1
    print(f"Loaded Visual-CoT rows: {viscot_count} -> {len(specs)} Stage-1/2 samples", flush=True)

    # Mix in crisp Yes/No visual-faithfulness responses from VLFeedback
    if vlfeedback_path and vlfeedback_path.exists() and max_vlf_yesno > 0:
        vlf_ds = Dataset.from_parquet(str(vlfeedback_path)).shuffle(seed=seed)
        yn_added = 0
        for row in vlf_ds:
            if yn_added >= max_vlf_yesno:
                break
            models = row.get("models") or []
            resps = row.get("responses") or []
            if len(models) < 2 or len(resps) < 2:
                continue
            q = str(resps[0].get("prompt") or "").strip()
            ql = q.lower()
            if not (
                ql.startswith(("is ", "are ", "does ", "do ", "did ", "can ", "was ", "were ", "has ", "have "))
                or "yes or no" in ql
            ):
                continue
            scored = []
            for resp in resps:
                ann = resp.get("annotations") or {}
                vf = ann.get("Visual Faithfulness", {})
                try:
                    rating = int(vf.get("Rating"))
                except (TypeError, ValueError):
                    rating = None
                txt = str(resp.get("response") or "").strip()
                if rating is not None and txt:
                    scored.append((rating, txt))
            if len(scored) < 2:
                continue
            scored.sort(key=lambda x: x[0], reverse=True)
            if scored[0][0] < 4 or (scored[0][0] - scored[-1][0]) < 2:
                continue
            jb = to_jpeg_bytes(row["image"], max_edge=1024)
            specs.append(
                {
                    "jpeg_bytes": jb,
                    "mode": "single_yn",
                    "question": q,
                    "target": scored[0][1],
                }
            )
            yn_added += 1
        print(f"Added VLFeedback faithful Yes/No SFT samples: {yn_added}", flush=True)

    rng.shuffle(specs)
    val_n = min(120, max(40, int(len(specs) * 0.03)))
    return specs[val_n:], specs[:val_n]


def encode_vqa_sample(processor: Any, spec: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    """Render images on the fly and tokenize with assistant-only label masking."""
    with Image.open(io.BytesIO(spec["jpeg_bytes"])) as im:
        img = im.convert("RGB")
    w, h = img.size
    mode = spec["mode"]
    q = spec["question"]

    if mode == "stage1_box":
        prompt = (
            f"To accurately answer: '{q}', identify the most relevant visual region in the image.\n"
            "Respond ONLY with a normalized bounding box in [0, 1000] coordinates as JSON: "
            '{"bbox": [x1, y1, x2, y2]}.'
        )
        images = [img]
        content = [{"type": "image", "image": img}, {"type": "text", "text": prompt}]
    elif mode == "stage2_vqa":
        bx1, by1, bx2, by2 = spec["bbox_norm"]
        gt_box_px = (int(bx1 * w), int(by1 * h), int(bx2 * w), int(by2 * h))
        crop_box = compute_crop_box(w, h, None, gt_box_px, crop_fraction=0.50, min_crop_px=384)
        crop_img = img.crop(crop_box)
        prompt = (
            f"{q}\n"
            "The first image shows the full view and the second image is a high-resolution zoomed crop of the key region. "
            "Verify strictly against the visual details in both images without guessing."
        )
        images = [img, crop_img]
        content = [
            {"type": "image", "image": img},
            {"type": "image", "image": crop_img},
            {"type": "text", "text": prompt},
        ]
    else:
        prompt = (
            f"{q}\n"
            "Inspect the image carefully and answer strictly based on visual evidence. "
            "Begin your answer with 'Yes' or 'No' when applicable, followed by a concise explanation."
        )
        images = [img]
        content = [{"type": "image", "image": img}, {"type": "text", "text": prompt}]

    prompt_msgs = [{"role": "user", "content": content}]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": spec["target"]}]}]

    p_str = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    f_str = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)

    p_in = processor(text=[p_str], images=images, return_tensors="pt")
    f_in = processor(text=[f_str], images=images, return_tensors="pt")
    labels = f_in["input_ids"].clone()
    labels[:, : p_in["input_ids"].shape[1]] = -100

    batch = {k: v.to(device) for k, v in f_in.items()}
    batch["labels"] = labels.to(device)
    return batch


def eval_loss(model: Any, processor: Any, val_specs: list[dict[str, Any]]) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for sp in val_specs:
            b = encode_vqa_sample(processor, sp, model.device)
            losses.append(float(model(**b).loss.detach().cpu()))
    model.train()
    return sum(losses) / max(1, len(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Two-Stage Evidence Zoom VQA SFT adapter.")
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--ext_dir", type=str, default="data/external")
    parser.add_argument("--vlfeedback_path", type=str, default="data/raw/vlfeedback_00000.parquet")
    parser.add_argument("--output_dir", type=str, default="models/checkpoints/qwen35_9b_vqa_zoom_sft")
    parser.add_argument("--max_viscot", type=int, default=3000)
    parser.add_argument("--max_vlf_yesno", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_specs, val_specs = load_vqa_zoom_specs(
        Path(args.ext_dir),
        Path(args.vlfeedback_path) if args.vlfeedback_path else None,
        max_viscot=args.max_viscot,
        max_vlf_yesno=args.max_vlf_yesno,
        seed=args.seed,
    )
    print(f"VQA Zoom SFT -> train={len(train_specs)}, val={len(val_specs)}", flush=True)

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
    if args.use_4bit:
        model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_opt_steps = max(1, math.ceil(len(train_specs) / args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(8, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    history: list[dict[str, Any]] = []
    best_val = eval_loss(model, processor, val_specs)
    history.append({"step": 0, "val_loss": round(best_val, 4)})
    print(f"Initial val_loss: {best_val:.4f} | total_opt_steps={total_opt_steps}", flush=True)

    global_step = 0
    model.train()
    optimizer.zero_grad()

    for ep in range(args.epochs):
        rng_ep = random.Random(args.seed + ep)
        idxs = list(range(len(train_specs)))
        rng_ep.shuffle(idxs)
        running_loss = 0.0
        accum_count = 0

        pbar = tqdm(idxs, desc=f"VQA-Zoom-SFT Ep {ep + 1}/{args.epochs}")
        for pos, i in enumerate(pbar):
            batch = encode_vqa_sample(processor, train_specs[i], model.device)
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running_loss += float(loss.detach().cpu()) * args.grad_accum
            accum_count += 1

            is_last = pos == len(idxs) - 1
            if accum_count == args.grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                avg_l = running_loss / accum_count
                running_loss = 0.0
                accum_count = 0
                pbar.set_postfix(step=global_step, loss=f"{avg_l:.4f}")

                if global_step % 20 == 0:
                    history.append({"step": global_step, "train_loss": round(avg_l, 4)})
                if global_step % 80 == 0 or is_last:
                    vl = eval_loss(model, processor, val_specs)
                    history.append({"step": global_step, "val_loss": round(vl, 4)})
                    print(f"[Step {global_step}] val_loss={vl:.4f}", flush=True)
                    if vl < best_val:
                        best_val = vl
                        model.save_pretrained(str(out_dir / "best_adapter"))
                        processor.save_pretrained(str(out_dir / "best_adapter"))
                    (out_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    model.save_pretrained(str(out_dir / "final_adapter"))
    processor.save_pretrained(str(out_dir / "final_adapter"))
    (out_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved VQA Zoom SFT adapter (best_val={best_val:.4f}) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
