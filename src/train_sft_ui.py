"""LoRA Supervised Fine-Tuning (SFT) for Qwen3.5-9B on Multi-Scale UI Grounding.

Trains on non-overlapping ScreenSpot-Pro training shards using both global-view
and jittered native-resolution crop-view examples (data augmentation) so the model
improves both coarse localization and Stage-2 fine-grained zoom precision.

AI Attribution: QLoRA training loop boilerplate was drafted with AI assistance; strict
app/filename test-split exclusion (leakage prevention), jittered local crop synthesis,
and assistant-only token loss masking were custom-designed and verified on EPIC.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, concatenate_datasets
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)


def resize_max_pixels(img: Image.Image, max_pixels: int | None) -> Image.Image:
    """Downscale image proportionally if total pixels exceed max_pixels."""
    rgb = img.convert("RGB")
    if max_pixels is None:
        return rgb
    w, h = rgb.size
    if w * h > max_pixels:
        scale = (max_pixels / (w * h)) ** 0.5
        rgb = rgb.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BICUBIC)
    return rgb


def make_jittered_crop(
    img: Image.Image,
    gt_bbox: list[int],
    rng: random.Random,
    crop_fraction_range: tuple[float, float] = (0.35, 0.55),
) -> tuple[Image.Image, list[float]]:
    """Create a random off-center high-res crop guaranteed to contain gt_bbox center."""
    w, h = img.size
    gx = (gt_bbox[0] + gt_bbox[2]) / 2.0
    gy = (gt_bbox[1] + gt_bbox[3]) / 2.0

    frac = rng.uniform(*crop_fraction_range)
    cw = max(512, min(w, int(w * frac)))
    ch = max(512, min(h, int(h * frac)))

    # Keep target comfortably inside [15%, 85%] of the crop so model must search locally
    margin_x = int(cw * 0.15)
    margin_y = int(ch * 0.15)
    min_x1 = max(0, int(gx - cw + margin_x))
    max_x1 = min(w - cw, int(gx - margin_x))
    min_y1 = max(0, int(gy - ch + margin_y))
    max_y1 = min(h - ch, int(gy - margin_y))

    x1 = rng.randint(min_x1, max(min_x1, max_x1)) if max_x1 >= min_x1 else max(0, min(w - cw, int(gx - cw / 2)))
    y1 = rng.randint(min_y1, max(min_y1, max_y1)) if max_y1 >= min_y1 else max(0, min(h - ch, int(gy - ch / 2)))

    crop_img = img.crop((x1, y1, x1 + cw, y1 + ch))
    lx = max(0.0, min(1000.0, (gx - x1) / cw * 1000.0))
    ly = max(0.0, min(1000.0, (gy - y1) / ch * 1000.0))
    return crop_img, [round(lx), round(ly)]


def build_ui_sft_examples(
    train_dir: Path,
    test_dir: Path,
    max_raw_rows: int = 400,
    num_crops_per_row: int = 2,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load training shards, strictly exclude any test apps/images, and build multi-scale samples."""
    test_shards = sorted(test_dir.glob("screenspot_pro_*.parquet"))
    forbidden_apps: set[str] = set()
    forbidden_imgs: set[str] = set()
    for p in test_shards:
        tds = Dataset.from_parquet(str(p))
        forbidden_apps.update(tds["application"])
        forbidden_imgs.update(tds["img_filename"])

    train_shards = sorted(train_dir.glob("screenspot_pro_*.parquet"))
    if not train_shards:
        raise FileNotFoundError(f"No training shards found in {train_dir}")
    raw_list = [Dataset.from_parquet(str(p)) for p in train_shards]
    raw_ds = raw_list[0] if len(raw_list) == 1 else concatenate_datasets(raw_list)

    # Filter out overlapping applications or images
    filtered_indices = [
        i
        for i in range(len(raw_ds))
        if raw_ds[i]["application"] not in forbidden_apps and raw_ds[i]["img_filename"] not in forbidden_imgs
    ]
    print(
        f"Train shard rows={len(raw_ds)}, non-overlapping={len(filtered_indices)}, "
        f"excluded test apps={sorted(forbidden_apps)}"
    )
    if not filtered_indices:
        raise RuntimeError("No non-overlapping training samples remained after test exclusion.")

    rng = random.Random(seed)
    rng.shuffle(filtered_indices)
    if max_raw_rows > 0:
        filtered_indices = filtered_indices[:max_raw_rows]

    # Split at screenshot/sample level BEFORE crop augmentation to prevent leakage into val
    val_cut = max(1, int(len(filtered_indices) * val_ratio))
    val_indices = filtered_indices[:val_cut]
    train_indices = filtered_indices[val_cut:]

    def expand_rows(indices: list[int], crops_per: int) -> list[dict[str, Any]]:
        examples: list[dict[str, Any]] = []
        for idx in indices:
            row = raw_ds[idx]
            img = row["image"].convert("RGB")
            w, h = img.size
            bbox = row["bbox"]
            instr = row["instruction"]
            gx = round((bbox[0] + bbox[2]) / 2.0 / w * 1000.0)
            gy = round((bbox[1] + bbox[3]) / 2.0 / h * 1000.0)

            examples.append(
                {
                    "image": resize_max_pixels(img, 1280 * 720),
                    "instruction": instr,
                    "target_point": [gx, gy],
                    "view": "global",
                }
            )
            for _ in range(crops_per):
                cimg, local_pt = make_jittered_crop(img, bbox, rng)
                examples.append(
                    {
                        "image": resize_max_pixels(cimg, 1024 * 1024),
                        "instruction": instr,
                        "target_point": local_pt,
                        "view": "zoom_crop",
                    }
                )
        rng.shuffle(examples)
        return examples

    return expand_rows(train_indices, num_crops_per_row), expand_rows(val_indices, 1)


def encode_sft_sample(processor: Any, sample: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    """Tokenize a single image-text grounding sample with assistant-only label masking."""
    instr = sample["instruction"]
    pt = sample["target_point"]
    prompt_text = (
        f"Locate the UI element described as: '{instr}'.\n"
        "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
        '{"point": [x, y]}.'
    )
    target_json = f'```json\n[\n    {{"point": [{pt[0]}, {pt[1]}], "label": "{instr}"}}\n]\n```'

    prompt_msgs = [
        {
            "role": "user",
            "content": [{"type": "image", "image": sample["image"]}, {"type": "text", "text": prompt_text}],
        }
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target_json}]}]

    prompt_str = processor.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full_str = processor.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )

    prompt_inputs = processor(text=[prompt_str], images=[sample["image"]], return_tensors="pt")
    full_inputs = processor(text=[full_str], images=[sample["image"]], return_tensors="pt")

    prompt_len = prompt_inputs["input_ids"].shape[1]
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100

    batch = {k: v.to(device) for k, v in full_inputs.items()}
    batch["labels"] = labels.to(device)
    return batch


def evaluate_val_loss(model: Any, processor: Any, val_examples: list[dict[str, Any]]) -> float:
    """Compute average cross-entropy loss on validation grounding examples."""
    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for ex in val_examples:
            batch = encode_sft_sample(processor, ex, model.device)
            out = model(**batch)
            losses.append(float(out.loss.detach().cpu()))
    model.train()
    return sum(losses) / max(1, len(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-scale UI Grounding LoRA SFT for Qwen3.5-9B.")
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--train_dir", type=str, default="data/train_ui")
    parser.add_argument("--test_dir", type=str, default="data/raw")
    parser.add_argument("--output_dir", type=str, default="models/checkpoints/qwen35_9b_ui_sft")
    parser.add_argument("--max_raw_rows", type=int, default=350)
    parser.add_argument("--crops_per_row", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_examples, val_examples = build_ui_sft_examples(
        Path(args.train_dir),
        Path(args.test_dir),
        max_raw_rows=args.max_raw_rows,
        num_crops_per_row=args.crops_per_row,
        seed=args.seed,
    )
    print(f"Built UI SFT examples: train={len(train_examples)}, val={len(val_examples)}")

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
    total_opt_steps = max(1, math.ceil(len(train_examples) / args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    global_opt_step = 0
    running_loss = 0.0
    micro_count = 0

    init_val = evaluate_val_loss(model, processor, val_examples[:40])
    print(f"Initial val loss (subset 40): {init_val:.4f}")
    history.append({"step": 0, "val_loss": round(init_val, 4)})

    rng = random.Random(args.seed)
    model.train()
    for epoch in range(args.epochs):
        rng.shuffle(train_examples)
        pbar = tqdm(train_examples, desc=f"UI SFT Epoch {epoch+1}/{args.epochs}")
        optimizer.zero_grad()
        for step_idx, ex in enumerate(pbar, 1):
            batch = encode_sft_sample(processor, ex, model.device)
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += float(out.loss.detach().cpu())
            micro_count += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_examples):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_opt_step += 1

                avg_tr = running_loss / max(1, micro_count)
                running_loss = 0.0
                micro_count = 0
                pbar.set_postfix(loss=f"{avg_tr:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

                if global_opt_step % 10 == 0:
                    history.append({"step": global_opt_step, "train_loss": round(avg_tr, 4)})
                if global_opt_step % 40 == 0 or step_idx == len(train_examples):
                    vloss = evaluate_val_loss(model, processor, val_examples[:40])
                    history.append({"step": global_opt_step, "val_loss": round(vloss, 4)})
                    print(f"\n[Step {global_opt_step}] train_loss={avg_tr:.4f} | val_loss={vloss:.4f}")
                    if vloss < best_val_loss:
                        best_val_loss = vloss
                        model.save_pretrained(str(out_dir / "best_adapter"))
                        processor.save_pretrained(str(out_dir / "best_adapter"))

    model.save_pretrained(str(out_dir / "final_adapter"))
    processor.save_pretrained(str(out_dir / "final_adapter"))
    (out_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Finished UI SFT. Best val loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
