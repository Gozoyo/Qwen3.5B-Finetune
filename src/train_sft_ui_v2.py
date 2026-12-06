"""Scaled Multi-Source Multi-Scale UI Grounding LoRA SFT (v2) for Qwen3.5-9B.

Combines strictly leak-free ScreenSpot-Pro training data with external desktop/4MP GUI
grounding corpora (ShowUI-desktop, easyr1-10k-hard, easyr1-uground-4k9, easyr1-waveui-4k9,
and ScreenSpot-v2), storing compressed RGB bytes in memory and rendering multi-scale
global, medium-zoom, and tight-zoom crops on the fly (<4 GB RAM).

AI Attribution: Built upon train_sft_ui.py with multi-source normalization, strict
test-app leakage filtering across external datasets, compressed lazy-crop storage,
and 3-scale crop augmentation.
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

from train_sft_ui import encode_sft_sample, evaluate_val_loss, resize_max_pixels

BANNED_KEYWORDS = {
    "premiere", "quartus", "solidworks", "stata",
    "blender", "davinci", "photoshop", "powerpoint",
}


def load_test_exclusions(test_dir: Path) -> tuple[set[str], set[str]]:
    """Collect forbidden test app names and image filenames for strict zero leakage."""
    apps: set[str] = set()
    files: set[str] = set()
    for p in sorted(test_dir.glob("screenspot_pro_*.parquet")):
        tds = Dataset.from_parquet(str(p))
        apps.update(str(a).lower() for a in tds["application"])
        files.update(str(f).lower() for f in tds["img_filename"])
    return apps, files


def encode_jpeg_bounded(img: Image.Image, bbox: list[float], max_edge: int = 2560) -> tuple[bytes, list[float]]:
    """Resize image if > max_edge, adjust bbox proportionally, and compress to JPEG bytes."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    x1, y1, x2, y2 = bbox
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
        rgb = rgb.resize((nw, nh), Image.Resampling.BICUBIC)
        x1, y1, x2, y2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), [x1, y1, x2, y2]


def make_scale_crop(
    img: Image.Image,
    bbox: list[float],
    rng: random.Random,
    frac_range: tuple[float, float] = (0.35, 0.55),
    min_crop_px: int = 384,
) -> tuple[Image.Image, list[int]]:
    """Create a jittered crop at frac_range around GT bbox and return local [0, 1000] point."""
    w, h = img.size
    x1, y1, x2, y2 = bbox
    gx = (x1 + x2) / 2.0
    gy = (y1 + y2) / 2.0

    frac = rng.uniform(*frac_range)
    cw = max(min_crop_px, min(w, int(w * frac)))
    ch = max(min_crop_px, min(h, int(h * frac)))

    jx = rng.uniform(-0.28, 0.28) * cw
    jy = rng.uniform(-0.28, 0.28) * ch
    cx = gx + jx
    cy = gy + jy

    crop_x1 = int(max(0, min(w - cw, round(cx - cw / 2.0))))
    crop_y1 = int(max(0, min(h - ch, round(cy - ch / 2.0))))
    crop_x1 = min(crop_x1, max(0, int(x1 - 8)))
    crop_y1 = min(crop_y1, max(0, int(y1 - 8)))
    crop_x1 = max(crop_x1, min(w - cw, int(x2 + 8 - cw)))
    crop_y1 = max(crop_y1, min(h - ch, int(y2 + 8 - ch)))
    crop_x1 = max(0, min(w - cw, crop_x1))
    crop_y1 = max(0, min(h - ch, crop_y1))

    crop_img = img.crop((crop_x1, crop_y1, crop_x1 + cw, crop_y1 + ch))
    lx = max(0, min(1000, round((gx - crop_x1) / cw * 1000.0)))
    ly = max(0, min(1000, round((gy - crop_y1) / ch * 1000.0)))
    return crop_img, [lx, ly]


def render_view_sample(item: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Decode compressed image bytes and synthesize the requested scale view on the fly."""
    with Image.open(io.BytesIO(item["jpeg_bytes"])) as im:
        img = im.convert("RGB")
    w, h = img.size
    bbox = item["bbox"]
    view = item["view"]

    if view == "global":
        gx = max(0, min(1000, round((bbox[0] + bbox[2]) / 2.0 / w * 1000.0)))
        gy = max(0, min(1000, round((bbox[1] + bbox[3]) / 2.0 / h * 1000.0)))
        return {
            "image": resize_max_pixels(img, 1600 * 900),
            "instruction": item["instruction"],
            "target_point": [gx, gy],
            "view": "global",
        }
    if view == "medium_crop":
        c_med, pt_med = make_scale_crop(img, bbox, rng, frac_range=(0.35, 0.55), min_crop_px=384)
        return {
            "image": resize_max_pixels(c_med, 1280 * 720),
            "instruction": item["instruction"],
            "target_point": pt_med,
            "view": "medium_crop",
        }
    c_tight, pt_tight = make_scale_crop(img, bbox, rng, frac_range=(0.18, 0.30), min_crop_px=448)
    return {
        "image": resize_max_pixels(c_tight, 1024 * 1024),
        "instruction": item["instruction"],
        "target_point": pt_tight,
        "view": "tight_crop",
    }


def clean_instruction(text: str) -> str:
    """Normalize prompt/instruction strings across external GUI corpora."""
    s = " ".join(str(text or "").replace("<image>", "").split())
    for prefix in (
        "Click on ", "Click the ", "Click ", "Locate the ", "Locate ",
        "Select the ", "Select ", "Find the ", "Find ", "Identify the ", "Identify ",
    ):
        if s.startswith(prefix) and len(s) > len(prefix) + 2:
            s = s[len(prefix):].strip()
            break
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and s.count('"') == 2:
        s = s[1:-1].strip()
    return s[:200]


def parse_norm_bbox(val: Any) -> list[float] | None:
    """Parse normalized [x1, y1, x2, y2] in [0, 1] from list or string."""
    if isinstance(val, str):
        try:
            val = ast.literal_eval(val)
        except Exception:
            return None
    if not isinstance(val, (list, tuple)) or len(val) != 4:
        return None
    b = [float(x) for x in val]
    if b[2] <= b[0] or b[3] <= b[1]:
        return None
    return [max(0.0, min(1.0, b[0])), max(0.0, min(1.0, b[1])), max(0.0, min(1.0, b[2])), max(0.0, min(1.0, b[3]))]


def load_multi_source_rows(
    train_dir: Path,
    test_dir: Path,
    ext_dir: Path,
    seed: int = 42,
    max_showui: int = 2500,
    max_easyr1_hard: int = 3500,
    max_uground: int = 1500,
    max_waveui: int = 1200,
    include_screenspot_v2: bool = True,
    pro_upsample: int = 3,
    desktop_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load strictly leak-free raw grounding rows stored as compact JPEG bytes."""
    rng = random.Random(seed)
    test_apps, test_files = load_test_exclusions(test_dir)

    # 1. ScreenSpot-Pro unseen training shard (upsampled 3x for authentic pro software style)
    pro_rows: list[dict[str, Any]] = []
    pro_shards = sorted(train_dir.glob("screenspot_pro_*.parquet"))
    if pro_shards:
        raw_pro = Dataset.from_parquet(str(pro_shards[0]))
        for r in raw_pro:
            app = str(r.get("application", "")).lower()
            fn = str(r.get("img_filename", "")).lower()
            if app in test_apps or fn in test_files:
                continue
            jb, bb = encode_jpeg_bounded(r["image"], list(r["bbox"]))
            pro_rows.append({"jpeg_bytes": jb, "bbox": bb, "instruction": clean_instruction(r["instruction"])})
    rng.shuffle(pro_rows)
    n_pro_val = max(12, int(len(pro_rows) * 0.1))
    val_raw = pro_rows[:n_pro_val]
    train_raw = pro_rows[n_pro_val:] * pro_upsample
    print(f"Loaded ScreenSpot-Pro unseen train rows: {len(pro_rows) - n_pro_val} (x{pro_upsample}), val={len(val_raw)}", flush=True)

    # 2. ShowUI-desktop
    showui_dir = ext_dir / "ShowUI-desktop" / "data"
    if showui_dir.exists() and max_showui > 0:
        pqs = sorted(showui_dir.glob("*.parquet"))
        rng_shuf = random.Random(seed)
        rng_shuf.shuffle(pqs)
        added = 0
        for pq in pqs:
            if added >= max_showui:
                break
            ds = Dataset.from_parquet(str(pq)).shuffle(seed=seed)
            for r in ds:
                if added >= max_showui:
                    break
                instr = clean_instruction(r.get("instruction", ""))
                if len(instr) < 3 or ("_" in instr and len(instr.split()) == 1):
                    continue
                nb = parse_norm_bbox(r.get("bbox"))
                if nb is None:
                    continue
                img = r["image"]
                w, h = img.size
                jb, bb = encode_jpeg_bounded(img, [nb[0] * w, nb[1] * h, nb[2] * w, nb[3] * h])
                train_raw.append({"jpeg_bytes": jb, "bbox": bb, "instruction": instr})
                added += 1
        print(f"Loaded ShowUI-desktop: {added}", flush=True)

    # 3. EasyR1 curated 4MP datasets
    for folder, cap in [
        ("easyr1_10k_hard", max_easyr1_hard),
        ("easyr1_uground_4k9", max_uground),
        ("easyr1_waveui_4k9", max_waveui),
    ]:
        sub = ext_dir / folder / "data"
        if not sub.exists() or cap <= 0:
            continue
        pqs = sorted(sub.glob("*.parquet"))
        added = 0
        for pq in pqs:
            if added >= cap:
                break
            ds = Dataset.from_parquet(str(pq)).shuffle(seed=seed)
            for r in ds:
                if added >= cap:
                    break
                ipath = str(r.get("image_path", "")).lower()
                if any(b in ipath for b in BANNED_KEYWORDS):
                    continue
                if desktop_only and not any(k in ipath for k in ("linux", "windows", "macos", "pc-agent")):
                    continue
                nb = parse_norm_bbox(r.get("normalized_bbox"))
                imgs = r.get("images")
                if nb is None or not imgs:
                    continue
                img = imgs[0]
                w, h = img.size
                instr = clean_instruction(r.get("prompt", ""))
                if len(instr) < 3:
                    continue
                jb, bb = encode_jpeg_bounded(img, [nb[0] * w, nb[1] * h, nb[2] * w, nb[3] * h])
                train_raw.append({"jpeg_bytes": jb, "bbox": bb, "instruction": instr})
                added += 1
        print(f"Loaded {folder}: {added}", flush=True)

    # 4. ScreenSpot-v2 desktop + web
    ss2_dir = ext_dir / "ScreenSpot-v2"
    img_root = ss2_dir / "screenspotv2_image"
    if include_screenspot_v2 and img_root.exists():
        added = 0
        ss2_files = ["screenspot_desktop_v2.json"] if desktop_only else ["screenspot_desktop_v2.json", "screenspot_web_v2.json"]
        for fn in ss2_files:
            jf = ss2_dir / fn
            if not jf.exists():
                continue
            for item in json.loads(jf.read_text(encoding="utf-8")):
                img_path = img_root / item["img_filename"]
                if not img_path.exists():
                    continue
                x, y, bw, bh = item["bbox"]
                if bw <= 1 or bh <= 1:
                    continue
                with Image.open(img_path) as im:
                    jb, bb = encode_jpeg_bounded(im, [x, y, x + bw, y + bh])
                train_raw.append({"jpeg_bytes": jb, "bbox": bb, "instruction": clean_instruction(item["instruction"])})
                added += 1
        print(f"Loaded ScreenSpot-v2: {added}", flush=True)

    rng.shuffle(train_raw)
    print(f"Total compact raw rows -> train={len(train_raw)}, val(pro-unseen)={len(val_raw)}", flush=True)
    return train_raw, val_raw


def expand_view_specs(raw_rows: list[dict[str, Any]], seed: int = 42, is_val: bool = False) -> list[dict[str, Any]]:
    """Create lightweight view descriptors sharing underlying jpeg_bytes."""
    rng = random.Random(seed)
    specs: list[dict[str, Any]] = []
    views = ("global", "medium_crop") if is_val else ("global", "medium_crop", "tight_crop")
    for r in raw_rows:
        for v in views:
            specs.append({**r, "view": v})
    rng.shuffle(specs)
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaled Multi-Source UI Grounding LoRA SFT (v2).")
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--train_dir", type=str, default="data/train_ui")
    parser.add_argument("--test_dir", type=str, default="data/raw")
    parser.add_argument("--ext_dir", type=str, default="data/external")
    parser.add_argument("--output_dir", type=str, default="models/checkpoints/qwen35_9b_ui_sft_v2")
    parser.add_argument("--max_showui", type=int, default=2500)
    parser.add_argument("--max_easyr1_hard", type=int, default=3500)
    parser.add_argument("--max_uground", type=int, default=1500)
    parser.add_argument("--max_waveui", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--eval_every_steps", type=int, default=150)
    parser.add_argument("--pro_upsample", type=int, default=3)
    parser.add_argument("--desktop_only", action="store_true")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw, val_raw = load_multi_source_rows(
        Path(args.train_dir),
        Path(args.test_dir),
        Path(args.ext_dir),
        seed=args.seed,
        max_showui=args.max_showui,
        max_easyr1_hard=args.max_easyr1_hard,
        max_uground=args.max_uground,
        max_waveui=args.max_waveui,
        pro_upsample=args.pro_upsample,
        desktop_only=args.desktop_only,
    )
    train_specs = expand_view_specs(train_raw, seed=args.seed, is_val=False)
    val_specs = expand_view_specs(val_raw, seed=args.seed + 1, is_val=True)
    # Val set is tiny (~36 examples), materialize once deterministically for stable loss curve
    val_rng = random.Random(args.seed + 999)
    val_examples = [render_view_sample(s, val_rng) for s in val_specs]
    print(f"Prepared lazy multi-scale specs -> train={len(train_specs)}, val={len(val_examples)}", flush=True)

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
        optimizer, num_warmup_steps=max(10, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    history: list[dict[str, Any]] = []
    best_val_loss = evaluate_val_loss(model, processor, val_examples)
    history.append({"step": 0, "epoch": 0.0, "val_loss": round(best_val_loss, 4)})
    print(f"Initial val_loss: {best_val_loss:.4f} | total_opt_steps={total_opt_steps}", flush=True)

    global_step = 0
    model.train()
    optimizer.zero_grad()

    for ep in range(args.epochs):
        rng_ep = random.Random(args.seed + ep)
        indices = list(range(len(train_specs)))
        rng_ep.shuffle(indices)
        running_loss = 0.0
        accum_count = 0

        pbar = tqdm(indices, desc=f"UI-SFT-v2 Epoch {ep + 1}/{args.epochs}")
        for idx_pos, ex_idx in enumerate(pbar):
            sample = render_view_sample(train_specs[ex_idx], rng_ep)
            batch = encode_sft_sample(processor, sample, model.device)
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running_loss += float(loss.detach().cpu()) * args.grad_accum
            accum_count += 1

            is_last = idx_pos == len(indices) - 1
            if accum_count == args.grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                avg_step_loss = running_loss / accum_count
                running_loss = 0.0
                accum_count = 0
                pbar.set_postfix(step=global_step, loss=f"{avg_step_loss:.4f}")

                if global_step % 25 == 0:
                    history.append(
                        {
                            "step": global_step,
                            "epoch": round(ep + (idx_pos + 1) / len(indices), 3),
                            "train_loss": round(avg_step_loss, 4),
                            "lr": round(scheduler.get_last_lr()[0], 8),
                        }
                    )

                if global_step % args.eval_every_steps == 0 or is_last:
                    val_loss = evaluate_val_loss(model, processor, val_examples)
                    history.append(
                        {
                            "step": global_step,
                            "epoch": round(ep + (idx_pos + 1) / len(indices), 3),
                            "val_loss": round(val_loss, 4),
                        }
                    )
                    print(f"[Step {global_step}] val_loss={val_loss:.4f}", flush=True)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        model.save_pretrained(str(out_dir / "best_adapter"))
                        processor.save_pretrained(str(out_dir / "best_adapter"))
                        print(f"  -> New best_adapter saved (val_loss={best_val_loss:.4f})", flush=True)
                    if global_step % (args.eval_every_steps * 2) == 0:
                        ckpt_dir = out_dir / f"checkpoint-{global_step}"
                        model.save_pretrained(str(ckpt_dir))
                        processor.save_pretrained(str(ckpt_dir))
                    (out_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    model.save_pretrained(str(out_dir / "final_adapter"))
    processor.save_pretrained(str(out_dir / "final_adapter"))
    (out_dir / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Finished UI SFT v2! Best val_loss={best_val_loss:.4f} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
