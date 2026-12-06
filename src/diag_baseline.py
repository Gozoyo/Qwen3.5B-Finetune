"""Diagnostic baseline evaluation for Qwen3.5-9B on HallusionBench and ScreenSpot-Pro.

Evaluates zero-shot baseline performance, latency, per-category error breakdowns,
and exports concrete failure cases to motivate zoom-in grounding and DPO alignment.

AI Attribution: Evaluation harness scaffolding and visualization helpers were drafted
with AI assistance; benchmark selection, `enable_thinking` suppression, Qwen3.5 JSON
coordinate parsing, and shuffled HallusionBench sampling were designed and debugged
iteratively from EPIC diagnostic outputs.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, concatenate_datasets
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor


def strip_thinking(text: str) -> str:
    """Remove optional <think>...</think> reasoning blocks before answer parsing."""
    if "</think>" in text:
        return text.split("</think>", 1)[-1].strip()
    return text.strip()


def load_vlm(model_path: str, dtype: str = "bfloat16"):
    """Load Qwen3.5-9B processor and model onto CUDA."""
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    model.eval()
    return processor, model


def run_inference(
    processor: Any,
    model: Any,
    image: Image.Image,
    prompt: str,
    max_new_tokens: int = 128,
    enable_thinking: bool = False,
    max_pixels: int | None = None,
) -> tuple[str, float]:
    """Run single-image VLM generation and return (decoded_text, latency_sec)."""
    img = image.convert("RGB")
    if max_pixels is not None:
        w, h = img.size
        if w * h > max_pixels:
            scale = (max_pixels / (w * h)) ** 0.5
            img = img.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BICUBIC)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = processor(
        text=[text_prompt],
        images=[img],
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    t0 = time.perf_counter()
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency = time.perf_counter() - t0

    trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
    output_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
    return output_text, latency


def parse_yes_no(raw_text: str) -> str | None:
    """Extract binary Yes/No prediction from model output ('1' for Yes, '0' for No)."""
    clean = strip_thinking(raw_text).lower()
    if not clean:
        return None
    first_line = clean.splitlines()[0].strip()
    m = re.match(r"^(yes|no)\b", first_line)
    if m:
        return "1" if m.group(1) == "yes" else "0"
    m_any = re.search(r"\b(yes|no)\b", clean[:120])
    if m_any:
        return "1" if m_any.group(1) == "yes" else "0"
    return None


def evaluate_hallusion(
    processor: Any,
    model: Any,
    parquet_path: Path,
    out_dir: Path,
    max_samples: int = 150,
    enable_thinking: bool = False,
    max_pixels: int | None = 1024 * 1024,
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate baseline model on HallusionBench image-based subset."""
    ds = Dataset.from_parquet(str(parquet_path))
    if shuffle_seed is not None:
        ds = ds.shuffle(seed=shuffle_seed)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)
    fail_img_dir = out_dir / "hallusion_failure_images"
    fail_img_dir.mkdir(parents=True, exist_ok=True)

    correct = 0
    unparsed = 0
    latencies: list[float] = []
    by_cat: dict[str, list[int]] = defaultdict(list)
    by_subcat: dict[str, list[int]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for idx in tqdm(range(n), desc="HallusionBench"):
        row = ds[idx]
        prompt = (
            f"{row['question']}\n"
            "Inspect the image carefully and answer strictly based on visual evidence. "
            "Begin your answer with exactly 'Yes' or 'No', followed by a concise explanation."
        )
        raw_out, dt = run_inference(
            processor,
            model,
            row["image"],
            prompt,
            max_new_tokens=512 if enable_thinking else 96,
            enable_thinking=enable_thinking,
            max_pixels=max_pixels,
        )
        pred = parse_yes_no(raw_out)
        gt = str(row["gt_answer"]).strip()
        is_correct = int(pred == gt)
        if pred is None:
            unparsed += 1
        correct += is_correct
        latencies.append(dt)
        by_cat[row["category"]].append(is_correct)
        by_subcat[row["subcategory"]].append(is_correct)

        rec = {
            "idx": idx,
            "category": row["category"],
            "subcategory": row["subcategory"],
            "question": row["question"],
            "gt_answer": gt,
            "gt_details": row.get("gt_answer_details", ""),
            "pred": pred,
            "correct": bool(is_correct),
            "latency_sec": round(dt, 3),
            "raw_output": strip_thinking(raw_out)[:400],
        }
        records.append(rec)
        if not is_correct:
            if len(failures) < 30:
                row["image"].convert("RGB").save(fail_img_dir / f"fail_{idx:04d}_{row['subcategory']}.png")
            failures.append(rec)

    summary = {
        "benchmark": "HallusionBench",
        "num_samples": n,
        "accuracy": round(correct / max(1, n), 4),
        "unparsed_count": unparsed,
        "avg_latency_sec": round(sum(latencies) / max(1, len(latencies)), 3),
        "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
        "by_subcategory": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_subcat.items())},
    }
    (out_dir / "hallusion_records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8"
    )
    (out_dir / "hallusion_failures.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in failures), encoding="utf-8"
    )
    return summary


def parse_point_norm1000(raw_text: str, img_w: int, img_h: int) -> tuple[float, float] | None:
    """Parse normalized [0, 1000] point or bbox center into pixel coordinates."""
    clean = strip_thinking(raw_text)
    box_m = re.search(r"\[?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]?", clean)
    if box_m:
        x1, y1, x2, y2 = (float(box_m.group(i)) for i in range(1, 5))
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        return (cx / 1000.0 * img_w, cy / 1000.0 * img_h)

    pt_m = re.search(r"\[?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]?", clean)
    if pt_m:
        x, y = float(pt_m.group(1)), float(pt_m.group(2))
        return (x / 1000.0 * img_w, y / 1000.0 * img_h)
    return None


def evaluate_screenspot(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 150,
    enable_thinking: bool = False,
    max_pixels: int | None = 1280 * 720,
) -> dict[str, Any]:
    """Evaluate baseline UI grounding accuracy on ScreenSpot-Pro."""
    shards = sorted(data_dir.glob("screenspot_pro_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No screenspot_pro_*.parquet files found in {data_dir}")
    ds_list = [Dataset.from_parquet(str(p)) for p in shards]
    ds = ds_list[0] if len(ds_list) == 1 else concatenate_datasets(ds_list)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "screenspot_failure_vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    hits = 0
    unparsed = 0
    latencies: list[float] = []
    by_ui_type: dict[str, list[int]] = defaultdict(list)
    by_group: dict[str, list[int]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for idx in tqdm(range(n), desc="ScreenSpot-Pro"):
        row = ds[idx]
        img = row["image"].convert("RGB")
        w, h = img.size
        bbox = row["bbox"]  # pixel [x1, y1, x2, y2]

        prompt = (
            f"Locate the UI element described as: '{row['instruction']}'.\n"
            "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
            '{"point": [x, y]}.'
        )
        raw_out, dt = run_inference(
            processor,
            model,
            img,
            prompt,
            max_new_tokens=256 if enable_thinking else 64,
            enable_thinking=enable_thinking,
            max_pixels=max_pixels,
        )
        pt = parse_point_norm1000(raw_out, w, h)
        if pt is None:
            unparsed += 1
            hit = 0
            dist = None
        else:
            px, py = pt
            x1, y1, x2, y2 = bbox
            hit = int(x1 <= px <= x2 and y1 <= py <= y2)
            gt_cx, gt_cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dist = round(((px - gt_cx) ** 2 + (py - gt_cy) ** 2) ** 0.5, 1)

        hits += hit
        latencies.append(dt)
        by_ui_type[row["ui_type"]].append(hit)
        by_group[row["group"]].append(hit)

        rec = {
            "idx": idx,
            "id": row["id"],
            "application": row["application"],
            "ui_type": row["ui_type"],
            "group": row["group"],
            "instruction": row["instruction"],
            "img_size": [w, h],
            "gt_bbox": bbox,
            "pred_pixel": [round(pt[0], 1), round(pt[1], 1)] if pt else None,
            "hit": bool(hit),
            "center_dist_px": dist,
            "latency_sec": round(dt, 3),
            "raw_output": strip_thinking(raw_out)[:200],
        }
        records.append(rec)
        if not hit:
            if len(failures) < 25:
                vis = img.copy()
                draw = ImageDraw.Draw(vis)
                draw.rectangle(bbox, outline=(0, 220, 0), width=4)
                if pt is not None:
                    r = 10
                    draw.ellipse((pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r), fill=(240, 30, 30))
                vis.save(vis_dir / f"fail_{idx:04d}_{row['application']}.png")
            failures.append(rec)

    summary = {
        "benchmark": "ScreenSpot-Pro",
        "num_samples": n,
        "max_pixels": max_pixels,
        "grounding_accuracy": round(hits / max(1, n), 4),
        "unparsed_count": unparsed,
        "avg_latency_sec": round(sum(latencies) / max(1, len(latencies)), 3),
        "by_ui_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_ui_type.items())},
        "by_group": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_group.items())},
    }
    (out_dir / "screenspot_records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8"
    )
    (out_dir / "screenspot_failures.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in failures), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline diagnostic for Qwen3.5-9B.")
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--out_dir", type=str, default="outputs/baseline_diag")
    parser.add_argument("--benchmark", choices=["hallusion", "screenspot", "all"], default="all")
    parser.add_argument("--max_samples", type=int, default=150)
    parser.add_argument("--max_pixels", type=int, default=1280 * 720)
    parser.add_argument("--enable_thinking", action="store_true")
    parser.add_argument("--shuffle_seed", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processor, model = load_vlm(args.model_path)

    summaries: dict[str, Any] = {}
    if args.benchmark in ("hallusion", "all"):
        summaries["hallusion"] = evaluate_hallusion(
            processor,
            model,
            Path(args.data_dir) / "hallusion_image.parquet",
            out_dir,
            max_samples=args.max_samples,
            enable_thinking=args.enable_thinking,
            shuffle_seed=args.shuffle_seed,
        )
    if args.benchmark in ("screenspot", "all"):
        summaries["screenspot"] = evaluate_screenspot(
            processor,
            model,
            Path(args.data_dir),
            out_dir,
            max_samples=args.max_samples,
            enable_thinking=args.enable_thinking,
            max_pixels=args.max_pixels,
        )

    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
