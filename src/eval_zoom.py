"""Evaluate the Two-Stage Zoom-in Pipeline vs. single-pass baseline on HallusionBench and ScreenSpot-Pro.

AI Attribution: CLI evaluation loop was drafted with AI assistance and manually updated
with recovered/broken sample tracking, UI-type/subcategory breakdowns, and overlay export.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset, concatenate_datasets
from tqdm import tqdm

from diag_baseline import load_vlm, parse_yes_no
from zoom_pipeline import render_zoom_overlay, zoom_ground_ui, zoom_verify_vqa


def load_screenspot_parquets(data_dir: Path) -> Dataset:
    """Load and concatenate all available ScreenSpot-Pro parquet shards in data_dir."""
    shards = sorted(data_dir.glob("screenspot_pro_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No screenspot_pro_*.parquet files found in {data_dir}")
    datasets_list = [Dataset.from_parquet(str(p)) for p in shards]
    return datasets_list[0] if len(datasets_list) == 1 else concatenate_datasets(datasets_list)


def eval_zoom_screenspot(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 150,
    crop_fraction: float = 0.35,
    global_max_pixels: int = 1280 * 720,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Compare Stage-1 single-pass point accuracy against Stage-2 zoomed crop accuracy."""
    ds = load_screenspot_parquets(data_dir)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "screenspot_zoom_vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    s1_hits = 0
    s2_hits = 0
    recovered_by_zoom = 0
    broken_by_zoom = 0
    latencies: list[float] = []
    by_ui_type_s1: dict[str, list[int]] = defaultdict(list)
    by_ui_type_s2: dict[str, list[int]] = defaultdict(list)
    records: list[dict[str, Any]] = []

    for idx in tqdm(range(n), desc="Zoom-ScreenSpot-Pro"):
        row = ds[idx]
        img = row["image"].convert("RGB")
        bbox = tuple(row["bbox"])
        x1, y1, x2, y2 = bbox

        res = zoom_ground_ui(
            processor,
            model,
            img,
            row["instruction"],
            global_max_pixels=global_max_pixels,
            crop_fraction=crop_fraction,
            enable_thinking=enable_thinking,
        )
        p1 = res.stage1_point_px
        p2 = res.final_point_px
        h1 = int(p1 is not None and x1 <= p1[0] <= x2 and y1 <= p1[1] <= y2)
        h2 = int(p2 is not None and x1 <= p2[0] <= x2 and y1 <= p2[1] <= y2)

        s1_hits += h1
        s2_hits += h2
        if h2 > h1:
            recovered_by_zoom += 1
        elif h1 > h2:
            broken_by_zoom += 1

        latencies.append(res.total_latency_sec)
        by_ui_type_s1[row["ui_type"]].append(h1)
        by_ui_type_s2[row["ui_type"]].append(h2)

        if (h2 > h1 or not h2) and idx < 40:
            tag = "recovered" if h2 > h1 else "miss"
            overlay = render_zoom_overlay(img, res.crop_box_px, p1, p2, bbox)
            overlay.save(vis_dir / f"{tag}_{idx:04d}_{row['application']}.png")

        records.append(
            {
                "idx": idx,
                "id": row["id"],
                "application": row["application"],
                "ui_type": row["ui_type"],
                "group": row["group"],
                "instruction": row["instruction"],
                "gt_bbox": list(bbox),
                "crop_box_px": list(res.crop_box_px),
                "stage1_hit": bool(h1),
                "zoom_hit": bool(h2),
                "latency_sec": round(res.total_latency_sec, 3),
            }
        )

    summary = {
        "benchmark": "ScreenSpot-Pro (Zoom-in)",
        "num_samples": n,
        "crop_fraction": crop_fraction,
        "stage1_accuracy": round(s1_hits / max(1, n), 4),
        "zoom_accuracy": round(s2_hits / max(1, n), 4),
        "net_gain": round((s2_hits - s1_hits) / max(1, n), 4),
        "recovered_by_zoom": recovered_by_zoom,
        "broken_by_zoom": broken_by_zoom,
        "avg_latency_sec": round(sum(latencies) / max(1, len(latencies)), 3),
        "stage1_by_ui_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_ui_type_s1.items())},
        "zoom_by_ui_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_ui_type_s2.items())},
    }
    (out_dir / "screenspot_zoom_records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8"
    )
    return summary


def eval_zoom_hallusion(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 150,
    crop_fraction: float = 0.50,
    enable_thinking: bool = False,
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate Zoom-in VQA on HallusionBench."""
    ds = Dataset.from_parquet(str(data_dir / "hallusion_image.parquet"))
    if shuffle_seed is not None:
        ds = ds.shuffle(seed=shuffle_seed)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    correct = 0
    latencies: list[float] = []
    by_cat: dict[str, list[int]] = defaultdict(list)
    by_subcat: dict[str, list[int]] = defaultdict(list)
    records: list[dict[str, Any]] = []

    for idx in tqdm(range(n), desc="Zoom-HallusionBench"):
        row = ds[idx]
        res = zoom_verify_vqa(
            processor,
            model,
            row["image"],
            row["question"],
            crop_fraction=crop_fraction,
            enable_thinking=enable_thinking,
        )
        pred = parse_yes_no(res.answer_text)
        gt = str(row["gt_answer"]).strip()
        ok = int(pred == gt)
        correct += ok
        latencies.append(res.total_latency_sec)
        by_cat[row["category"]].append(ok)
        by_subcat[row["subcategory"]].append(ok)
        records.append(
            {
                "idx": idx,
                "category": row["category"],
                "subcategory": row["subcategory"],
                "question": row["question"],
                "gt_answer": gt,
                "pred": pred,
                "correct": bool(ok),
                "crop_box_px": list(res.crop_box_px),
                "latency_sec": round(res.total_latency_sec, 3),
                "answer": res.answer_text[:300],
            }
        )

    summary = {
        "benchmark": "HallusionBench (Zoom-in)",
        "num_samples": n,
        "crop_fraction": crop_fraction,
        "accuracy": round(correct / max(1, n), 4),
        "avg_latency_sec": round(sum(latencies) / max(1, len(latencies)), 3),
        "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
        "by_subcategory": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_subcat.items())},
    }
    (out_dir / "hallusion_zoom_records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Two-Stage Zoom-in Pipeline.")
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--out_dir", type=str, default="outputs/zoom_eval")
    parser.add_argument("--benchmark", choices=["hallusion", "screenspot", "all"], default="all")
    parser.add_argument("--max_samples", type=int, default=150)
    parser.add_argument("--crop_fraction", type=float, default=0.35)
    parser.add_argument("--enable_thinking", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processor, model = load_vlm(args.model_path)

    summaries: dict[str, Any] = {}
    if args.benchmark in ("screenspot", "all"):
        summaries["screenspot_zoom"] = eval_zoom_screenspot(
            processor,
            model,
            Path(args.data_dir),
            out_dir,
            max_samples=args.max_samples,
            crop_fraction=args.crop_fraction,
            enable_thinking=args.enable_thinking,
        )
    if args.benchmark in ("hallusion", "all"):
        summaries["hallusion_zoom"] = eval_zoom_hallusion(
            processor,
            model,
            Path(args.data_dir),
            out_dir,
            max_samples=args.max_samples,
            enable_thinking=args.enable_thinking,
        )
    (out_dir / "zoom_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
