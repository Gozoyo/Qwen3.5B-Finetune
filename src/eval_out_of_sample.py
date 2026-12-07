"""Strict out-of-sample (held-out split) evaluation to check generalization and overfitting.

Evaluates completely unseen evaluation slices that were excluded from all training AND
excluded from all `[0:250]` development hyperparameter/weight sweeps:
1. ScreenSpot-Pro `[250:396]` (146 held-out rows across unseen `blender`, `photoshop`, `powerpoint`).
2. HallusionBench `(seed=42)[250:550]` (300 held-out rows across all 8 subcategories).

AI Attribution: Out-of-sample validation harness written for post-tuning generalization verification.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset
from tqdm import tqdm

from diag_baseline import parse_point_norm1000, parse_yes_no, run_inference
from eval_adapter import load_model_with_adapters, load_weighted_adapter_soup
from eval_zoom import load_screenspot_parquets
from zoom_pipeline import (
    compute_crop_box,
    multicrop_ground_ui,
    parse_bbox_or_point_norm1000,
    score_yes_no_logits_vqa,
    zoom_ground_ui,
)


def _count_vis_tokens(processor: Any, img: Any, prompt: str, max_pixels: int | None) -> int:
    """Count exact input tokens (vision + text) for a single VLM call."""
    use_img = img
    if max_pixels is not None and img.size[0] * img.size[1] > max_pixels:
        sc = (max_pixels / (img.size[0] * img.size[1])) ** 0.5
        use_img = img.resize((max(32, int(img.size[0] * sc)), max(32, int(img.size[1] * sc))))
    txt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": use_img}, {"type": "text", "text": prompt}]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inp = processor(text=[txt], images=[use_img], padding=True, return_tensors="pt")
    return int(inp["input_ids"].shape[1])


def eval_oos_screenspot(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    start_idx: int = 250,
    end_idx: int = 396,
    mode: str = "multicrop",
    single_max_pixels: int = 1280 * 720,
) -> dict[str, Any]:
    """Evaluate UI grounding on held-out ScreenSpot-Pro indices [start_idx, end_idx)."""
    full_ds = load_screenspot_parquets(data_dir)
    hi = min(end_idx, len(full_ds)) if end_idx > 0 else len(full_ds)
    ds = full_ds.select(range(start_idx, hi))
    n = len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    hits = 0
    latencies: list[float] = []
    in_tokens: list[int] = []
    err_dists: list[float] = []
    by_ui: dict[str, list[int]] = defaultdict(list)
    by_app: dict[str, list[int]] = defaultdict(list)
    by_group: dict[str, list[int]] = defaultdict(list)
    records: list[dict[str, Any]] = []

    for i in tqdm(range(n), desc=f"OOS-ScreenSpot[{start_idx}:{hi}]-{mode}"):
        row = ds[i]
        img = row["image"].convert("RGB")
        x1, y1, x2, y2 = row["bbox"]
        gx, gy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        prompt = (
            f"Locate the UI element described as: '{row['instruction']}'.\n"
            "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
            '{"point": [x, y]}.'
        )
        t0 = time.perf_counter()
        if mode == "multicrop":
            res = multicrop_ground_ui(processor, model, img, row["instruction"])
            pt = res.final_point_px
            w_img, h_img = img.size
            tok = _count_vis_tokens(processor, img, prompt, 2560 * 1440)
            for frac, mpx in ((0.55, 1920 * 1080), (0.40, 1920 * 1080), (0.28, None), (0.22, None)):
                cb = compute_crop_box(w_img, h_img, res.stage1_point_px, None, crop_fraction=frac, min_crop_px=384)
                tok += _count_vis_tokens(processor, img.crop(cb), prompt, mpx)
        elif mode == "zoom":
            res = zoom_ground_ui(processor, model, img, row["instruction"], crop_fraction=0.45, global_max_pixels=single_max_pixels)
            pt = res.final_point_px
            tok = _count_vis_tokens(processor, img, prompt, single_max_pixels) + _count_vis_tokens(processor, img.crop(res.crop_box_px), prompt, None)
        else:
            tok = _count_vis_tokens(processor, img, prompt, single_max_pixels)
            raw, _ = run_inference(processor, model, img, prompt, max_new_tokens=48, max_pixels=single_max_pixels)
            pt = parse_point_norm1000(raw, *img.size)
        dt = time.perf_counter() - t0
        latencies.append(dt)
        in_tokens.append(tok)
        dist = ((pt[0] - gx) ** 2 + (pt[1] - gy) ** 2) ** 0.5 if pt is not None else None
        if dist is not None:
            err_dists.append(dist)

        ok = int(pt is not None and x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2)
        hits += ok
        by_ui[row["ui_type"]].append(ok)
        by_app[row.get("application", "")].append(ok)
        by_group[row.get("group", "")].append(ok)
        records.append(
            {
                "global_idx": start_idx + i,
                "application": row.get("application", ""),
                "group": row.get("group", ""),
                "ui_type": row.get("ui_type", ""),
                "hit": bool(ok),
                "center_dist_px": round(dist, 2) if dist is not None else None,
                "in_tokens": tok,
                "latency_sec": round(dt, 3),
                "pred_pt": [round(pt[0], 1), round(pt[1], 1)] if pt else None,
                "gt_bbox": [float(v) for v in (x1, y1, x2, y2)],
            }
        )

    med_err = statistics.median(err_dists) if err_dists else None
    summary = {
        "benchmark": "ScreenSpot-Pro (Out-of-Sample)",
        "slice": f"[{start_idx}:{hi}]",
        "mode": mode,
        "single_max_pixels": single_max_pixels,
        "num_samples": n,
        "accuracy": round(hits / max(1, n), 4),
        "avg_latency_sec": round(sum(latencies) / max(1, len(latencies)), 3),
        "avg_in_tokens": round(sum(in_tokens) / max(1, len(in_tokens)), 1),
        "median_err_px": round(med_err, 2) if med_err is not None else None,
        "mean_err_px": round(sum(err_dists) / len(err_dists), 2) if err_dists else None,
        "by_ui_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_ui.items())},
        "by_application": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_app.items())},
        "by_group": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_group.items())},
    }
    (out_dir / "oos_records.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    (out_dir / "oos_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def eval_oos_hallusion(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    start_idx: int = 250,
    end_idx: int = 550,
    mode: str = "pair_vcd",
    shuffle_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate VQA accuracy on held-out HallusionBench indices [start_idx, end_idx)."""
    full_ds = Dataset.from_parquet(str(data_dir / "hallusion_image.parquet")).shuffle(seed=shuffle_seed)
    hi = min(end_idx, len(full_ds)) if end_idx > 0 else len(full_ds)
    ds = full_ds.select(range(start_idx, hi))
    n = len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    alphas = (0.0, 0.2, 0.35, 0.5, 1.0)
    hits_single = 0
    hits_pair_a = {a: 0 for a in alphas}
    hits_fused_a = {a: 0 for a in alphas}
    by_cat_single: dict[str, list[int]] = defaultdict(list)
    by_cat_pair020: dict[str, list[int]] = defaultdict(list)
    by_cat_fused10: dict[str, list[int]] = defaultdict(list)
    hb_records: list[dict[str, Any]] = []

    for i in tqdm(range(n), desc=f"OOS-Hallusion[{start_idx}:{hi}]-{mode}"):
        row = ds[i]
        orig = row["image"].convert("RGB")
        w0, h0 = orig.size
        img = orig
        if w0 * h0 > 1024 * 1024:
            sc = (1024 * 1024 / (w0 * h0)) ** 0.5
            img = orig.resize((max(32, int(w0 * sc)), max(32, int(h0 * sc))), orig.Resampling.BICUBIC if hasattr(orig, "Resampling") else 3)
        q = row["question"]
        gt = str(row["gt_answer"]).strip()

        prompt_s = (
            f"{q}\n"
            "Inspect the image carefully and answer strictly based on visual evidence. "
            "Begin your answer with 'Yes' or 'No' when applicable, followed by a concise explanation."
        )
        if mode == "single":
            raw, _ = run_inference(processor, model, img, prompt_s, max_new_tokens=96, max_pixels=1024 * 1024)
            ok = int(parse_yes_no(raw) == gt)
            hits_single += ok
            by_cat_single[row["category"]].append(ok)
            continue

        w, h = img.size
        s1_prompt = (
            f"To accurately answer: '{q}', identify the most relevant visual region in the image.\n"
            "Respond ONLY with a normalized bounding box in [0, 1000] coordinates as JSON: "
            '{"bbox": [x1, y1, x2, y2]}.'
        )
        s1_raw, _ = run_inference(processor, model, img, s1_prompt, max_new_tokens=48)
        cbox, pt1 = parse_bbox_or_point_norm1000(s1_raw, w, h)
        cb = compute_crop_box(w, h, pt1, cbox, crop_fraction=0.50, min_crop_px=384)
        sx, sy = w0 / w, h0 / h
        crop_orig = orig.crop((int(cb[0] * sx), int(cb[1] * sy), int(cb[2] * sx), int(cb[3] * sy)))
        if crop_orig.size[0] * crop_orig.size[1] > 1280 * 1280:
            sc_c = (1280 * 1280 / (crop_orig.size[0] * crop_orig.size[1])) ** 0.5
            crop_orig = crop_orig.resize(
                (max(32, int(crop_orig.size[0] * sc_c)), max(32, int(crop_orig.size[1] * sc_c))),
                3,
            )

        prompt_z = (
            f"{q}\n"
            "The first image shows the full view and the second image is a high-resolution zoomed crop of the key region. "
            "Verify strictly against the visual details in both images without guessing. "
            "Begin your answer with exactly 'Yes' or 'No', followed by a concise explanation."
        )
        d_single = score_yes_no_logits_vqa(processor, model, [img], prompt_s)
        d_pair = score_yes_no_logits_vqa(processor, model, [img, crop_orig], prompt_z)
        d_prior = score_yes_no_logits_vqa(processor, model, None, prompt_s)
        d_fused = 0.35 * d_single + 0.65 * d_pair

        ok_s = int(("1" if d_single >= 0 else "0") == gt)
        hits_single += ok_s
        by_cat_single[row["category"]].append(ok_s)
        for a in alphas:
            ok_p = int(("1" if (d_pair - a * d_prior) >= 0 else "0") == gt)
            ok_f = int(("1" if (d_fused - a * d_prior) >= 0 else "0") == gt)
            hits_pair_a[a] += ok_p
            hits_fused_a[a] += ok_f
            if a == 0.2:
                by_cat_pair020[row["category"]].append(ok_p)
            if a == 1.0:
                by_cat_fused10[row["category"]].append(ok_f)
        hb_records.append(
            {
                "shuffled_idx": start_idx + i,
                "category": row["category"],
                "subcategory": row["subcategory"],
                "gt": gt,
                "single_hit": bool(ok_s),
                "pair00_hit": bool(("1" if d_pair >= 0 else "0") == gt),
                "pair02_hit": bool(("1" if (d_pair - 0.2 * d_prior) >= 0 else "0") == gt),
                "fused00_hit": bool(("1" if d_fused >= 0 else "0") == gt),
                "fused10_hit": bool(("1" if (d_fused - 1.0 * d_prior) >= 0 else "0") == gt),
            }
        )

    if mode == "single":
        summary = {
            "benchmark": "HallusionBench (Out-of-Sample)",
            "slice": f"[{start_idx}:{hi}]",
            "mode": mode,
            "num_samples": n,
            "accuracy": round(hits_single / max(1, n), 4),
            "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_single.items())},
        }
    else:
        summary = {
            "benchmark": "HallusionBench (Out-of-Sample)",
            "slice": f"[{start_idx}:{hi}]",
            "mode": mode,
            "num_samples": n,
            "single_logit_acc": round(hits_single / max(1, n), 4),
            "pair_vcd_acc": {str(a): round(hits_pair_a[a] / max(1, n), 4) for a in alphas},
            "fused_vcd_acc": {str(a): round(hits_fused_a[a] / max(1, n), 4) for a in alphas},
            "single_by_cat": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_single.items())},
            "pair_020_by_cat": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_pair020.items())},
            "fused_100_by_cat": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_fused10.items())},
        }
    if hb_records:
        (out_dir / "oos_records.jsonl").write_text("\n".join(json.dumps(r) for r in hb_records), encoding="utf-8")
    (out_dir / "oos_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Out-of-sample evaluation on held-out slices.")
    parser.add_argument("--task", choices=["screenspot", "hallusion"], required=True)
    parser.add_argument("--mode", choices=["single", "zoom", "multicrop", "pair_vcd"], required=True)
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--second_adapter_path", type=str, default=None)
    parser.add_argument("--soup_adapters", nargs="+", default=None)
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--start_idx", type=int, default=250)
    parser.add_argument("--end_idx", type=int, default=550)
    parser.add_argument("--single_max_pixels", type=int, default=1280 * 720)
    args = parser.parse_args()

    if args.soup_adapters:
        processor, model = load_weighted_adapter_soup(args.model_path, args.soup_adapters)
    else:
        processor, model = load_model_with_adapters(args.model_path, args.adapter_path, args.second_adapter_path)

    if args.task == "screenspot":
        eval_oos_screenspot(
            processor,
            model,
            Path(args.data_dir),
            Path(args.out_dir),
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            mode=args.mode,
            single_max_pixels=args.single_max_pixels,
        )
    else:
        eval_oos_hallusion(
            processor,
            model,
            Path(args.data_dir),
            Path(args.out_dir),
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            mode=args.mode,
        )


if __name__ == "__main__":
    main()
