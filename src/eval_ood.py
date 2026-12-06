"""Out-of-distribution (OOD) and edge-case stress testing for Grounded Qwen3.5-9B.

Evaluates robustness under realistic visual degradations:
1. Low-bandwidth JPEG compression + Gaussian blur
2. Low-contrast / dimmed capture
3. Partial distractor occlusion (away from target ground-truth box)

AI Attribution: Degradation harness was drafted with AI assistance; non-overlapping
ground-truth occlusion placement and clean-vs-corrupted comparison setup were verified
on ScreenSpot-Pro.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path
from typing import Any

from datasets import Dataset
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from tqdm import tqdm

from diag_baseline import parse_point_norm1000, run_inference
from eval_adapter import load_model_with_adapters, load_weighted_adapter_soup
from zoom_pipeline import multicrop_ground_ui, zoom_ground_ui


def degrade_blur_jpeg(img: Image.Image) -> Image.Image:
    """Apply Gaussian blur and aggressive JPEG compression."""
    blurred = img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=1.2))
    buf = io.BytesIO()
    blurred.save(buf, format="JPEG", quality=25)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def degrade_low_contrast(img: Image.Image) -> Image.Image:
    """Dim brightness and compress contrast to simulate dark/washed-out screens."""
    dim = ImageEnhance.Brightness(img.convert("RGB")).enhance(0.55)
    return ImageEnhance.Contrast(dim).enhance(0.70)


def degrade_distractor_occlusion(img: Image.Image, gt_bbox: list[int], seed: int = 42) -> Image.Image:
    """Place an opaque distractor block outside gt_bbox to test spatial robustness."""
    out = img.convert("RGB").copy()
    w, h = out.size
    rng = random.Random(seed)
    bw, bh = int(w * 0.18), int(h * 0.18)
    for _ in range(25):
        ox1 = rng.randint(0, max(1, w - bw))
        oy1 = rng.randint(0, max(1, h - bh))
        ox2, oy2 = ox1 + bw, oy1 + bh
        # Ensure distractor never overlaps ground-truth target
        if ox2 < gt_bbox[0] or ox1 > gt_bbox[2] or oy2 < gt_bbox[1] or oy1 > gt_bbox[3]:
            draw = ImageDraw.Draw(out)
            draw.rectangle((ox1, oy1, ox2, oy2), fill=(32, 32, 36))
            break
    return out


def eval_condition(
    processor: Any,
    model: Any,
    ds: Dataset,
    n: int,
    condition: str,
    use_zoom: bool,
    use_multicrop: bool = False,
) -> dict[str, Any]:
    """Evaluate grounding accuracy on n samples under a given degradation condition."""
    hits = 0
    for idx in tqdm(range(n), desc=f"OOD-{condition}"):
        row = ds[idx]
        img = row["image"].convert("RGB")
        bbox = row["bbox"]
        if condition == "blur_jpeg":
            img = degrade_blur_jpeg(img)
        elif condition == "low_contrast":
            img = degrade_low_contrast(img)
        elif condition == "occlusion":
            img = degrade_distractor_occlusion(img, bbox, seed=42 + idx)

        if use_multicrop:
            res = multicrop_ground_ui(processor, model, img, row["instruction"])
            pt = res.final_point_px
        elif use_zoom:
            res = zoom_ground_ui(processor, model, img, row["instruction"], crop_fraction=0.45)
            pt = res.final_point_px
        else:
            prompt = (
                f"Locate the UI element described as: '{row['instruction']}'.\n"
                "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
                '{"point": [x, y]}.'
            )
            raw, _ = run_inference(processor, model, img, prompt, max_new_tokens=48, max_pixels=1280 * 720)
            pt = parse_point_norm1000(raw, *img.size)

        ok = int(pt is not None and bbox[0] <= pt[0] <= bbox[2] and bbox[1] <= pt[1] <= bbox[3])
        hits += ok
    return {"condition": condition, "num_samples": n, "accuracy": round(hits / max(1, n), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OOD robustness evaluation on ScreenSpot-Pro.")
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--second_adapter_path", type=str, default=None)
    parser.add_argument("--soup_adapters", nargs="+", default=None)
    parser.add_argument("--parquet_path", type=str, default="data/raw/screenspot_pro_00001.parquet")
    parser.add_argument("--out_dir", type=str, default="outputs/ood_eval")
    parser.add_argument("--max_samples", type=int, default=40)
    parser.add_argument("--use_zoom", action="store_true")
    parser.add_argument("--use_multicrop", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = Dataset.from_parquet(args.parquet_path)
    n = min(args.max_samples, len(ds))
    if args.soup_adapters:
        processor, model = load_weighted_adapter_soup(args.model_path, args.soup_adapters)
    else:
        processor, model = load_model_with_adapters(args.model_path, args.adapter_path, args.second_adapter_path)

    results = {}
    for cond in ["clean", "blur_jpeg", "low_contrast", "occlusion"]:
        results[cond] = eval_condition(processor, model, ds, n, cond, args.use_zoom, use_multicrop=args.use_multicrop)

    (out_dir / "ood_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
