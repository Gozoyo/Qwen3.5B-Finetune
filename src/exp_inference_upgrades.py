"""Experimental inference-time upgrades for Grounded Qwen3.5-9B.

Tests two training-free / test-time algorithms:
1. 3-Stage Iterative Coarse-to-Medium-to-Fine Zoom-in (`1080p -> 0.45 -> 0.20`) on ScreenSpot-Pro.
2. Visual Contrastive Decoding (VCD) + Zoom-in evidence calibration on HallusionBench.

AI Attribution: Experimental driver authored for iterative evaluation on EPIC GPUs.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import PeftModel
from PIL import Image, ImageFilter
from tqdm import tqdm

from diag_baseline import parse_yes_no, run_inference, strip_thinking
from eval_adapter import load_model_with_adapters
from eval_zoom import load_screenspot_parquets
from zoom_pipeline import compute_crop_box, parse_bbox_or_point_norm1000


def run_multiimage_inference(
    processor: Any,
    model: Any,
    images: list[Image.Image],
    prompt_text: str,
    max_new_tokens: int = 160,
    enable_thinking: bool = False,
) -> str:
    """Run generation with multiple images passed in the same user turn."""
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt_text}]
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
    raw = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
    return strip_thinking(raw)


def load_weighted_adapter_soup(
    model_path: str,
    adapter_specs: list[str],
) -> tuple[Any, Any]:
    """Load base model and merge arbitrary weighted LoRA adapters (`path[:weight]`)."""
    processor, model = load_model_with_adapters(model_path)
    for spec in adapter_specs:
        if ":" in spec and not spec.endswith(":"):
            path_str, weight_str = spec.rsplit(":", 1)
            try:
                weight = float(weight_str)
            except ValueError:
                path_str, weight = spec, 1.0
        else:
            path_str, weight = spec, 1.0
        peft_model = PeftModel.from_pretrained(model, path_str)
        if abs(weight - 1.0) > 1e-6:
            for module in peft_model.modules():
                if hasattr(module, "scaling") and isinstance(module.scaling, dict):
                    for key in list(module.scaling.keys()):
                        module.scaling[key] = module.scaling[key] * weight
        model = peft_model.merge_and_unload()
    model.eval()
    return processor, model


def run_screenspot_3stage(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 100,
    global_max_pixels: int = 1920 * 1080,
    stage2_frac: float = 0.45,
    stage3_frac: float = 0.45,
) -> dict[str, Any]:
    """Compare Stage-1, Stage-2, Stage-3, and Stage-2/3 blended UI grounding."""
    ds = load_screenspot_parquets(data_dir)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    hits_s1 = 0
    hits_s2 = 0
    hits_s3 = 0
    hits_blend = 0
    in_s2_box = 0
    in_s3_box = 0

    for idx in tqdm(range(n), desc="3Stage-ScreenSpot"):
        row = ds[idx]
        img = row["image"].convert("RGB")
        w, h = img.size
        x1, y1, x2, y2 = row["bbox"]
        gx, gy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        prompt = (
            f"Locate the UI element described as: '{row['instruction']}'.\n"
            "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
            '{"point": [x, y]}.'
        )

        # Stage 1: High-res global (1920x1080)
        raw1, _ = run_inference(processor, model, img, prompt, max_new_tokens=48, max_pixels=global_max_pixels)
        box1, pt1 = parse_bbox_or_point_norm1000(raw1, w, h)
        hits_s1 += int(pt1 is not None and x1 <= pt1[0] <= x2 and y1 <= pt1[1] <= y2)

        # Stage 2: Medium crop (~0.45 of original)
        cbox2 = compute_crop_box(w, h, pt1, box1, crop_fraction=stage2_frac, min_crop_px=384)
        if cbox2[0] <= gx <= cbox2[2] and cbox2[1] <= gy <= cbox2[3]:
            in_s2_box += 1
        crop2 = img.crop(cbox2)
        raw2, _ = run_inference(processor, model, crop2, prompt, max_new_tokens=48, max_pixels=1920 * 1080)
        _, lpt2 = parse_bbox_or_point_norm1000(raw2, *crop2.size)
        pt2 = (cbox2[0] + lpt2[0], cbox2[1] + lpt2[1]) if lpt2 is not None else pt1
        hits_s2 += int(pt2 is not None and x1 <= pt2[0] <= x2 and y1 <= pt2[1] <= y2)

        # Stage 3: Tight native crop (~0.45 of Stage 2 = ~0.20 of screen, min 560px)
        cw2, ch2 = crop2.size
        local_center = lpt2 if lpt2 is not None else (cw2 / 2.0, ch2 / 2.0)
        cbox3_rel = compute_crop_box(cw2, ch2, local_center, None, crop_fraction=stage3_frac, min_crop_px=560)
        cbox3 = (
            cbox2[0] + cbox3_rel[0],
            cbox2[1] + cbox3_rel[1],
            cbox2[0] + cbox3_rel[2],
            cbox2[1] + cbox3_rel[3],
        )
        if cbox3[0] <= gx <= cbox3[2] and cbox3[1] <= gy <= cbox3[3]:
            in_s3_box += 1
        crop3 = img.crop(cbox3)
        raw3, _ = run_inference(processor, model, crop3, prompt, max_new_tokens=48, max_pixels=None)
        _, lpt3 = parse_bbox_or_point_norm1000(raw3, *crop3.size)
        pt3 = (cbox3[0] + lpt3[0], cbox3[1] + lpt3[1]) if lpt3 is not None else pt2
        hits_s3 += int(pt3 is not None and x1 <= pt3[0] <= x2 and y1 <= pt3[1] <= y2)

        # Blend: if pt2 & pt3 agree closely (<60px) average them; otherwise trust tight Stage 3
        if pt2 is not None and pt3 is not None:
            dist = ((pt2[0] - pt3[0]) ** 2 + (pt2[1] - pt3[1]) ** 2) ** 0.5
            pt_b = ((pt2[0] + pt3[0]) / 2.0, (pt2[1] + pt3[1]) / 2.0) if dist <= 60.0 else pt3
        else:
            pt_b = pt3 or pt2
        hits_blend += int(pt_b is not None and x1 <= pt_b[0] <= x2 and y1 <= pt_b[1] <= y2)

    summary = {
        "num_samples": n,
        "global_max_pixels": global_max_pixels,
        "stage1_acc": round(hits_s1 / n, 4),
        "stage2_acc": round(hits_s2 / n, 4),
        "stage3_acc": round(hits_s3 / n, 4),
        "blend_acc": round(hits_blend / n, 4),
        "stage2_crop_recall": round(in_s2_box / n, 4),
        "stage3_crop_recall": round(in_s3_box / n, 4),
    }
    (out_dir / "summary_3stage.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def score_yes_no_logits(processor: Any, model: Any, images: list[Image.Image] | None, prompt_text: str) -> float:
    """Compute logP('Yes') - logP('No') at first assistant token via single forward pass."""
    if images:
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt_text}]
        messages = [{"role": "user", "content": content}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(model.device)
    else:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = processor(text=[text], padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1, :]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok = processor.tokenizer
    yes_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ["Yes", "yes"]]
    no_ids = [tok.encode(s, add_special_tokens=False)[0] for s in ["No", "no"]]
    lp_yes = torch.logsumexp(log_probs[yes_ids], dim=0).item()
    lp_no = torch.logsumexp(log_probs[no_ids], dim=0).item()
    return lp_yes - lp_no


def run_hallusion_vcd(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 250,
    shuffle_seed: int = 42,
    prior_mode: str = "blur",
) -> dict[str, Any]:
    """Evaluate Visual Contrastive Decoding (VCD) + Zoom-in across alpha values on HallusionBench."""
    ds = Dataset.from_parquet(str(data_dir / "hallusion_image.parquet")).shuffle(seed=shuffle_seed)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    alphas = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0]
    hits_by_alpha: dict[float, int] = {a: 0 for a in alphas}
    hits_zoom_by_alpha: dict[float, int] = {a: 0 for a in alphas}
    hits_fused_by_alpha: dict[float, int] = {a: 0 for a in alphas}
    by_cat: dict[str, list[int]] = defaultdict(list)

    for idx in tqdm(range(n), desc="VCD-HallusionBench"):
        row = ds[idx]
        img = row["image"].convert("RGB")
        w, h = img.size
        if w * h > 1024 * 1024:
            sc = (1024 * 1024 / (w * h)) ** 0.5
            img = img.resize((max(32, int(w * sc)), max(32, int(h * sc))), Image.Resampling.BICUBIC)
            w, h = img.size

        q = row["question"]
        gt = str(row["gt_answer"]).strip()

        # Stage 1 region box proposal
        s1_prompt = (
            f"To accurately answer: '{q}', identify the most relevant visual region in the image.\n"
            "Respond ONLY with a normalized bounding box in [0, 1000] coordinates as JSON: "
            '{"bbox": [x1, y1, x2, y2]}.'
        )
        s1_raw, _ = run_inference(processor, model, img, s1_prompt, max_new_tokens=48)
        cbox, pt1 = parse_bbox_or_point_norm1000(s1_raw, w, h)
        crop_box = compute_crop_box(w, h, pt1, cbox, crop_fraction=0.50, min_crop_px=384)
        crop_img = img.crop(crop_box)

        prompt_single = (
            f"{q}\n"
            "Inspect the image carefully and answer strictly based on visual evidence. "
            "Begin your answer with 'Yes' or 'No' when applicable, followed by a concise explanation."
        )
        prompt_zoom = (
            f"{q}\n"
            "The first image shows the full view and the second image is a high-resolution zoomed crop of the key region. "
            "Verify strictly against the visual details in both images without guessing. "
            "Begin your answer with exactly 'Yes' or 'No', followed by a concise explanation."
        )

        diff_single = score_yes_no_logits(processor, model, [img], prompt_single)
        diff_zoom = score_yes_no_logits(processor, model, [img, crop_img], prompt_zoom)
        if prior_mode == "noimage":
            prior_val = score_yes_no_logits(processor, model, None, prompt_single)
            diff_single_prior = prior_val
            diff_zoom_prior = prior_val
        else:
            blur_img = img.filter(ImageFilter.GaussianBlur(radius=28))
            blur_crop = crop_img.filter(ImageFilter.GaussianBlur(radius=28))
            diff_single_prior = score_yes_no_logits(processor, model, [blur_img], prompt_single)
            diff_zoom_prior = score_yes_no_logits(processor, model, [blur_img, blur_crop], prompt_zoom)

        fused_diff = 0.5 * diff_single + 0.5 * diff_zoom
        fused_prior = 0.5 * diff_single_prior + 0.5 * diff_zoom_prior
        for a in alphas:
            pred_s = "1" if (diff_single - a * diff_single_prior) >= 0.0 else "0"
            pred_z = "1" if (diff_zoom - a * diff_zoom_prior) >= 0.0 else "0"
            pred_f = "1" if (fused_diff - a * fused_prior) >= 0.0 else "0"
            hits_by_alpha[a] += int(pred_s == gt)
            hits_zoom_by_alpha[a] += int(pred_z == gt)
            hits_fused_by_alpha[a] += int(pred_f == gt)
            if a == 0.2:
                by_cat[row["category"]].append(int(pred_f == gt))

    summary = {
        "num_samples": n,
        "prior_mode": prior_mode,
        "single_vcd_acc": {str(a): round(hits_by_alpha[a] / n, 4) for a in alphas},
        "zoom_vcd_acc": {str(a): round(hits_zoom_by_alpha[a] / n, 4) for a in alphas},
        "fused_vcd_acc": {str(a): round(hits_fused_by_alpha[a] / n, 4) for a in alphas},
        "fused_vcd_020_by_cat": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
    }
    (out_dir / "summary_vcd.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_hallusion_multiview(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 250,
    shuffle_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Multi-View Evidence Fusion + gentle No-Image Prior calibration on HallusionBench."""
    ds = Dataset.from_parquet(str(data_dir / "hallusion_image.parquet")).shuffle(seed=shuffle_seed)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    alphas = [0.0, 0.1, 0.15, 0.2]
    hits_single, hits_pair, hits_crop, hits_hi = 0, 0, 0, 0
    hits_mv = {a: 0 for a in alphas}
    by_cat_best: dict[str, list[int]] = defaultdict(list)
    by_sub_best: dict[str, list[int]] = defaultdict(list)

    for idx in tqdm(range(n), desc="MultiView-Hallusion"):
        row = ds[idx]
        orig = row["image"].convert("RGB")
        w0, h0 = orig.size
        img = orig
        if w0 * h0 > 1024 * 1024:
            sc = (1024 * 1024 / (w0 * h0)) ** 0.5
            img = orig.resize((max(32, int(w0 * sc)), max(32, int(h0 * sc))), Image.Resampling.BICUBIC)
        hi_img = orig
        if w0 * h0 > 2048 * 2048:
            sc = (2048 * 2048 / (w0 * h0)) ** 0.5
            hi_img = orig.resize((max(32, int(w0 * sc)), max(32, int(h0 * sc))), Image.Resampling.BICUBIC)

        q = row["question"]
        gt = str(row["gt_answer"]).strip()
        w, h = img.size
        s1_prompt = (
            f"To accurately answer: '{q}', identify the most relevant visual region in the image.\n"
            "Respond ONLY with a normalized bounding box in [0, 1000] coordinates as JSON: "
            '{"bbox": [x1, y1, x2, y2]}.'
        )
        s1_raw, _ = run_inference(processor, model, img, s1_prompt, max_new_tokens=48)
        cbox, pt1 = parse_bbox_or_point_norm1000(s1_raw, w, h)
        # Map crop box to high-res original for maximum crop sharpness
        cbox_px = compute_crop_box(w, h, pt1, cbox, crop_fraction=0.50, min_crop_px=384)
        sx, sy = w0 / w, h0 / h
        crop_orig = orig.crop((int(cbox_px[0] * sx), int(cbox_px[1] * sy), int(cbox_px[2] * sx), int(cbox_px[3] * sy)))
        if crop_orig.size[0] * crop_orig.size[1] > 1280 * 1280:
            sc_c = (1280 * 1280 / (crop_orig.size[0] * crop_orig.size[1])) ** 0.5
            crop_orig = crop_orig.resize((max(32, int(crop_orig.size[0] * sc_c)), max(32, int(crop_orig.size[1] * sc_c))), Image.Resampling.BICUBIC)

        prompt_s = (
            f"{q}\n"
            "Inspect the image carefully and answer strictly based on visual evidence. "
            "Begin your answer with 'Yes' or 'No' when applicable, followed by a concise explanation."
        )
        prompt_z = (
            f"{q}\n"
            "The first image shows the full view and the second image is a high-resolution zoomed crop of the key region. "
            "Verify strictly against the visual details in both images without guessing. "
            "Begin your answer with exactly 'Yes' or 'No', followed by a concise explanation."
        )

        d_single = score_yes_no_logits(processor, model, [img], prompt_s)
        d_pair = score_yes_no_logits(processor, model, [img, crop_orig], prompt_z)
        d_crop = score_yes_no_logits(processor, model, [crop_orig], prompt_s)
        d_hi = score_yes_no_logits(processor, model, [hi_img], prompt_s)
        d_prior = score_yes_no_logits(processor, model, None, prompt_s)

        hits_single += int(("1" if d_single >= 0 else "0") == gt)
        hits_pair += int(("1" if d_pair >= 0 else "0") == gt)
        hits_crop += int(("1" if d_crop >= 0 else "0") == gt)
        hits_hi += int(("1" if d_hi >= 0 else "0") == gt)

        fused = 0.25 * d_single + 0.35 * d_pair + 0.15 * d_crop + 0.25 * d_hi
        for a in alphas:
            ok = int(("1" if (fused - a * d_prior) >= 0 else "0") == gt)
            hits_mv[a] += ok
            if a == 0.1:
                by_cat_best[row["category"]].append(ok)
                by_sub_best[row["subcategory"]].append(ok)

    summary = {
        "num_samples": n,
        "single_acc": round(hits_single / n, 4),
        "pair_zoom_acc": round(hits_pair / n, 4),
        "crop_only_acc": round(hits_crop / n, 4),
        "highres_2k_acc": round(hits_hi / n, 4),
        "multiview_vcd_acc": {str(a): round(hits_mv[a] / n, 4) for a in alphas},
        "multiview_010_by_cat": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_best.items())},
        "multiview_010_by_sub": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_sub_best.items())},
    }
    (out_dir / "summary_multiview.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_hallusion_pair_refine(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 250,
    shuffle_seed: int = 42,
) -> dict[str, Any]:
    """Sweep crop fractions & multi-crop pair fusion using full native-res original crops."""
    ds = Dataset.from_parquet(str(data_dir / "hallusion_image.parquet")).shuffle(seed=shuffle_seed)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    hits_40, hits_50, hits_65, hits_ens, hits_ens_vcd = 0, 0, 0, 0, 0
    alphas = (0.0, 0.2, 0.35, 0.5, 0.7, 1.0)
    vcd_ens_hits = {a: 0 for a in alphas}
    vcd_fuse_hits = {a: 0 for a in alphas}
    by_cat: dict[str, list[int]] = defaultdict(list)

    for idx in tqdm(range(n), desc="PairRefine-Hallusion"):
        row = ds[idx]
        orig = row["image"].convert("RGB")
        w0, h0 = orig.size
        img = orig
        if w0 * h0 > 1024 * 1024:
            sc = (1024 * 1024 / (w0 * h0)) ** 0.5
            img = orig.resize((max(32, int(w0 * sc)), max(32, int(h0 * sc))), Image.Resampling.BICUBIC)
        q = row["question"]
        gt = str(row["gt_answer"]).strip()
        w, h = img.size

        s1_prompt = (
            f"To accurately answer: '{q}', identify the most relevant visual region in the image.\n"
            "Respond ONLY with a normalized bounding box in [0, 1000] coordinates as JSON: "
            '{"bbox": [x1, y1, x2, y2]}.'
        )
        s1_raw, _ = run_inference(processor, model, img, s1_prompt, max_new_tokens=48)
        cbox, pt1 = parse_bbox_or_point_norm1000(s1_raw, w, h)
        sx, sy = w0 / w, h0 / h

        prompt_z = (
            f"{q}\n"
            "The first image shows the full view and the second image is a high-resolution zoomed crop of the key region. "
            "Verify strictly against the visual details in both images without guessing. "
            "Begin your answer with exactly 'Yes' or 'No', followed by a concise explanation."
        )

        scores = {}
        for cf in (0.40, 0.50, 0.65):
            cb = compute_crop_box(w, h, pt1, cbox, crop_fraction=cf, min_crop_px=384)
            crop_orig = orig.crop((int(cb[0] * sx), int(cb[1] * sy), int(cb[2] * sx), int(cb[3] * sy)))
            if crop_orig.size[0] * crop_orig.size[1] > 1280 * 1280:
                sc_c = (1280 * 1280 / (crop_orig.size[0] * crop_orig.size[1])) ** 0.5
                crop_orig = crop_orig.resize((max(32, int(crop_orig.size[0] * sc_c)), max(32, int(crop_orig.size[1] * sc_c))), Image.Resampling.BICUBIC)
            scores[cf] = score_yes_no_logits(processor, model, [img, crop_orig], prompt_z)

        d_prior = score_yes_no_logits(processor, model, None, q + "\nBegin your answer with 'Yes' or 'No'.")
        d_single = score_yes_no_logits(processor, model, [img], prompt_z.replace(
            "The first image shows the full view and the second image is a high-resolution zoomed crop of the key region. "
            "Verify strictly against the visual details in both images without guessing. ",
            "Inspect the image carefully and answer strictly based on visual evidence. ",
        ))
        d_ens = 0.30 * scores[0.40] + 0.45 * scores[0.50] + 0.25 * scores[0.65]
        d_fuse = 0.80 * d_ens + 0.20 * d_single

        hits_40 += int(("1" if scores[0.40] >= 0 else "0") == gt)
        hits_50 += int(("1" if scores[0.50] >= 0 else "0") == gt)
        hits_65 += int(("1" if scores[0.65] >= 0 else "0") == gt)
        ok_ens = int(("1" if d_ens >= 0 else "0") == gt)
        hits_ens += ok_ens
        hits_ens_vcd += int(("1" if (d_ens - 0.10 * d_prior) >= 0 else "0") == gt)
        for a in alphas:
            vcd_ens_hits[a] += int(("1" if (d_ens - a * d_prior) >= 0 else "0") == gt)
            vcd_fuse_hits[a] += int(("1" if (d_fuse - a * d_prior) >= 0 else "0") == gt)
        by_cat[row["category"]].append(ok_ens)

    summary = {
        "num_samples": n,
        "pair_cf_040_acc": round(hits_40 / n, 4),
        "pair_cf_050_acc": round(hits_50 / n, 4),
        "pair_cf_065_acc": round(hits_65 / n, 4),
        "multicrop_ensemble_acc": round(hits_ens / n, 4),
        "multicrop_vcd_010_acc": round(hits_ens_vcd / n, 4),
        "multicrop_vcd_sweep": {str(a): round(vcd_ens_hits[a] / n, 4) for a in alphas},
        "fused_vcd_sweep": {str(a): round(vcd_fuse_hits[a] / n, 4) for a in alphas},
        "multicrop_ens_by_cat": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
    }
    (out_dir / "summary_pair_refine.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_screenspot_multicrop(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 250,
    global_max_pixels: int = 2560 * 1440,
) -> dict[str, Any]:
    """Multi-scale Stage-2 (0.45 & 0.32) + Stage-3 (tight) spatial consensus grounding."""
    ds = load_screenspot_parquets(data_dir)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    hits_s1, hits_2a, hits_2b, hits_s3, hits_medoid, hits_weighted = 0, 0, 0, 0, 0, 0
    by_ui = defaultdict(list)

    for idx in tqdm(range(n), desc="MultiCrop-ScreenSpot"):
        row = ds[idx]
        img = row["image"].convert("RGB")
        w, h = img.size
        x1, y1, x2, y2 = row["bbox"]
        prompt = (
            f"Locate the UI element described as: '{row['instruction']}'.\n"
            "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
            '{"point": [x, y]}.'
        )

        def hit(pt: tuple[float, float] | None) -> int:
            return int(pt is not None and x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2)

        raw1, _ = run_inference(processor, model, img, prompt, max_new_tokens=48, max_pixels=global_max_pixels)
        box1, pt1 = parse_bbox_or_point_norm1000(raw1, w, h)
        hits_s1 += hit(pt1)

        # Stage 2a (0.45 crop) & Stage 2b (0.32 crop)
        cb2a = compute_crop_box(w, h, pt1, box1, crop_fraction=0.45, min_crop_px=384)
        c2a = img.crop(cb2a)
        raw2a, _ = run_inference(processor, model, c2a, prompt, max_new_tokens=48, max_pixels=1920 * 1080)
        _, lp2a = parse_bbox_or_point_norm1000(raw2a, *c2a.size)
        pt2a = (cb2a[0] + lp2a[0], cb2a[1] + lp2a[1]) if lp2a is not None else pt1
        hits_2a += hit(pt2a)

        cb2b = compute_crop_box(w, h, pt2a or pt1, None, crop_fraction=0.30, min_crop_px=512)
        c2b = img.crop(cb2b)
        raw2b, _ = run_inference(processor, model, c2b, prompt, max_new_tokens=48, max_pixels=None)
        _, lp2b = parse_bbox_or_point_norm1000(raw2b, *c2b.size)
        pt2b = (cb2b[0] + lp2b[0], cb2b[1] + lp2b[1]) if lp2b is not None else pt2a
        hits_2b += hit(pt2b)

        # Stage 3 tight native crop centered on consensus of pt2a & pt2b
        if pt2a is not None and pt2b is not None:
            d2 = ((pt2a[0] - pt2b[0]) ** 2 + (pt2a[1] - pt2b[1]) ** 2) ** 0.5
            seed3 = ((pt2a[0] + pt2b[0]) / 2.0, (pt2a[1] + pt2b[1]) / 2.0) if d2 <= 90.0 else pt2b
        else:
            seed3 = pt2b or pt2a
        cb3 = compute_crop_box(w, h, seed3, None, crop_fraction=0.18, min_crop_px=448)
        c3 = img.crop(cb3)
        raw3, _ = run_inference(processor, model, c3, prompt, max_new_tokens=48, max_pixels=None)
        _, lp3 = parse_bbox_or_point_norm1000(raw3, *c3.size)
        pt3 = (cb3[0] + lp3[0], cb3[1] + lp3[1]) if lp3 is not None else seed3
        hits_s3 += hit(pt3)

        # Spatial medoid across [pt1, pt2a, pt2b, pt3] weighted toward fine crops
        cands = [(pt1, 0.7), (pt2a, 1.0), (pt2b, 1.2), (pt3, 1.2)]
        valid = [(p, wt) for p, wt in cands if p is not None]
        if valid:
            best_p = min(
                valid,
                key=lambda item: sum(
                    w2 * (((item[0][0] - p2[0]) ** 2 + (item[0][1] - p2[1]) ** 2) ** 0.5)
                    for p2, w2 in valid
                ),
            )[0]
        else:
            best_p = None
        hits_medoid += hit(best_p)

        # Weighted cluster average if pt2b & pt3 agree (<=45px), else medoid
        if pt2b is not None and pt3 is not None and ((pt2b[0] - pt3[0]) ** 2 + (pt2b[1] - pt3[1]) ** 2) ** 0.5 <= 45.0:
            pt_w = ((pt2b[0] + pt3[0]) / 2.0, (pt2b[1] + pt3[1]) / 2.0)
        else:
            pt_w = best_p
        ok_w = hit(pt_w)
        hits_weighted += ok_w
        by_ui[row["ui_type"]].append(ok_w)

    summary = {
        "num_samples": n,
        "global_max_pixels": global_max_pixels,
        "stage1_acc": round(hits_s1 / n, 4),
        "stage2a_045_acc": round(hits_2a / n, 4),
        "stage2b_030_acc": round(hits_2b / n, 4),
        "stage3_018_acc": round(hits_s3 / n, 4),
        "medoid_acc": round(hits_medoid / n, 4),
        "cluster_weighted_acc": round(hits_weighted / n, 4),
        "weighted_by_ui_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_ui.items())},
    }
    (out_dir / "summary_multicrop.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_screenspot_multicrop_v2(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 250,
    global_max_pixels: int = 2560 * 1440,
) -> dict[str, Any]:
    """5-scale coarse-to-fine spatial consensus grounding (1440p -> 0.55 -> 0.40 -> 0.28 -> 0.22)."""
    ds = load_screenspot_parquets(data_dir)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    hits_s1, hits_2w, hits_2a, hits_2b, hits_s3 = 0, 0, 0, 0, 0
    hits_medoid, hits_consensus = 0, 0
    by_ui: dict[str, list[int]] = defaultdict(list)
    by_group: dict[str, list[int]] = defaultdict(list)
    med_by_ui: dict[str, list[int]] = defaultdict(list)
    med_by_group: dict[str, list[int]] = defaultdict(list)
    records: list[dict[str, Any]] = []

    for idx in tqdm(range(n), desc="MultiCropV2-ScreenSpot"):
        row = ds[idx]
        img = row["image"].convert("RGB")
        w, h = img.size
        x1, y1, x2, y2 = row["bbox"]
        prompt = (
            f"Locate the UI element described as: '{row['instruction']}'.\n"
            "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
            '{"point": [x, y]}.'
        )

        def hit(pt: tuple[float, float] | None) -> int:
            return int(pt is not None and x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2)

        def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
            return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

        raw1, _ = run_inference(processor, model, img, prompt, max_new_tokens=48, max_pixels=global_max_pixels)
        box1, pt1 = parse_bbox_or_point_norm1000(raw1, w, h)
        hits_s1 += hit(pt1)

        # Parallel coarse-medium views anchored at Stage 1
        cb2w = compute_crop_box(w, h, pt1, box1, crop_fraction=0.55, min_crop_px=448)
        c2w = img.crop(cb2w)
        raw2w, _ = run_inference(processor, model, c2w, prompt, max_new_tokens=48, max_pixels=1920 * 1080)
        _, lp2w = parse_bbox_or_point_norm1000(raw2w, *c2w.size)
        pt2w = (cb2w[0] + lp2w[0], cb2w[1] + lp2w[1]) if lp2w is not None else pt1
        hits_2w += hit(pt2w)

        cb2a = compute_crop_box(w, h, pt1, box1, crop_fraction=0.40, min_crop_px=384)
        c2a = img.crop(cb2a)
        raw2a, _ = run_inference(processor, model, c2a, prompt, max_new_tokens=48, max_pixels=1920 * 1080)
        _, lp2a = parse_bbox_or_point_norm1000(raw2a, *c2a.size)
        pt2a = (cb2a[0] + lp2a[0], cb2a[1] + lp2a[1]) if lp2a is not None else pt1
        hits_2a += hit(pt2a)

        # Center Stage 2b (0.28) on consensus of Stage 1, 2w, 2a
        coarse_pts = [(pt1, 0.7), (pt2w, 1.0), (pt2a, 1.1)]
        valid_c = [(p, wt) for p, wt in coarse_pts if p is not None]
        seed2b = (
            min(valid_c, key=lambda item: sum(w2 * dist(item[0], p2) for p2, w2 in valid_c))[0]
            if valid_c
            else None
        )
        cb2b = compute_crop_box(w, h, seed2b, None, crop_fraction=0.28, min_crop_px=480)
        c2b = img.crop(cb2b)
        raw2b, _ = run_inference(processor, model, c2b, prompt, max_new_tokens=48, max_pixels=None)
        _, lp2b = parse_bbox_or_point_norm1000(raw2b, *c2b.size)
        pt2b = (cb2b[0] + lp2b[0], cb2b[1] + lp2b[1]) if lp2b is not None else seed2b
        hits_2b += hit(pt2b)

        # Stage 3 (0.22) centered on consensus of 2a & 2b
        if pt2a is not None and pt2b is not None and dist(pt2a, pt2b) <= 85.0:
            seed3 = ((pt2a[0] + pt2b[0]) / 2.0, (pt2a[1] + pt2b[1]) / 2.0)
        else:
            seed3 = pt2b or pt2a
        cb3 = compute_crop_box(w, h, seed3, None, crop_fraction=0.22, min_crop_px=448)
        c3 = img.crop(cb3)
        raw3, _ = run_inference(processor, model, c3, prompt, max_new_tokens=48, max_pixels=None)
        _, lp3 = parse_bbox_or_point_norm1000(raw3, *c3.size)
        pt3 = (cb3[0] + lp3[0], cb3[1] + lp3[1]) if lp3 is not None else seed3
        hits_s3 += hit(pt3)

        all_cands = [(pt1, 0.75), (pt2w, 0.95), (pt2a, 1.05), (pt2b, 1.35), (pt3, 1.15)]
        valid = [(p, wt) for p, wt in all_cands if p is not None]
        if valid:
            med_pt = min(valid, key=lambda item: sum(w2 * dist(item[0], p2) for p2, w2 in valid))[0]
            # Smooth local cluster average within 45px around the spatial medoid
            cluster = [(p, wt) for p, wt in valid if dist(p, med_pt) <= 45.0]
            tot_w = sum(wt for _, wt in cluster)
            cons_pt = (
                sum(p[0] * wt for p, wt in cluster) / tot_w,
                sum(p[1] * wt for p, wt in cluster) / tot_w,
            )
        else:
            med_pt, cons_pt = None, None

        ok_m = hit(med_pt)
        hits_medoid += ok_m
        ok_c = hit(cons_pt)
        hits_consensus += ok_c
        by_ui[row["ui_type"]].append(ok_c)
        med_by_ui[row["ui_type"]].append(ok_m)
        if "group" in row:
            by_group[row["group"]].append(ok_c)
            med_by_group[row["group"]].append(ok_m)
        records.append(
            {
                "idx": idx,
                "instruction": row["instruction"],
                "ui_type": row.get("ui_type", ""),
                "group": row.get("group", ""),
                "gt_bbox": [float(v) for v in (x1, y1, x2, y2)],
                "stage1_pt": [round(pt1[0], 1), round(pt1[1], 1)] if pt1 else None,
                "stage2b_pt": [round(pt2b[0], 1), round(pt2b[1], 1)] if pt2b else None,
                "medoid_pt": [round(med_pt[0], 1), round(med_pt[1], 1)] if med_pt else None,
                "consensus_pt": [round(cons_pt[0], 1), round(cons_pt[1], 1)] if cons_pt else None,
                "stage1_hit": bool(hit(pt1)),
                "stage2w_hit": bool(hit(pt2w)),
                "stage2a_hit": bool(hit(pt2a)),
                "stage2b_hit": bool(hit(pt2b)),
                "stage3_hit": bool(hit(pt3)),
                "medoid_hit": bool(ok_m),
                "consensus_hit": bool(ok_c),
            }
        )

    summary = {
        "num_samples": n,
        "global_max_pixels": global_max_pixels,
        "stage1_acc": round(hits_s1 / n, 4),
        "stage2w_055_acc": round(hits_2w / n, 4),
        "stage2a_040_acc": round(hits_2a / n, 4),
        "stage2b_028_acc": round(hits_2b / n, 4),
        "stage3_022_acc": round(hits_s3 / n, 4),
        "medoid_acc": round(hits_medoid / n, 4),
        "cluster_consensus_acc": round(hits_consensus / n, 4),
        "medoid_by_ui_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(med_by_ui.items())},
        "medoid_by_group": {k: round(sum(v) / len(v), 4) for k, v in sorted(med_by_group.items())},
        "consensus_by_ui_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_ui.items())},
        "consensus_by_group": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_group.items())},
    }
    (out_dir / "multicrop_v2_records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8"
    )
    (out_dir / "summary_multicrop_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_hallusion_hybrid(
    processor: Any,
    model: Any,
    data_dir: Path,
    out_dir: Path,
    max_samples: int = 250,
    shuffle_seed: int = 42,
    uncertain_margin: float = 1.5,
) -> dict[str, Any]:
    """Evaluate native-crop pair evidence + confidence-gated CoT verification."""
    ds = Dataset.from_parquet(str(data_dir / "hallusion_image.parquet")).shuffle(seed=shuffle_seed)
    n = min(max_samples, len(ds)) if max_samples > 0 else len(ds)
    out_dir.mkdir(parents=True, exist_ok=True)

    hits_pair50 = 0
    hits_ens = 0
    hits_gated_cot = 0
    hits_always_cot = 0
    cot_triggered = 0
    by_cat_cot: dict[str, list[int]] = defaultdict(list)

    for idx in tqdm(range(n), desc="Hybrid-Hallusion"):
        row = ds[idx]
        orig = row["image"].convert("RGB")
        w0, h0 = orig.size
        img = orig
        if w0 * h0 > 1024 * 1024:
            sc = (1024 * 1024 / (w0 * h0)) ** 0.5
            img = orig.resize((max(32, int(w0 * sc)), max(32, int(h0 * sc))), Image.Resampling.BICUBIC)
        q = row["question"]
        gt = str(row["gt_answer"]).strip()
        w, h = img.size

        s1_prompt = (
            f"To accurately answer: '{q}', identify the most relevant visual region in the image.\n"
            "Respond ONLY with a normalized bounding box in [0, 1000] coordinates as JSON: "
            '{"bbox": [x1, y1, x2, y2]}.'
        )
        s1_raw, _ = run_inference(processor, model, img, s1_prompt, max_new_tokens=48)
        cbox, pt1 = parse_bbox_or_point_norm1000(s1_raw, w, h)
        sx, sy = w0 / w, h0 / h

        cb50 = compute_crop_box(w, h, pt1, cbox, crop_fraction=0.50, min_crop_px=384)
        crop50 = orig.crop((int(cb50[0] * sx), int(cb50[1] * sy), int(cb50[2] * sx), int(cb50[3] * sy)))
        if crop50.size[0] * crop50.size[1] > 1280 * 1280:
            sc_c = (1280 * 1280 / (crop50.size[0] * crop50.size[1])) ** 0.5
            crop50 = crop50.resize(
                (max(32, int(crop50.size[0] * sc_c)), max(32, int(crop50.size[1] * sc_c))),
                Image.Resampling.BICUBIC,
            )

        prompt_z = (
            f"{q}\n"
            "The first image shows the full view and the second image is a high-resolution zoomed crop of the key region. "
            "Verify strictly against the visual details in both images without guessing. "
            "Begin your answer with exactly 'Yes' or 'No', followed by a concise explanation."
        )
        d_50 = score_yes_no_logits(processor, model, [img, crop50], prompt_z)

        cb40 = compute_crop_box(w, h, pt1, cbox, crop_fraction=0.40, min_crop_px=384)
        crop40 = orig.crop((int(cb40[0] * sx), int(cb40[1] * sy), int(cb40[2] * sx), int(cb40[3] * sy)))
        if crop40.size[0] * crop40.size[1] > 1280 * 1280:
            sc_c = (1280 * 1280 / (crop40.size[0] * crop40.size[1])) ** 0.5
            crop40 = crop40.resize(
                (max(32, int(crop40.size[0] * sc_c)), max(32, int(crop40.size[1] * sc_c))),
                Image.Resampling.BICUBIC,
            )
        d_40 = score_yes_no_logits(processor, model, [img, crop40], prompt_z)
        d_ens = 0.55 * d_50 + 0.45 * d_40

        pred_50 = "1" if d_50 >= 0 else "0"
        pred_ens = "1" if d_ens >= 0 else "0"
        hits_pair50 += int(pred_50 == gt)
        hits_ens += int(pred_ens == gt)

        # Structured CoT verification when logit margin is uncertain (and log gated savings)
        if abs(d_ens) < uncertain_margin:
            cot_triggered += 1
            cot_prompt = (
                f"{q}\n"
                "Compare Image 1 (full image) and Image 2 (zoomed detail). "
                "Briefly state the exact visual observation in 2 short steps (check carefully for optical tricks, edited shapes, labels, or numbers), "
                "and end with 'Final Answer: Yes' or 'Final Answer: No'."
            )
            raw_cot = run_multiimage_inference(processor, model, [img, crop50], cot_prompt, max_new_tokens=160)
            tail = raw_cot.split("Final Answer:")[-1] if "Final Answer:" in raw_cot else raw_cot
            cot_pred = parse_yes_no(tail)
            if cot_pred == -1:
                cot_pred = parse_yes_no(raw_cot)
            pred_gated = str(cot_pred) if cot_pred != -1 else pred_ens
            pred_cot = pred_gated
        else:
            pred_gated = pred_ens
            pred_cot = pred_ens
        hits_always_cot += int(pred_cot == gt)
        ok_gated = int(pred_gated == gt)
        hits_gated_cot += ok_gated
        by_cat_cot[row["category"]].append(ok_gated)

    summary = {
        "num_samples": n,
        "uncertain_margin": uncertain_margin,
        "cot_triggered": cot_triggered,
        "pair50_acc": round(hits_pair50 / n, 4),
        "pair_40_50_ens_acc": round(hits_ens / n, 4),
        "always_cot_acc": round(hits_always_cot / n, 4),
        "gated_cot_acc": round(hits_gated_cot / n, 4),
        "gated_cot_by_cat": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_cot.items())},
    }
    (out_dir / "summary_hybrid.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "screenspot_3stage",
            "screenspot_multicrop",
            "screenspot_multicrop_v2",
            "hallusion_vcd",
            "hallusion_multiview",
            "hallusion_pair_refine",
            "hallusion_hybrid",
        ],
        required=True,
    )
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--second_adapter_path", type=str, default=None)
    parser.add_argument("--soup_adapters", nargs="+", default=None, help="Weighted LoRA specs path[:weight]")
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--global_max_pixels", type=int, default=1920 * 1080)
    parser.add_argument("--prior_mode", choices=["blur", "noimage"], default="blur")
    parser.add_argument("--uncertain_margin", type=float, default=1.5)
    args = parser.parse_args()

    if args.soup_adapters:
        processor, model = load_weighted_adapter_soup(args.model_path, args.soup_adapters)
    else:
        processor, model = load_model_with_adapters(args.model_path, args.adapter_path, args.second_adapter_path)
    if args.mode == "screenspot_3stage":
        run_screenspot_3stage(
            processor,
            model,
            Path(args.data_dir),
            Path(args.out_dir),
            max_samples=args.max_samples,
            global_max_pixels=args.global_max_pixels,
        )
    elif args.mode == "screenspot_multicrop":
        run_screenspot_multicrop(
            processor,
            model,
            Path(args.data_dir),
            Path(args.out_dir),
            max_samples=args.max_samples,
            global_max_pixels=args.global_max_pixels,
        )
    elif args.mode == "screenspot_multicrop_v2":
        run_screenspot_multicrop_v2(
            processor,
            model,
            Path(args.data_dir),
            Path(args.out_dir),
            max_samples=args.max_samples,
            global_max_pixels=args.global_max_pixels,
        )
    elif args.mode == "hallusion_vcd":
        run_hallusion_vcd(processor, model, Path(args.data_dir), Path(args.out_dir), max_samples=args.max_samples, prior_mode=args.prior_mode)
    elif args.mode == "hallusion_multiview":
        run_hallusion_multiview(processor, model, Path(args.data_dir), Path(args.out_dir), max_samples=args.max_samples)
    elif args.mode == "hallusion_hybrid":
        run_hallusion_hybrid(
            processor,
            model,
            Path(args.data_dir),
            Path(args.out_dir),
            max_samples=args.max_samples,
            uncertain_margin=args.uncertain_margin,
        )
    else:
        run_hallusion_pair_refine(processor, model, Path(args.data_dir), Path(args.out_dir), max_samples=args.max_samples)


if __name__ == "__main__":
    main()
