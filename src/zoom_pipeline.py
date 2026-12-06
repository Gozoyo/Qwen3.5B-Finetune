"""Two-stage Coarse-to-Fine Zoom-in Perception Pipeline for Qwen3.5-9B.

Implements active visual search / region zoom-in:
1. Stage 1 (Coarse): Proposes a target point or region of interest on a downscaled global view.
2. Stage 2 (Fine): Crops the high-resolution original image around the proposed region and
   re-evaluates at native pixel detail, mapping local coordinates back to global space.

AI Attribution: Pipeline module structure was scaffolded with AI assistance; Stage-2
single-image local cropping (replacing an initial two-image prompt that caused global/local
coordinate confusion) and crop-fraction tuning were designed and validated empirically.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image, ImageDraw

from diag_baseline import run_inference, strip_thinking


@dataclass
class ZoomResult:
    """Outputs and intermediate localization metadata from the two-stage zoom pipeline."""

    answer_text: str
    stage1_raw: str
    stage2_raw: str
    crop_box_px: tuple[int, int, int, int]
    stage1_point_px: tuple[float, float] | None
    final_point_px: tuple[float, float] | None
    total_latency_sec: float


def parse_bbox_or_point_norm1000(
    raw_text: str, img_w: int, img_h: int
) -> tuple[tuple[int, int, int, int] | None, tuple[float, float] | None]:
    """Parse normalized [0, 1000] bbox and/or center point into pixel space."""
    clean = strip_thinking(raw_text)
    box_m = re.search(
        r"\[?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]?",
        clean,
    )
    if box_m:
        x1, y1, x2, y2 = (float(box_m.group(i)) for i in range(1, 5))
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        px_box = (
            max(0, min(img_w - 1, int(x1 / 1000.0 * img_w))),
            max(0, min(img_h - 1, int(y1 / 1000.0 * img_h))),
            max(1, min(img_w, int(x2 / 1000.0 * img_w))),
            max(1, min(img_h, int(y2 / 1000.0 * img_h))),
        )
        cx = (px_box[0] + px_box[2]) / 2.0
        cy = (px_box[1] + px_box[3]) / 2.0
        return px_box, (cx, cy)

    pt_m = re.search(r"\[?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]?", clean)
    if pt_m:
        px = max(0.0, min(float(img_w - 1), float(pt_m.group(1)) / 1000.0 * img_w))
        py = max(0.0, min(float(img_h - 1), float(pt_m.group(2)) / 1000.0 * img_h))
        return None, (px, py)
    return None, None


def compute_crop_box(
    img_w: int,
    img_h: int,
    center_px: tuple[float, float] | None,
    coarse_box_px: tuple[int, int, int, int] | None = None,
    crop_fraction: float = 0.35,
    min_crop_px: int = 512,
) -> tuple[int, int, int, int]:
    """Compute a clamped high-resolution crop window around a Stage-1 proposal."""
    if center_px is None and coarse_box_px is None:
        cx, cy = img_w / 2.0, img_h / 2.0
    elif coarse_box_px is not None:
        x1, y1, x2, y2 = coarse_box_px
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    else:
        cx, cy = center_px  # type: ignore[misc]

    crop_w = max(min_crop_px, int(img_w * crop_fraction))
    crop_h = max(min_crop_px, int(img_h * crop_fraction))
    if coarse_box_px is not None:
        bw = coarse_box_px[2] - coarse_box_px[0]
        bh = coarse_box_px[3] - coarse_box_px[1]
        crop_w = max(crop_w, int(bw * 1.6))
        crop_h = max(crop_h, int(bh * 1.6))

    crop_w = min(img_w, crop_w)
    crop_h = min(img_h, crop_h)

    x1 = int(round(cx - crop_w / 2.0))
    y1 = int(round(cy - crop_h / 2.0))
    x1 = max(0, min(img_w - crop_w, x1))
    y1 = max(0, min(img_h - crop_h, y1))
    return (x1, y1, x1 + crop_w, y1 + crop_h)


def zoom_ground_ui(
    processor: Any,
    model: Any,
    image: Image.Image,
    instruction: str,
    global_max_pixels: int = 1280 * 720,
    crop_fraction: float = 0.45,
    enable_thinking: bool = False,
) -> ZoomResult:
    """Run two-stage coarse-to-fine grounding using single-image native crop in Stage 2."""
    img = image.convert("RGB")
    w, h = img.size

    stage1_prompt = (
        f"Locate the UI element described as: '{instruction}'.\n"
        "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
        '{"point": [x, y]}.'
    )
    stage1_raw, dt1 = run_inference(
        processor,
        model,
        img,
        stage1_prompt,
        max_new_tokens=128 if enable_thinking else 48,
        enable_thinking=enable_thinking,
        max_pixels=global_max_pixels,
    )
    coarse_box, pt1 = parse_bbox_or_point_norm1000(stage1_raw, w, h)
    crop_box = compute_crop_box(w, h, pt1, coarse_box, crop_fraction=crop_fraction)
    cx1, cy1, cx2, cy2 = crop_box
    crop_img = img.crop(crop_box)
    cw, ch = crop_img.size

    # Single-image Stage 2 avoids cross-image coordinate frame confusion in Qwen3.5
    stage2_prompt = (
        f"Locate the UI element described as: '{instruction}'.\n"
        "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
        '{"point": [x, y]}.'
    )
    stage2_raw, dt2 = run_inference(
        processor,
        model,
        crop_img,
        stage2_prompt,
        max_new_tokens=128 if enable_thinking else 48,
        enable_thinking=enable_thinking,
        max_pixels=None,
    )

    _, local_pt = parse_bbox_or_point_norm1000(stage2_raw, cw, ch)
    if local_pt is not None:
        final_pt = (cx1 + local_pt[0], cy1 + local_pt[1])
    else:
        final_pt = pt1

    return ZoomResult(
        answer_text=strip_thinking(stage2_raw),
        stage1_raw=strip_thinking(stage1_raw),
        stage2_raw=strip_thinking(stage2_raw),
        crop_box_px=crop_box,
        stage1_point_px=pt1,
        final_point_px=final_pt,
        total_latency_sec=dt1 + dt2,
    )


def zoom_verify_vqa(
    processor: Any,
    model: Any,
    image: Image.Image,
    question: str,
    crop_fraction: float = 0.50,
    enable_thinking: bool = False,
) -> ZoomResult:
    """Run two-stage zoom-in verification for hallucination-prone visual QA."""
    import torch
    import time

    img = image.convert("RGB")
    w, h = img.size

    stage1_prompt = (
        f"To accurately answer: '{question}', identify the most relevant visual region in the image.\n"
        "Respond ONLY with a normalized bounding box in [0, 1000] coordinates as JSON: "
        '{"bbox": [x1, y1, x2, y2]}.'
    )
    stage1_raw, dt1 = run_inference(
        processor,
        model,
        img,
        stage1_prompt,
        max_new_tokens=128 if enable_thinking else 48,
        enable_thinking=enable_thinking,
    )
    coarse_box, pt1 = parse_bbox_or_point_norm1000(stage1_raw, w, h)
    crop_box = compute_crop_box(w, h, pt1, coarse_box, crop_fraction=crop_fraction, min_crop_px=384)
    crop_img = img.crop(crop_box)

    stage2_prompt = (
        f"{question}\n"
        "The first image shows the full view and the second image is a high-resolution zoomed crop of the key region. "
        "Verify strictly against the visual details in both images without guessing. "
        "Begin your answer with exactly 'Yes' or 'No', followed by a concise explanation."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "image", "image": crop_img},
                {"type": "text", "text": stage2_prompt},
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
        images=[img, crop_img],
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    t0 = time.perf_counter()
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512 if enable_thinking else 96,
            do_sample=False,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt2 = time.perf_counter() - t0
    trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
    stage2_raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    return ZoomResult(
        answer_text=strip_thinking(stage2_raw),
        stage1_raw=strip_thinking(stage1_raw),
        stage2_raw=strip_thinking(stage2_raw),
        crop_box_px=crop_box,
        stage1_point_px=pt1,
        final_point_px=None,
        total_latency_sec=dt1 + dt2,
    )


def render_zoom_overlay(
    image: Image.Image,
    crop_box_px: tuple[int, int, int, int],
    stage1_pt: tuple[float, float] | None = None,
    final_pt: tuple[float, float] | None = None,
    gt_bbox: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Draw zoom crop window, predictions, and optional ground-truth bbox on the image."""
    vis = image.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    draw.rectangle(crop_box_px, outline=(255, 165, 0), width=5)
    if gt_bbox is not None:
        draw.rectangle(gt_bbox, outline=(0, 210, 0), width=4)
    if stage1_pt is not None:
        r = 9
        draw.ellipse(
            (stage1_pt[0] - r, stage1_pt[1] - r, stage1_pt[0] + r, stage1_pt[1] + r),
            fill=(235, 50, 50),
        )
    if final_pt is not None:
        r = 9
        draw.ellipse(
            (final_pt[0] - r, final_pt[1] - r, final_pt[0] + r, final_pt[1] + r),
            fill=(30, 144, 255),
        )
    return vis


def _euclidean_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def multicrop_ground_ui(
    processor: Any,
    model: Any,
    image: Image.Image,
    instruction: str,
    global_max_pixels: int = 2560 * 1440,
    enable_thinking: bool = False,
) -> ZoomResult:
    """5-scale coarse-to-fine UI grounding (1440p -> 0.55 -> 0.40 -> 0.28 -> 0.22) with spatial medoid."""
    orig = image.convert("RGB")
    w, h = orig.size
    prompt = (
        f"Locate the UI element described as: '{instruction}'.\n"
        "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
        '{"point": [x, y]}.'
    )

    t0 = time.perf_counter()
    raw1, _ = run_inference(
        processor, model, orig, prompt, max_new_tokens=48, enable_thinking=enable_thinking, max_pixels=global_max_pixels
    )
    box1, pt1 = parse_bbox_or_point_norm1000(raw1, w, h)

    cb2w = compute_crop_box(w, h, pt1, box1, crop_fraction=0.55, min_crop_px=448)
    c2w = orig.crop(cb2w)
    raw2w, _ = run_inference(
        processor, model, c2w, prompt, max_new_tokens=48, enable_thinking=enable_thinking, max_pixels=1920 * 1080
    )
    _, lp2w = parse_bbox_or_point_norm1000(raw2w, *c2w.size)
    pt2w = (cb2w[0] + lp2w[0], cb2w[1] + lp2w[1]) if lp2w is not None else pt1

    cb2a = compute_crop_box(w, h, pt1, box1, crop_fraction=0.40, min_crop_px=384)
    c2a = orig.crop(cb2a)
    raw2a, _ = run_inference(
        processor, model, c2a, prompt, max_new_tokens=48, enable_thinking=enable_thinking, max_pixels=1920 * 1080
    )
    _, lp2a = parse_bbox_or_point_norm1000(raw2a, *c2a.size)
    pt2a = (cb2a[0] + lp2a[0], cb2a[1] + lp2a[1]) if lp2a is not None else pt1

    coarse_cands = [(pt1, 0.7), (pt2w, 1.0), (pt2a, 1.1)]
    valid_c = [(p, wt) for p, wt in coarse_cands if p is not None]
    seed2b = (
        min(valid_c, key=lambda item: sum(w2 * _euclidean_dist(item[0], p2) for p2, w2 in valid_c))[0]
        if valid_c
        else None
    )
    cb2b = compute_crop_box(w, h, seed2b, None, crop_fraction=0.28, min_crop_px=480)
    c2b = orig.crop(cb2b)
    raw2b, _ = run_inference(
        processor, model, c2b, prompt, max_new_tokens=48, enable_thinking=enable_thinking, max_pixels=None
    )
    _, lp2b = parse_bbox_or_point_norm1000(raw2b, *c2b.size)
    pt2b = (cb2b[0] + lp2b[0], cb2b[1] + lp2b[1]) if lp2b is not None else seed2b

    if pt2a is not None and pt2b is not None and _euclidean_dist(pt2a, pt2b) <= 85.0:
        seed3 = ((pt2a[0] + pt2b[0]) / 2.0, (pt2a[1] + pt2b[1]) / 2.0)
    else:
        seed3 = pt2b or pt2a
    cb3 = compute_crop_box(w, h, seed3, None, crop_fraction=0.22, min_crop_px=448)
    c3 = orig.crop(cb3)
    raw3, _ = run_inference(
        processor, model, c3, prompt, max_new_tokens=48, enable_thinking=enable_thinking, max_pixels=None
    )
    _, lp3 = parse_bbox_or_point_norm1000(raw3, *c3.size)
    pt3 = (cb3[0] + lp3[0], cb3[1] + lp3[1]) if lp3 is not None else seed3

    all_cands = [(pt1, 0.75), (pt2w, 0.95), (pt2a, 1.05), (pt2b, 1.35), (pt3, 1.15)]
    valid_all = [(p, wt) for p, wt in all_cands if p is not None]
    med_pt = (
        min(valid_all, key=lambda item: sum(w2 * _euclidean_dist(item[0], p2) for p2, w2 in valid_all))[0]
        if valid_all
        else None
    )
    total_dt = time.perf_counter() - t0

    return ZoomResult(
        answer_text=strip_thinking(raw2b),
        stage1_raw=strip_thinking(raw1),
        stage2_raw=strip_thinking(raw3),
        crop_box_px=cb2b,
        stage1_point_px=pt1,
        final_point_px=med_pt,
        total_latency_sec=total_dt,
    )


def score_yes_no_logits_vqa(
    processor: Any,
    model: Any,
    images: list[Image.Image] | None,
    prompt_text: str,
) -> float:
    """Compute first-token logP('Yes') - logP('No') for VCD evidence calibration."""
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
        logp = torch.log_softmax(logits.float(), dim=-1)
    yes_ids = [processor.tokenizer.encode(t, add_special_tokens=False)[0] for t in ("Yes", "yes")]
    no_ids = [processor.tokenizer.encode(t, add_special_tokens=False)[0] for t in ("No", "no")]
    lp_yes = torch.logsumexp(logp[yes_ids], dim=0).item()
    lp_no = torch.logsumexp(logp[no_ids], dim=0).item()
    return lp_yes - lp_no


def verify_vqa_native_pair(
    processor: Any,
    model: Any,
    image: Image.Image,
    question: str,
    crop_fraction: float = 0.50,
    vcd_alpha: float = 0.20,
    enable_thinking: bool = False,
) -> ZoomResult:
    """Native-resolution Stage-2 crop verification with optional No-Image VCD calibration."""
    orig = image.convert("RGB")
    w0, h0 = orig.size
    img = orig
    if w0 * h0 > 1024 * 1024:
        sc = (1024 * 1024 / (w0 * h0)) ** 0.5
        img = orig.resize((max(32, int(w0 * sc)), max(32, int(h0 * sc))), Image.Resampling.BICUBIC)
    w, h = img.size

    s1_prompt = (
        f"To accurately answer: '{question}', identify the most relevant visual region in the image.\n"
        "Respond ONLY with a normalized bounding box in [0, 1000] coordinates as JSON: "
        '{"bbox": [x1, y1, x2, y2]}.'
    )
    t0 = time.perf_counter()
    stage1_raw, _ = run_inference(processor, model, img, s1_prompt, max_new_tokens=48)
    cbox, pt1 = parse_bbox_or_point_norm1000(stage1_raw, w, h)
    crop_box = compute_crop_box(w, h, pt1, cbox, crop_fraction=crop_fraction, min_crop_px=384)

    sx, sy = w0 / w, h0 / h
    crop_orig = orig.crop(
        (int(crop_box[0] * sx), int(crop_box[1] * sy), int(crop_box[2] * sx), int(crop_box[3] * sy))
    )
    if crop_orig.size[0] * crop_orig.size[1] > 1280 * 1280:
        sc_c = (1280 * 1280 / (crop_orig.size[0] * crop_orig.size[1])) ** 0.5
        crop_orig = crop_orig.resize(
            (max(32, int(crop_orig.size[0] * sc_c)), max(32, int(crop_orig.size[1] * sc_c))),
            Image.Resampling.BICUBIC,
        )

    prompt_z = (
        f"{question}\n"
        "The first image shows the full view and the second image is a high-resolution zoomed crop of the key region. "
        "Verify strictly against the visual details in both images without guessing. "
        "Begin your answer with exactly 'Yes' or 'No', followed by a concise explanation."
    )
    if vcd_alpha > 0.0 and not enable_thinking:
        d_pair = score_yes_no_logits_vqa(processor, model, [img, crop_orig], prompt_z)
        d_prior = score_yes_no_logits_vqa(processor, model, None, question + "\nBegin your answer with 'Yes' or 'No'.")
        calibrated = d_pair - vcd_alpha * d_prior
        verdict = "Yes" if calibrated >= 0 else "No"
        answer_text = f"{verdict} (calibrated logit margin={calibrated:+.2f}, raw={d_pair:+.2f}, prior={d_prior:+.2f})."
        stage2_raw = answer_text
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "image", "image": crop_orig},
                    {"type": "text", "text": prompt_z},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
        inputs = processor(text=[text], images=[img, crop_orig], padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=512 if enable_thinking else 96,
                do_sample=False,
            )
        trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
        stage2_raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        answer_text = strip_thinking(stage2_raw)
    dt = time.perf_counter() - t0
    orig_crop_box = (
        int(crop_box[0] * sx),
        int(crop_box[1] * sy),
        int(crop_box[2] * sx),
        int(crop_box[3] * sy),
    )

    return ZoomResult(
        answer_text=answer_text,
        stage1_raw=strip_thinking(stage1_raw),
        stage2_raw=strip_thinking(stage2_raw),
        crop_box_px=orig_crop_box,
        stage1_point_px=(pt1[0] * sx, pt1[1] * sy) if pt1 is not None else None,
        final_point_px=None,
        total_latency_sec=dt,
    )
