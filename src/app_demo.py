"""Interactive Gradio Demo comparing Base Qwen3.5-9B vs. Grounded & DPO-Aligned Qwen3.5-9B.

Loads the base model + LoRA adapter once and toggles `disable_adapter()` for instant
side-by-side comparison of:
1. High-resolution UI grounding (with visual orange focus box and red/blue prediction overlays).
2. Anti-hallucination visual QA (with optional evidence zoom crop).

AI Attribution: Gradio UI layout was drafted with AI assistance; `load_demo_model` using
PEFT `add_weighted_adapter(..., combination_type="cat")` so `disable_adapter()` cleanly
restores Base Qwen3.5-9B without merged weights was custom-engineered.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gradio as gr
import torch
from datasets import Dataset
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from diag_baseline import parse_point_norm1000, run_inference, strip_thinking
from zoom_pipeline import (
    multicrop_ground_ui,
    render_zoom_overlay,
    verify_vqa_native_pair,
    zoom_ground_ui,
)


def load_sample_examples(data_dir: Path) -> tuple[list[list[Any]], list[list[Any]]]:
    """Load representative Base-fail -> Improved-hit examples for one-click demo testing."""
    ui_examples: list[list[Any]] = []
    ss_path = data_dir / "screenspot_pro_00001.parquet"
    if ss_path.exists():
        ds = Dataset.from_parquet(str(ss_path))
        for idx in [3, 9, 28, 49]:
            if idx < len(ds):
                r = ds[idx]
                ui_examples.append([r["image"].convert("RGB"), r["instruction"], 0.45, True])

    vqa_examples: list[list[Any]] = []
    hb_path = data_dir / "hallusion_image.parquet"
    if hb_path.exists():
        ds = Dataset.from_parquet(str(hb_path)).shuffle(seed=42)
        for idx in [4, 48, 63, 122]:
            if idx < len(ds):
                r = ds[idx]
                vqa_examples.append([r["image"].convert("RGB"), r["question"], True, True])

    return ui_examples, vqa_examples


def build_demo(processor: Any, model: Any, data_dir: Path) -> gr.Blocks:
    """Create the interactive two-tab Gradio application."""
    ui_examples, vqa_examples = load_sample_examples(data_dir)
    has_adapter = hasattr(model, "disable_adapter")

    def run_ui_comparison(image: Image.Image | None, instruction: str, crop_fraction: float, use_multicrop: bool):
        if image is None or not instruction.strip():
            return None, None, "Please upload an image and enter a UI target instruction."
        w, h = image.size
        prompt = (
            f"Locate the UI element described as: '{instruction}'.\n"
            "Respond ONLY with normalized coordinates in the [0, 1000] range as JSON: "
            '{"point": [x, y]}.'
        )
        if has_adapter:
            with model.disable_adapter():
                base_raw, base_dt = run_inference(processor, model, image, prompt, max_new_tokens=48, max_pixels=1280 * 720)
        else:
            base_raw, base_dt = run_inference(processor, model, image, prompt, max_new_tokens=48, max_pixels=1280 * 720)
        base_pt = parse_point_norm1000(base_raw, w, h)

        if has_adapter and hasattr(model, "peft_config"):
            for pref in ("ui_soup", "combined", "ui_sft"):
                if pref in model.peft_config:
                    model.set_adapter(pref)
                    break
        if use_multicrop:
            zoom_res = multicrop_ground_ui(processor, model, image, instruction)
            mode_label = "5-Scale Multi-Crop Consensus + LoRA Soup"
        else:
            zoom_res = zoom_ground_ui(
                processor,
                model,
                image,
                instruction,
                crop_fraction=float(crop_fraction),
            )
            mode_label = "2-Stage Zoom-in + LoRA"
        overlay = render_zoom_overlay(
            image,
            zoom_res.crop_box_px,
            stage1_pt=base_pt,
            final_pt=zoom_res.final_point_px,
        )
        crop_img = image.convert("RGB").crop(zoom_res.crop_box_px)

        report = (
            f"### Grounding Comparison ({w}x{h} px) — {mode_label}\n"
            f"- **Red Dot — Base Qwen3.5-9B (single-pass)**: `{[round(x, 1) for x in base_pt] if base_pt else 'unparsed'}` ({base_dt:.2f}s)\n"
            f"- **Orange Box — Final Focus Window**: `{list(zoom_res.crop_box_px)}`\n"
            f"- **Blue Dot — Grounded Improved**: `{[round(x, 1) for x in zoom_res.final_point_px] if zoom_res.final_point_px else 'unparsed'}` ({zoom_res.total_latency_sec:.2f}s)\n"
        )
        return overlay, crop_img, report

    def run_vqa_comparison(image: Image.Image | None, question: str, use_zoom_crop: bool, use_vcd: bool):
        if image is None or not question.strip():
            return None, "Please upload an image and enter a question.", ""
        prompt = (
            f"{question}\n"
            "Inspect the image carefully and answer strictly based on visual evidence. "
            "Begin your answer with 'Yes' or 'No' when applicable, followed by a concise explanation."
        )
        if has_adapter:
            with model.disable_adapter():
                base_raw, base_dt = run_inference(processor, model, image, prompt, max_new_tokens=128, max_pixels=1024 * 1024)
        else:
            base_raw, base_dt = run_inference(processor, model, image, prompt, max_new_tokens=128, max_pixels=1024 * 1024)
        base_ans = f"**Latency:** {base_dt:.2f}s\n\n{strip_thinking(base_raw)}"

        if has_adapter and hasattr(model, "peft_config"):
            for pref in ("dpo_v4", "dpo"):
                if pref in model.peft_config:
                    model.set_adapter(pref)
                    break

        if use_zoom_crop:
            alpha = 0.20 if use_vcd else 0.0
            if has_adapter and hasattr(model, "peft_config") and "dpo_v4" in model.peft_config:
                res = verify_vqa_native_pair(processor, model, image, question, vcd_alpha=alpha)
            elif has_adapter:
                with model.disable_adapter():
                    res = verify_vqa_native_pair(processor, model, image, question, vcd_alpha=alpha)
            else:
                res = verify_vqa_native_pair(processor, model, image, question, vcd_alpha=alpha)
            crop_img = image.convert("RGB").crop(res.crop_box_px)
            imp_ans = f"**Latency:** {res.total_latency_sec:.2f}s | **Focus Box:** `{list(res.crop_box_px)}`\n\n{res.answer_text}"
        else:
            imp_raw, imp_dt = run_inference(processor, model, image, prompt, max_new_tokens=128, max_pixels=1024 * 1024)
            crop_img = image
            imp_ans = f"**Latency:** {imp_dt:.2f}s\n\n{strip_thinking(imp_raw)}"

        return crop_img, base_ans, imp_ans

    with gr.Blocks(title="Grounded Qwen3.5-9B Demo") as demo:
        gr.Markdown(
            "# Grounded Qwen3.5-9B: Multi-Scale Zoom Perception + LoRA Soup + DPO + VCD\n"
            "Side-by-side comparison of **Base `Qwen3.5-9B`** vs. **Improved Model (5-Scale Multi-Crop: `73.99%` on all 396 ScreenSpot-Pro tasks vs `59.85%` base 4K)**."
        )
        with gr.Tab("UI Element Grounding (Multi-Crop + LoRA Soup)"):
            with gr.Row():
                ui_img = gr.Image(type="pil", label="Upload UI Screenshot")
                ui_overlay = gr.Image(type="pil", label="Prediction Overlay (Red=Base, Orange=Zoom Box, Blue=Improved)")
                ui_crop = gr.Image(type="pil", label="High-Res Zoomed Region")
            with gr.Row():
                ui_instr = gr.Textbox(label="UI Target Instruction", placeholder="e.g. enable text shadow")
                ui_frac = gr.Slider(0.25, 0.65, value=0.45, step=0.05, label="2-Stage Crop Fraction")
                ui_mc = gr.Checkbox(value=True, label="5-Scale Multi-Crop Consensus")
                ui_btn = gr.Button("Compare Grounding", variant="primary")
            ui_report = gr.Markdown()
            ui_btn.click(run_ui_comparison, inputs=[ui_img, ui_instr, ui_frac, ui_mc], outputs=[ui_overlay, ui_crop, ui_report])
            if ui_examples:
                gr.Examples(examples=ui_examples, inputs=[ui_img, ui_instr, ui_frac, ui_mc])

        with gr.Tab("Anti-Hallucination Visual QA (DPO v4 + Native Zoom + VCD)"):
            with gr.Row():
                vqa_img = gr.Image(type="pil", label="Upload Chart / Map / Image")
                vqa_crop = gr.Image(type="pil", label="Focused Evidence Crop (Native Res)")
            with gr.Row():
                vqa_q = gr.Textbox(label="Visual Question", placeholder="Ask a detail-sensitive question...")
                vqa_zoom = gr.Checkbox(value=True, label="Enable Native-Res Evidence Zoom")
                vqa_vcd = gr.Checkbox(value=True, label="Enable VCD Calibration")
                vqa_btn = gr.Button("Compare Answers", variant="primary")
            with gr.Row():
                vqa_base = gr.Markdown(label="Base Qwen3.5-9B")
                vqa_imp = gr.Markdown(label="Improved (DPO v4 + Zoom + VCD)")
            vqa_btn.click(run_vqa_comparison, inputs=[vqa_img, vqa_q, vqa_zoom, vqa_vcd], outputs=[vqa_crop, vqa_base, vqa_imp])
            if vqa_examples:
                gr.Examples(examples=vqa_examples, inputs=[vqa_img, vqa_q, vqa_zoom, vqa_vcd])

    return demo


def load_demo_model(
    model_path: str,
    adapter1: str | None = None,
    adapter2: str | None = None,
    ui_soup_specs: list[tuple[str, str, float]] | None = None,
    dpo_v4_path: str | None = None,
) -> tuple[Any, Any]:
    """Load base model and compose named unmerged adapters so `disable_adapter()` restores Base."""
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    valid_soup = [(name, path, w) for (name, path, w) in (ui_soup_specs or []) if Path(path).exists()]
    if len(valid_soup) >= 2:
        first_name, first_path, _ = valid_soup[0]
        model = PeftModel.from_pretrained(model, first_path, adapter_name=first_name)
        for name, path, _ in valid_soup[1:]:
            model.load_adapter(path, adapter_name=name)
        model.add_weighted_adapter(
            adapters=[n for n, _, _ in valid_soup],
            weights=[w for _, _, w in valid_soup],
            adapter_name="ui_soup",
            combination_type="cat",
        )
        if dpo_v4_path and Path(dpo_v4_path).exists():
            model.load_adapter(dpo_v4_path, adapter_name="dpo_v4")
        model.set_adapter("ui_soup")
    elif adapter1 and adapter2:
        model = PeftModel.from_pretrained(model, adapter1, adapter_name="ui_sft")
        model.load_adapter(adapter2, adapter_name="dpo")
        model.add_weighted_adapter(
            adapters=["ui_sft", "dpo"],
            weights=[1.0, 1.0],
            adapter_name="combined",
            combination_type="cat",
        )
        if dpo_v4_path and Path(dpo_v4_path).exists():
            model.load_adapter(dpo_v4_path, adapter_name="dpo_v4")
        model.set_adapter("combined")
    elif adapter1:
        model = PeftModel.from_pretrained(model, adapter1, adapter_name="ui_sft")
        if dpo_v4_path and Path(dpo_v4_path).exists():
            model.load_adapter(dpo_v4_path, adapter_name="dpo_v4")
            model.set_adapter("ui_sft")
    model.eval()
    return processor, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio side-by-side demo.")
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--adapter_path", type=str, default="models/checkpoints/qwen35_9b_ui_sft/final_adapter")
    parser.add_argument("--second_adapter_path", type=str, default="models/checkpoints/qwen35_9b_dpo_v2/final_adapter")
    parser.add_argument("--pro_adapter_path", type=str, default="models/checkpoints/qwen35_9b_ui_sft_pro/best_adapter")
    parser.add_argument("--v2_adapter_path", type=str, default="models/checkpoints/qwen35_9b_ui_sft_v2/best_adapter")
    parser.add_argument("--dpo_v4_path", type=str, default="models/checkpoints/qwen35_9b_dpo_v4/final_adapter")
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    adapter1 = args.adapter_path if Path(args.adapter_path).exists() else None
    adapter2 = args.second_adapter_path if Path(args.second_adapter_path).exists() else None
    if adapter2 and not adapter1:
        adapter1, adapter2 = adapter2, None
    soup_specs = [
        ("ui_sft", args.adapter_path, 0.70),
        ("ui_pro", args.pro_adapter_path, 0.30),
        ("ui_v2", args.v2_adapter_path, 0.25),
        ("dpo", args.second_adapter_path, 1.00),
    ]
    processor, model = load_demo_model(
        args.model_path,
        adapter1,
        adapter2,
        ui_soup_specs=soup_specs,
        dpo_v4_path=args.dpo_v4_path,
    )
    demo = build_demo(processor, model, Path(args.data_dir))
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
