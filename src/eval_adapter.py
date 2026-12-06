"""Unified evaluation runner for Base Qwen3.5-9B and LoRA SFT / DPO adapters.

Supports evaluating:
- Base model (single-pass or Zoom-in)
- LoRA SFT adapter (single-pass or Zoom-in)
- LoRA DPO adapter (single-pass or Zoom-in)
- Sequential SFT + DPO (by loading SFT, merging, then loading DPO adapter)

AI Attribution: Adapter-loading wrapper was drafted with AI assistance; sequential adapter
composition (`merge_and_unload` + second `PeftModel`) and shared zoom/single-pass dispatch
were adapted to unify all ablation runs under identical evaluation prompts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from diag_baseline import evaluate_hallusion, evaluate_screenspot
from eval_zoom import eval_zoom_hallusion, eval_zoom_screenspot


def load_model_with_adapters(
    model_path: str,
    adapter_path: str | None = None,
    second_adapter_path: str | None = None,
) -> tuple[Any, Any]:
    """Load base Qwen3.5-9B and optionally merge one or two sequential LoRA adapters."""
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter_path:
        print(f"Loading adapter 1: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        if second_adapter_path:
            print(f"Merging adapter 1 and loading adapter 2: {second_adapter_path}")
            model = model.merge_and_unload()
            model = PeftModel.from_pretrained(model, second_adapter_path)
    model.eval()
    return processor, model


def load_weighted_adapter_soup(
    model_path: str,
    adapter_specs: list[str],
) -> tuple[Any, Any]:
    """Load base model and sequentially merge weighted LoRA adapters (`path[:weight]`)."""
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
        print(f"Merging soup adapter: {path_str} (weight={weight})")
        peft_model = PeftModel.from_pretrained(model, path_str)
        if abs(weight - 1.0) > 1e-6:
            for module in peft_model.modules():
                if hasattr(module, "scaling") and isinstance(module.scaling, dict):
                    for key in list(module.scaling.keys()):
                        module.scaling[key] = module.scaling[key] * weight
        model = peft_model.merge_and_unload()
    model.eval()
    return processor, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3.5-9B variants on HallusionBench and ScreenSpot-Pro.")
    parser.add_argument("--model_path", type=str, default="models/Qwen3.5-9B")
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--second_adapter_path", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--benchmark", choices=["hallusion", "screenspot", "all"], default="all")
    parser.add_argument("--use_zoom", action="store_true")
    parser.add_argument("--max_samples", type=int, default=250)
    parser.add_argument("--crop_fraction", type=float, default=0.45)
    parser.add_argument("--shuffle_seed", type=int, default=42)
    parser.add_argument("--enable_thinking", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processor, model = load_model_with_adapters(
        args.model_path,
        adapter_path=args.adapter_path,
        second_adapter_path=args.second_adapter_path,
    )

    results: dict[str, Any] = {
        "adapter_path": args.adapter_path,
        "second_adapter_path": args.second_adapter_path,
        "use_zoom": args.use_zoom,
    }

    if args.benchmark in ("screenspot", "all"):
        if args.use_zoom:
            results["screenspot"] = eval_zoom_screenspot(
                processor,
                model,
                Path(args.data_dir),
                out_dir,
                max_samples=args.max_samples,
                crop_fraction=args.crop_fraction,
                enable_thinking=args.enable_thinking,
            )
        else:
            results["screenspot"] = evaluate_screenspot(
                processor,
                model,
                Path(args.data_dir),
                out_dir,
                max_samples=args.max_samples,
                enable_thinking=args.enable_thinking,
            )

    if args.benchmark in ("hallusion", "all"):
        if args.use_zoom:
            results["hallusion"] = eval_zoom_hallusion(
                processor,
                model,
                Path(args.data_dir),
                out_dir,
                max_samples=args.max_samples,
                enable_thinking=args.enable_thinking,
                shuffle_seed=args.shuffle_seed,
            )
        else:
            results["hallusion"] = evaluate_hallusion(
                processor,
                model,
                Path(args.data_dir) / "hallusion_image.parquet",
                out_dir,
                max_samples=args.max_samples,
                enable_thinking=args.enable_thinking,
                shuffle_seed=args.shuffle_seed,
            )

    (out_dir / "eval_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
