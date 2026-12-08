# Development-Slice Sweep Records (`[0:250]`)

Raw summaries from the hyperparameter, adapter and decoding sweeps run on the development slice
(`ScreenSpot-Pro [0:250]`, shuffled `HallusionBench (seed=42)[0:250]`; `zoom_screenspot_50` uses the first 50 rows).
They are the search history behind the configurations chosen in README Evaluation §1–§3. None of these
folders was used to pick anything on the held-out splits, and the final results in README §4 come from the
single full runs in `outputs/full_*`.

| Folder | What it tested | Backs (README) |
| :--- | :--- | :--- |
| `zoom_screenspot_50` | Two-image Stage-2 input `[global, crop]` (`8.0%` vs `26.0%` Stage 1) | Two-image collapse discovery that led to single-image Stage 2 |
| `eval_sft_zoom_250` | UI-SFT v1 + 2-stage zoom, no DPO (`55.6%`) | §1, ablation next to the UI-SFT v1 + DPO v2 + 2-Stage row |
| `exp_3stage_4p8mp_250` | 3-stage zoom with a 4.8 MP global pass (`64.4%` Stage 3) | §1 3-Stage `1440p` row (global resolution check) |
| `exp_3stage_sft_v2_ckpt300_250`, `exp_3stage_sft_v2_ckpt600_250` | 3-stage zoom with intermediate UI-SFT v2 checkpoints | §1 3-Stage row (checkpoint selection) |
| `exp_multicrop_sft_pro_best_dpov2_250`, `exp_multicrop_sft_pro_ckpt250_250`, `exp_multicrop_sft_pro_ckpt250_dpo_v2_250` | Multi-Crop v1 with single UI-SFT Pro checkpoints, with/without DPO v2 | §1 Multi-Crop v1 row (adapter choice) |
| `exp_multicrop_soup_v1_pro375_dpov2_250`, `exp_multicrop_v2_soup_085_045_250`, `exp_multicrop_v2_soup_pro_final_250`, `exp_multicrop_v2_sft_pro_final_dpov2_250` | LoRA soup weights and member choice for Multi-Crop v2 | §1 Soup / Soup4 Multi-Crop v2 rows |
| `exp_multicrop_v2_soup4_250` | Champion soup + 5-scale Multi-Crop (summary only, `71.2%`) | §1 Champion row (per-sample records: `exp_multicrop_v2_soup4_records_250`) |
| `exp_multicrop_v2_soup4_3200x1800_250`, `exp_multicrop_v2_soup4_tuned_250`, `exp_multicrop_v2_soup4_v2final_tuned_250` | Global resolution and crop-scale tuning around the champion | §1 Champion row (no variant beat `71.2%`) |
| `diag_hallusion_250` | Unshuffled HallusionBench baseline (`84.0%`, VS rows only) | Sampling-bias fix: all reported HallusionBench numbers use `shuffle(seed=42)` |
| `eval_dpo_hallusion_250` | DPO v1 (`RLHF-V` only) | §2 DPO v2 row (DPO v1 margin `+0.110` comparison) |
| `eval_vqa_zoom_sft_hallusion_250` | VQA-Zoom-SFT adapter alone (`74.0%`) | §2 `0.65*DPO v4 + 0.25*VQA-SFT` row (soup ingredient) |
| `exp_hallusion_multiview_base_250` | Single / pair-zoom / crop-only / 2K / multi-view VCD (pair zoom `80.0%`) | §2 Base + Native-Res Pair Zoom row |
| `exp_hallusion_pair_refine_250`, `exp_hallusion_pair_refine_dpo_v4_250` | Pair-zoom crop fraction `0.40/0.50/0.65` and multi-crop ensemble | §2 pair-zoom rows (crop fraction `0.50`) |
| `exp_hallusion_pair_vcd_dpov4_250`, `exp_hallusion_pair_vcd_dpov4_030_250`, `exp_hallusion_pair_vcd_dpov4_050_250`, `exp_hallusion_pair_vcd_dpov4_dpov2_250`, `exp_hallusion_pair_vcd_soup_250` | DPO v4 soup weights with pair zoom + VCD | §2 DPO v4 rows (weight selection) |
| `exp_hallusion_hybrid_base_250`, `exp_hallusion_hybrid_dpov4_065_250` | Confidence-gated free-form CoT vs single-token logits | §2 negative result (CoT `80.0% -> 70.8%`, `79.2% -> 76.8%`) |
| `exp_vcd_base_250`, `exp_vcd_noimage_base_250`, `exp_vcd_dpo_v2_250`, `exp_vcd_dpo_v3_250`, `exp_vcd_vqa_sft_dpo_v3_250`, `exp_vcd_vqa_zoom_sft_250` | VCD strength `alpha` sweep (`0 -> 1.0`) per adapter and prior type | §2 No-Image VCD rows (choice of `alpha` and no-image prior) |
