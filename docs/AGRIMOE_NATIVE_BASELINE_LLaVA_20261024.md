# LLaVA-1.5 7B native baseline on fixed Development subset

The eighth and final campaign opportunity completed the 192-record stratified RGB
Development subset after registering a model-specific fix for duplicate legacy image
markers. It used the existing LLaVA source root and CLIP vision tower, with no parameter
updates and no Test/Native access.

The metric aggregate is stored in `experiment_results/agrimoe_native_baseline_llava_20261024_v2_aggregate.json`.
This is consumed Development exploration only; LLaVA and AgriMoE/Qwen differ in tokenizer,
preprocessing, pretraining and compute. No independent confirmation, promotion or SOTA
claim is made. The campaign is exhausted: 8/8 opportunities, 0 remaining.
