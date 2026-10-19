# Architecture boundary

AgriMoE owns multimodal data handling, pretraining, fusion, semantic query, MoE, language,
training, and evaluation modules. The official GFM repository remains an external, read-only
backbone source. `GFMBackboneAdapter` is the only integration boundary in the initial phase.

