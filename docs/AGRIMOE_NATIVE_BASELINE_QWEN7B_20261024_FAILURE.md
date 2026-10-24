# Qwen2.5-VL 7B baseline: charged resource-conflict failure

The fifth opportunity was preflight-clean but failed during model loading because GPU4
had a foreign process using approximately 36,890 MiB. Qwen7B load raised CUDA OOM before
any sample or parameter update. This is not a model-quality result. The foreign process
was not modified and no alternate GPU was selected because the campaign registration
fixed GPU4.

Execution is disabled. Three opportunities / 21,600 reserved seconds remain, but they
require a new registration and a GPU4 resource recheck. No Test/Native content was used.
