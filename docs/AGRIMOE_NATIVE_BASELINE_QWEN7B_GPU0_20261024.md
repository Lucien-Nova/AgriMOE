# Qwen2.5-VL 7B native baseline on fixed Development subset

After the prior GPU4 resource-conflict failure, a separately registered GPU0 trial ran
the same 192-record stratified RGB Development subset with the same reference-free input
and post-generation scorer. It completed in the fixed budget with zero parameter updates.

- Primary macro dataset-task: **0.221765967908462**
- Primary micro: **0.22103831837714974**
- Primary macro answer-mode: **0.21952253398494592**
- Qwen3B on the identical subset: macro dataset-task 0.19500612149340793 and micro
  0.19518696538426483.
- The architecture/parameter/pretraining/FLOP differences are material; this is not an
  equal-budget SOTA comparison. The subset is consumed Development, not independent
  confirmation. No Test/Native content was accessed and no promotion is claimed.

Two campaign opportunities / 14,400 reserved seconds remain. Execution is disabled until
another hypothesis and registration are frozen.
