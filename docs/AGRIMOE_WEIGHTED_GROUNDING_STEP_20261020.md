# Reduced paired pressure with learnable projection

Prior full paired loss improved overall visual advantages but worsened correct-image CE
versus CE control and one source margin. Freezing the whole output projection improved
CE relative to paired control but destroyed much matching benefit. This new hypothesis
keeps projection/all bridge trainable and reduces paired pressure, not its learning rate.

- Control: crop CE. Candidate: `CE + .1*(species_pair - CE)`, i.e. CE + .05 absolute
  penalty + .05 interaction penalty, preserving the frozen margin1 source formula.
- Fixed .1, not an unregistered grid. Same parent, four repeatedly consumed Train,
  source/question/answer contracts, seed, full bridge, fresh AdamW, LR1e-5, WD.01,
  betas(.9,.999), eps1e-8, clip1, BF16 eval-with-grad, cap2/noise0/aux0, final one step.
- Same baseline/terminal conditions, 2 updates/4 backwards; training8/16,
  evaluation72/144, total80 Stage2/160 LM sample forwards; 0 generation.
- Before-cell/parent checks and baseline seal precede optimizer construction. Final
  matrices/checkpoints/trace sealed before effects. Known side channels/position
  changes mean no-prefix is not a verified whole-model text-only control.
- The weighted schema records actual training matrices in the sealed update evidence;
  independent CPU auditor reconstructs softplus terms/weighted micro-loss, not merely
  trusting the field. Checkpoints/deltas, whitelists, frozen state, 240 events and
  shared-campaign receipts are also checked; no GPU replay/full-base independent claim.
- Unchanged prospective gate: own CE decreases; CE not worse than matched control;
  both zero/wrong advantages and both source margins improve; neither source regresses.
  Partial tradeoffs fail; no gate changes, lucky checkpoint or promotion of control.
- Same global 8x1800s/4 GPU-wall-hour ledger, currently 3 slots used; 20GiB allocator,
  >=24000MiB free, one worker, zero automatic retries. Fresh low-occupancy approved GPU
  UUID pinned per registration. No foreign signals, raw artifact upload or data expansion.
- New branch/PR, old schema/config/results retained. Four-Train success, if any, only
  motivates follow-up; it cannot establish generalization, formal promotion or SOTA.

CPU group: 117 passed, including old/new synthetic worker-auditor flows and exact value/
gradient checks (FP64 mathematical tolerance 1e-12, no change to real replay tolerance),
invalid scale refusal and objective-evidence tampering rejection. Ruff/default metadata
validation pass. Actual execution requires separate frozen approved registration.

Read-only source/registration review also establishes that the existing pinned asset
was built from Train with 64 training rows and 16 probe rows, eight entities per source.
Those probes are excluded from new updates but not independent/unseen to the parent.
No such new row was selected/read for model evaluation here. A larger follow-up must
prospectively register its scope/selection and retain fixed evaluators; do not endlessly
optimize these four examples or relabel the old probe/Dev as independent confirmation.
