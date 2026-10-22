# Direct visual residual: new bounded replication / learning-rate campaign

User grants eight NEW opportunities after the closed v2 campaign. Maximum eight
reservations, 7200 seconds each / 57600 total, single worker, zero automatic retries.
GPU4 UUID `GPU-a680361b-b871-e0f3-0e03-2e317749d1b6`, shared allocator cap20GiB,
startup free>=24000MiB. No foreign processes touched. Historical budgets stay closed.

## Preregistered hypotheses and order

1. Four frozen-recipe replication trials, seeds20261032..20261035, residual W LR1e-3.
2. Four low-LR trials, same seeds and order, only W LR3e-4 changes.

No performance-dependent adaptation, early checkpoint selection, best-seed reporting,
or extra models. Parent restored fresh per arm, control W frozen zero; candidate W
trainable. All other v2 protocol settings remain identical:64Train,512original-answer
exposures/128updates per arm, CE+.1semanticaux, bridge+LoRA LR1e-5, fixed final128,
112nativegreedy requests, max96/min2. Same pinned pack and inputs. Inference sanitized,
original full-answer+EOS supervision independently audited. Same source-protected pilot
F1gain>=.02 over both parent/control, EM no drop, per-source F1drop<=.02, correct F1
beats zero/wrong by>=.02. The probes are16 repeatedly consumed parent-seen Train-derived
samples, NOT independent validation. No Test/Native/new data access authorized.

Recipe stability requires ALL FOUR new seeds pass ALL fixed pilot gates. Even4/4 is
only exploratory retention, not formal promotion or SOTA. Include earlier v2 outcomes
as historical context, never silently replace them. Compare both learning rates across
all four paired seeds; no filtering failures. Same-seed control repeatability is a
reproducibility check; mismatches require investigation, not score averaging to hide them.

Control5478681 vs candidate6002969 trainable parameters, +524288 W elements; not
parameter/FLOP-matched. Across the two candidate recipes only W LR changes, so comparison
can test the optimizer intervention, not prove architecture superior to strong baselines.
No expanded data, fair strong VLM baseline or untouched confirmation is supplied here.

## Entrypoints and evidence

`python -m scripts.train_agrimoe_direct_visual_residual_v3 --mode validate --config <registration>`
is metadata-only. Registered run requires explicit config SHA and approved GPU UUID.
`python -m scripts.run_agrimoe_residual_campaign_v3 --log-dir outputs/agrimoe_residual_campaign_20261022_v3_queue`
runs exactly the fixed eight IDs serially. Each run must finish and pass CPU audit before
the next starts. Contract/nonfinite/execution/audit failure closes the queue; no retries.
A valid performance failure is preserved and does not alter the preregistered order.

Five inherited FD/inode locks exclude all historical campaign workers. Frozen source
and config/plan/input fingerprints are checked before model execution. Queue logs,
weights, raw generations, references, targets and step receipts stay local ignored
outputs. Only aggregate reports/hashes enter Git. Queue automatically disables campaign
and workflow on normal completion or caught failure. No automatic PR merge.

CPU tests check both LR optimizer groups, original target identity, semantic receipts,
seal mutation rejection, paired seed registration, eight-reservation exhaustion, charged
failure, closed/old ID refusal, historical lock exclusion, queue stop and closure.
Required complete CI remains mandatory; portable-only green cannot authorize merging.
Each independent hypothesis uses a separate Draft PR/branch; registration dependency is
stacked on PR19. Scientific evidence, auditing, CI and promotion are separate decisions.
