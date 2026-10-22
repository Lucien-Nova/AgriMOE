# Residual campaign v4: path-binding repair, seven remaining opportunities

Supersedes the closed v3 setup ONLY. User granted8new opportunities. v3 first launch
was rejected by `authorize()` before GPU/model/ledger reservation: controller_plan
incorrectly omitted `../autoresearch/`. The failed launch counts ONE opportunity,
not refunded/retried; historicalsource/config/failedsummary stay immutable. v4 has
at most7new registrations x7200sec=50400sec. Do not claim8real model runs.

Only the correct control-path binding and newly registered trial schedule differ
from v3; v3 scientific hypotheses/parent/Train/consumedprobe/scorer/decoder/fixedfinal
and parameter/fairness limitations remain. GPU4 UUID a680361b-b871-e0f3-0e03-2e317749d1b6,
sharedcap20GiB/startfree24000MiB/singleworker. Six FD/inode leases exclude older workers.
No Test/Native/newdata/independentconfirmation. No raw outputs/checkpoints in Git.

Fixed schedule: original WLR1e-3 replication seeds20261033,34,35 (3runs); then only
WLR3e-4 seeds20261033,34,35,36 (4runs). Sharedbridge+LoRA LR1e-5 unchanged. Paired
comparison uses33..35 ONLY, extra lowLR36 reported separately. Failedseed32 is not
retried. Each run has fresh originalparent control/candidate;128updates/512correct
originalanswerexposures per arm;CE+.1aux,112nativegreedyrequests. Notparam/FLOPmatched.

Originalpilotgate unchanged: candidateF1>=max(parent,control)+.02;EM>=both;sourceF1
loss<=.02 vsboth;correctF1>=zero/wrong+.02. Originalrecipe retention requiresALL3fresh
seeds pass ALLgates;lowLR retention requiresALL4pass. No bestseed, pooledoverride,
intermediatescoring, or performance-dependent schedule changes. Integrity/contract/
nonfinite/auditfailure closes queue;no automaticretry. Performancefailures retained.
Even all pass means exploratory retention only, NOT formalpromotion orSOTA. Priorv2
outcomes remain relevant. Strongbaselines/crosstaskprotection/unconsumedconfirmation
stillmissing. RequiredcompleteCI cannot be bypassed.

Newtests exercise realproject/controller directory geometry and fullauthorize()
path+runtimeSHA binding, wrongprefix/tamper refusal, ALL actualregistration paths;
synthetic optimizer/seal/target audits exercise both LR values. Queue serialauditbarrier,
closure,7slot exhaustion/chargedfailure and6historicalleases also tested.

Run: `python -m scripts.run_agrimoe_residual_campaign_v4 --log-dir outputs/agrimoe_residual_campaign_20261022_v4_queue`
from projectroot in GFM environment. Per-runlogs/raw/seals localoutputs only. Public
aggregate+hash reports appended to experiment_results; queue disablesexecution on
completion/caughtfailure. No automatic merge. v3 setupfailure PR retained; v4repair/
replication and laterlowLR use separate stackedDraftPRs.
