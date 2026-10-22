# Equal-capacity visual-contrastive LoRA: first three of eight new opportunities

## Authorization and hypothesis

User granted eight new experiment opportunities after the previous four-slot campaign
closed. Retain the preceding per-trial ceiling of7200s: maximum8 reservations/57600s,
single model worker/sharedGPU,20GiB Torch allocator and startupfree>=24000MiB.
Control/loading/evaluation/failure count inside each reservation, no refunds/retries.
New campaign `research_campaign_20261022_v2`; all old registrations/ledgers unchanged.
Only first3 slots preregistered here; remaining5 require evidence-based unique
registrations before any launch. GPU4 UUID selected after current resource inspection;
GPU7 is occupied by another worker and must not be interfered with.

Previous original-order LoRA gain did not reproduce visual grounding across either
shuffled run. Hypothesis: explicit image/answer compatibility supervision, rather
than an increase in trainable language capacity, improves grounded generation.
Prior failed four-example bridge-only pairing is not positive evidence; this differs
in verified original-answer targets,64Train supervision,decoder LoRA in both arms,
and source-protected final free-generation evaluation. This remains falsifiable.

## Paired arms and objective

Both arms independently restore the same original parent and train the same bridge+
existing LoRA whitelist:235 tensors/5478681 elements. Frozen backbone/MoE/router,
zero cached residual, identical fresh AdamW1e-5/WD.01/betas(.9,.999)/eps1e-8,
micro1/accum4/clip1,8epochs/128updates/512correct exposures, BF16eval-with-grad,
aux0/noise0/capacity2/no language checkpointing. Fixedfinal128 only; no epoch choice.

Control: original full-answer mean causal CE includingEOS.
Candidate: CEcorrect + 0.5*softplus(0.2 + CEcorrect - CEwrong).
Both CEs use the original question/answer of the correct sample; wrong changes only
visual payload. Donor is lexicographically smallest sample_id among64Train rows of
the same source and a different entity. Metadata entities are used ONLY for this
Train supervision intervention, never inference conditioning/selection or probe donors.
No evaluation targets select Train donors. Runtime checks actual collated visual
payload against donor and sample/target/concept-clearing contracts before each forward.
Private receipt recordsactual IDs and visual metadata; auditor independently rebuilds
token IDs+EOS,512order,donors,loss arithmetic,seals,optimizer and frozen checkpoints.
CPU receipts are not an independent full-GPUweight replay or a proof of generalization.

Control512 and candidate1024 trainingLM/Stage2forwards =>1536trainingLM,
1648Stage2 total incl112generationrequests. Each has512 target-bearing correctexposures,
but candidate also512wrong-imageexposures: parameter/update matched, NOT FLOP/exposure
matched if wrong-imageexposures included. Single backward per joint loss,
1024backwards/256optimizerupdates total. Candidate joint two-forward graph uses
additional memory, cap remains20GiB. 1536 actualcausaltarget andvisualreceipts sealed.

## Seeds, data and fixed evaluation

Three seeds20261024/20261025/20261026 preregistered together before firstGPUexecution.
For each arm reset Python random.Random(seed); foreach8epochs shuffle fresh range64
with continuing RNG,concatenate512. Seed model RNG perarm. Allseed results retained,
not bestseed selected; performance failure alone does not skip later preregistered
seeds, but contract/frozen/nonfinite/audit failure stops further model execution
until diagnosed (no automatic retry/refund). No robustness claim from one positive.

Same hash-pinned64Train/16consumedparent-seenTrain-derivedprobes, no newdata/Test/
Native/independentconfirmation. Same original prompt/repair/processor,greedybatch1,
min2/max96,no stop/score changes. Parentcorrect16;bothfinalarms correct/zero/wrong16
=>112generationrequests/max10752generationLM. Probe wrongdonor rule unchanged.

Original pilot gate unchanged: candidateF1>=bothparent/control+.02,EMnotlower,
no source drop>.02,correct>=zero/wrong+.02. Candidate source protection relative
parent/control required; EM,sourceF1,zero/wrong scores reported. Alloutputssealed
before scoring; no rawlabels/predictions/weights/receipts in Git/chat.

## Integration

Unique branch and PR, full requiredCI mandatory; portable tests do not replace it.
Prior head2358e70 portableSUCCESS/fullunitFAIL; no requiredchecks skipped/removed.
Keep/reject candidates based on preregistered effect+protections+audits; merge model
changes only after all requiredCI passes. No autoformalpromotion from16Train probes.
Fair strongbaselines and genuinelyunconsumedconfirmation still required for SOTA.
