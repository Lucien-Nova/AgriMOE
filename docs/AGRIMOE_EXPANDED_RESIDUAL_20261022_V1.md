# Expanded direct visual residual campaign: new bounded authorization

User approves NEW at most8trials, <=7200seconds/trial and57600seconds total, failures
charged, no automatic retries/additions. Same single sharedGPU4 UUID
`GPU-a680361b-b871-e0f3-0e03-2e317749d1b6`, allocatorcap20GiB/startfree>=24000MiB.
Oldcampaigns stay closed. No sealedTest/Native content access. No controllerupstreampush.

## Data evidence before models

Allowlisted CPUaudit verifies formalTrain/Development provenance and manifests.
Formalcache SHA675806c5ba923e91d1fb2f17034a6ffaf31d6f9e61a942c8ac8cc20be51dd9ef
verified;23999Train/2283Development, six task IDs each. Cacheaudit sealed_test_used=false.
Train/DevelopmentpairID intersection0. Fullscale builders NOT reused: oldcode includes
historicalinternal_test subdivision; authorization does not permit relabeling it.

Known4867Developmentmanifest SHA2cc6982f58833dae32d55440462f93a7824544cceef9034848bfdcb0487e460a
was fullyconsumed by TWO completed historicalevaluations binding exactorderedidentitySHA.
No subset is independentconfirmation. Absence of otherhistory would not proveunconsumed.
No currentlyverified freshconfirmation cohort. Eighth confirmation slot remainsunused
unless qualifiednewprovenance and preregistration are established;neverreallocate tosearch.

Privateexpandedpack SHA89f7f9acf493ee3bccf25331a39f6f78e7f9dd9109ad8e517adb6f9e1886263a:
512uniqueTrain (256/source),192consumedDevelopment (16/source/task for2sources x6tasks).
Trainonlycropentitysupervision uses same8classes/source as oldpilot; classquotas cannot
be32each because scarceclasses have5/10totalrows. Sourcequota/classroundrobin without
replacement; allactualimbalancedcounts retained. No duplicatedpadding or bestscoreselection.
Old16probeIDs andtheirvisuals excluded fromnewTrain. Selected704IDs/visualgroups/cachevisual
hashesunique; selectedDevelopment has0cachevisual overlap against ALL23999formalTrain.
This is cachedfeaturecontentdeduplication, not proofagainst everyrawimage near-duplicate.
ActualCPUcollation checks512originalanswers preserved,704conceptconditionscleared and
704visualpayloads unchanged. No rawanswers/IDs/labels/tensors enterGit; only counts/hashes.

## Stages, not automatic model permission

1. One integritycontract:8updates/32correctTrainexposures perarm;fixed16firstrows from
   eachsource;12Development examples,one/source/task;parentcorrect +botharms(correct,
   zero,wrong)=84generations. Sharedbridge+LoRA LR1e-5;candidate WLR1e-3 only;bothCE+.1aux.
   Sameoriginalfreshparent perarm;fixedfinal8, no performancescoring/selection/gainclaim.
   16updates/64backward/64teacherLM/148Stage2/<=8064generationLM. Originalanswer+EOS
   receipts, exactcollatedvisuals, independentlyreconstructedTrainembeddingprototypes,
   optimizer/frozenbanks/runtimefingerprints/seals/leases audited before nextmodels.
   SevenFD/inodeleases excludeoldercampaignworkers. Source/config/controller/inputSHA
   frozenbeforeexecution. Contract/numeric/auditfailure stops pendingdiagnosis, no retry.
2. Three localnativebaseline opportunities planned, models/runtime/weightSHA/identical
   question+image/decode/scorer contracts must be separatelyregisteredbeforeexecution.
   Inventoryonly:Qwen2.5-VL3B/7B and LLaVA1.5-7B available; notruntime/weightverification.
3. Three expandedpairedTrain runs planned, fixedseeds/scoring/cross-taskprotections/
   bootstrapgroups/counts/timing separatelyregisteredbeforeexecution. No posthocgates.
4. Atmostone untouchedconfirmation onlyif genuinelyeligible andpriorgatespass.

Only stage1 is currentlyimplemented/registered. Existingbounded64Train/16probe runners
are NOT newexpandedtrainingentrypoints. Current512/192scope is RGBtwo-source,six-task,
not seven-datasetmultimodalprotection or SOTA benchmark coverage. Nativepretrainedbaselines
versus domainadaptedAgriMoE are NOT equalpretraining/domainexposure/parameter/FLOP comparisons.
Report allthese differences. RequiredcompleteCI mandatory, never portable-only merge.
RuntimeCPUaudits verify receipts andsealedsmallbanks; not independentfullGPUweightreplay.

## Commands (project root, GFM Python)

- `python -m scripts.agrimoe_expansion_data_audit_v1 --output outputs/agrimoe_expansion_data_audit_20261022_v1/summary.json` (alreadyrun,immutable)
- `python -m scripts.prepare_agrimoe_expanded_residual_pack_v1` (alreadyrun,immutable)
- `python -m scripts.train_agrimoe_expanded_contract_v1 --mode validate --config configs/development/agrimoe_expanded_contract_20261022_v1.json`
- Run/audit require explicitconfigSHA; run also pinnedGPUUUID. No automaticnextstage.

Allrawgenerations/references/weights/receipts staylocalignoredoutputs. PRs retainnegative
results and respectfullCI. Dataaudit orintegritypass is notperformanceimprovement,
formalpromotion, independentconfirmation, orSOTA. Budgetavailability does notjustify
repeatingconsumedprobe tuning or openingsealeddata.
