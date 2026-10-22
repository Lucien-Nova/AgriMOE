# First trial: real supervised-target contract validation

New explicitly approved4x7200s campaign,28800s total;one shared GPU worker,20GiB
allocator/startupfree>=24000MiB,pinnedleastoccupiedGPU7UUID,no automatic retries.
New ledger,allthree campaign locks inherited;oldexhausted ledgers unchanged.
First trial failure blocks all subsequent model trials,even with unused budget.

Prior LoRA/semantic v1 trained on inference sentinel. Those results remain invalid.
This trial uses original-answer-preserving training_batch and checks actual packed
causal IDs+EOS before every LM forward. Private receipts independently rebuilt by
CPU auditor from pinned original64Train/tokenizer,not runner loss summaries.
All64Train in original order,onepass per arm,16persistent AdamWupdates,micro1/accum4.
Control bridge1792281elements,candidatebridge+existingLoRA5478681;freshparent each,
sameoriginal answer CE/LR1e-5/WD.01/betas(.9,.999)/eps1e-8/clip1/seed20261021.
BF16 eval-with-grad,aux0/noise0/capacity2,frozenbackbone/MoE/router/zeroresidual;
no shared core,scorer,prompt,decoderprocessor or generation settings changed.
Sameexposures/updates,not equalparameters/FLOPs. Fixedfinal16,no intermediateprobe.

Onlypreviously approved64Train/16consumed Train-derived parent-seenprobe,noTest/
Native/independentconfirmation. Nativegreedy min2/max96,batch1,original repair,
wrongdonor firstlexicographic same-source/differententity. Parentcorrect16 then
bothfinalarmscorrect/zero/wrong16=112requests;32updates/128backwards/128teacherLM/
240Stage2,genLM<=10752. Allrawrefs/generations/checkpoints/optimizerstates/target
receipts/requesttrace jointly sealed before metrics. Scoresdescriptive only,
noeffectrequirement for contractpassing,noSOTA/promotion/mergeclaim.

Runtime audit whitelist/finite/frozenversion and fullfrozenbeforeafterfingerprints;
CPU audit smallbank frozenvalues,activechanges,LoRAcontrolunchanged/candidatechanged,
continuousoptimizer16steps,all128actualtargetreceipts,pinnedrefs,240requestorder,
fixedscorer,seal/provenance/receipts andresourcebudget. Fullbaseweightinvariance
relies on runtimefingerprints,not independentGPUreplay. Originaleightpass receipt
checker is reused on eightcopies of verifiedexact64row onepass receipts;request
trace separately enforces exactly64training calls/arm. Rawrows andweights local.

CPUintegration exercises actualcorrectedtrainingloop and fullaudit withreal16step
optimizerstates/targetreceipts perarm,plus tamper rejection. Campaignguard tests
threeinheritedlocks,4slotcap,no failure refund,and firstcontract gate. Shortcontract
pass only permits separatelyregisteredfull matchedtraining;doesnotvalidateSOTA.
