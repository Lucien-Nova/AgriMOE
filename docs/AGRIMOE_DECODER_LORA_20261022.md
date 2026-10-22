# Corrected-target full bridge-versus-LoRA comparison

## Prospective hypothesis, valid first-stage evidence

First real target contract trial cb719f5 completed305.205s,CPU_AUDIT_PASS. Both
role paths original64Train targets/actualcausalIDs verified;onepasscandidateF1
.433333 versusparent/control.4125 butwrongimage.433333,notgrounding success.
Earlier20261021LoRA/semantictraining isinvaliddueinferencesentinel,not scientific
evidence for or against LoRA. Retaincorrigendum;never silentlyreplace oldresults.

This independent fullcomparison tests whether128updates/8passes of correctly
supervised decoderLoRA improves nativegeneration andimagegrounding overbridge-only.
New trial restores originalparent separately perarm;no smokecheckpoint reuse.
Samepinned64Trainoriginalorder,512exposures/arm,micro1accum4,128updates/final128only.
SameAdamW1e-5/WD.01/betas(.9,.999)/eps1e-8/clip1/seed20261021,BF16eval-with-grad,
aux0/noise0/capacity2,no languagecheckpointing. Controlbridge1792281elements;
candidatebridge+existingLoRA5478681elements. Frozenbase/MoE/router/zeroresidual.
Exposure/updatesmatched,notparameter/FLOPmatched. Noarchitecture/labelinputchange.

## Fixed evaluation, checks, limits

Same16consumedparent-seenTrain-derivedprobes;parentcorrect16,eachfinalarm
correct/zero/wrong16=112nativegreedy requests. Originalprompt,repair,processor,
min2/max96,batch1,wrongdonor/scorer unchanged. 256updates/1024backwards/
1024teacherLM/1136Stage2,genLM<=10752. Fixedfinal128,no intermediateprobe.
Originalpilotgate:correctmacro-sourceF1>=parent/control+.02,EMnotlower,eachsource
notdrop>.02,correctF1>=zero/wrong+.02. Evenpass means consumedTrainpilotonly,
notgeneralization/SOTA/automaticmodelpromotion. NoTest/Native/newdata.

BeforeLMforward:originalbatchanswers,actualcausalIDs/EOS checked. Jointseal includes1024privatecausal-targetreceipts total:
512/control,512/candidate, independently rebuilt byCPU fromoriginalpack/tokenizer.
Rawpredictions/references/checkpoints/optimizerstates/targetreceipts/requesttrace
jointly sealed before scoring. CPUauditor continuous128AdamWsteps/arm,smallbank
frozenvalues,LoRAchangescope,full1136requestorder/budget,seal/receipt/scoring checks.
Fullbasefrozeninvarianceusesruntimefingerprints,notindependentGPUreplay. Rawrows
andweightslocalonly,reviewedaggregatesinGit. CompleteCIstillmandatory.

Secondslotofexplicit4x7200s campaign;firstcontractpassed. Full7200s reservation,
control/loading/evalincluded;singleworker,threeinheritedlocks,sharedleastoccupied
GPU7UUID/20GiB/startupfree>=24000MiB,noautomaticretry,nofailurerefund.
RelatedCPUtests include fullreal128optimizersteps/arm andindependentreceipt audit.
