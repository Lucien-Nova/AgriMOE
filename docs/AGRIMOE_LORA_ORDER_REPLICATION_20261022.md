# Two fixed Train-order/seed replications of corrected LoRA gain

## Reason to replicate rather than change architecture

Correct-target original-order trial3b29939 CPU_AUDIT_PASS/allpilotchecksPASS:
parent/controlF1.4125,LoRAcorrect.529167,zero/wrong.454167,EM.1875vs.0625.
Scope16consumedparent-seenTrainprobes;notindependentgeneralization. Test whether
this effect persists under two prospectivelyfixed Trainorderingseeds20261022 and
20261023. Allresults retained,neverchoosebestseed orcheckpoints. Originalorderrun
plus two shuffledruns is not three identicallydistributed shuffledseed replicates;
disclose thechangedstreamdesign,smallcohort andnoindependentconfirmation.

## Fixed factors and algorithm

Each trial separatelyrestores sameoriginalparent forcontrolbridge1792281elements
andcandidatebridge+existingLoRA5478681elements. Same64Train8passes,128updates/arm,
micro1accum4,512exposures/arm,originalfullanswerCE,AdamW1e-5/WD.01/betas(.9,.999),
eps1e-8/clip1,BF16eval-with-grad,aux0/noise0/capacity2. Fixedfinal128,nointermediate
probe/epochselection. No languagecheckpointing,frozenbase/MoE/router/zeroresidual.
ExtraLoRAparameters/compute disclosed,notFLOPmatched. No newarchitecture/inputlabels.

For each fixedseed create one Python random.Random(seed). For each of8epochs,
create fresh list(range(64)),shuffle with that same continuinggenerator,andconcatenate.
Resetthissequence perarm;seed_everything(seed) independently perarm. No label/probe
information constructs shuffles. Same pairedstream/controlcandidatepertrial.
Save private512indexorder alongside1024actualcausalID/sampleIDreceipts in jointseal.
CPU auditor independently regenerates exactindexsequence andtokenizes originalTrain
answers toverify actualcausaltargets,inaddition tofrozenchecks/128persistentAdamWsteps,
whitelist/requestcount/seal/receipts/scoring. No fullGPUbaseweightreplay claim.

## Evaluation, gates, resources

Same original16consumedTrain-derivedprobe,parentcorrect16 plus finalarms each
correct/zero/wrong16=112nativegreedy requests. Originalprompt/repair/processor/
min2/max96/batch1/scorer/wrongdonor unchanged. 256updates/1024backwards/1024teacherLM/
1136Stage2,genLM<=10752 pertrial. Allrawreferences/predictions/checkpoints/target
receipts/order sealedjointlybeforescoring,remainlocal. Eachseed assessed separately:
macro-sourceF1>=bothparent/control+.02,EMnotlower,nosourcedrop>.02,correct>=zero/wrong+.02.
All seeds reported whetherpass/fail;retentiononly,notSOTA/modelpromotion.

Remainingtwo slots3and4 ofexplicit4x7200s campaign:each7200s including loading,
control/eval/failures,noautomaticretry/norefunds,singleworker,threeinheritedlocks,
sharedGPU7UUIDselectedbyfreshpreflight,20GiBallocator/startupfree>=24000MiB.
Secondreplication doesnot depend on firstscore:bothseedhypotheses fixedbeforeeither.
Any trainingcontract/frozen/nonfinitefailure stopsandisdiagnosed,noblindretry.
NoTest/Native/newdata,norequiredCIbypass,mergeonlywithallrequiredchecks andaudits.
