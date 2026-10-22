# Correct-target visual-semantic alignment v2: slots4–6 of eight

## Evidence and hypothesis

Allthreeequalcapacity wrong-imagecontrastive seeds failed fixedpilot gates (PR17,
commit66cb7b3). CandidatecorrectF1.454167/.475/.475 versusCEcontrol.454167/.516667/.475;
no reliable correct-versus-wrong visual advantage. Negative selection also concentrated
on2images/source (28/4),so this doesnot isolate the only reason for failure.
New hypothesis: directvisual-prefix semantic supervision bypasses weak image-sensitive
language-loss gradients. Not another weight/LR scan of that failed pair objective.
Historical semanticv1 trained on inference sentinel then wasterminated: no valid
original-answer effect claim from that run; oldprotocol/evidence remainunchanged.

## Fixed arms, targets and stream

Both independentlyrestore same originalparent,train91bridge+144LoRAtensors,
5478681elements,zero frozen cached residual, frozenbackbone/MoE/router/embeddingtable.
64Train/8epochs/128updates/512exposures perarm,micro1accum4,AdamW1e-5/WD.01/
betas(.9,.999)/eps1e-8/clip1,BF16eval-with-grad,aux0/noise0/capacity2,
no languagecheckpointing. Fixedfinal128;no intermediateprobe/epoch selection.

CE uses actualoriginalanswer+EOS,NOT inferenceblind(). Use answer-preserving
training_batch,assert actualcausal token IDs/positivecontiguouspositions before each
LMforward,save1024privatecausaltarget receipts for independent originalpack/tokenizer
reconstruction. Questions sanitized exactlyonce,conceptlabels/masks cleared.

Control CE+0*auxiliary;candidate CE+.1*auxiliary. Bothcomputeauxiliary;no new
trainableparameters. For eachsource,8literalentities come ONLYfrom64Trainmetadata
(4rows/class). Prototype is normalizedmean of frozenoriginalQweninputembedding rows
for entity tokenIDs. Auxiliary is CE of cosine(maskedmeanvisualprefix,8prototypes)/.1.
Train source/class arguments only enter loss,notcollation/generation/prompt/processor/
logitsfilter/candidaterestrictions. No prototype inferencehint or groundtruthconcepts.
Allnormalgeneration uses modelvisualinput only,originallabel-blindcontract.

Newfixedseeds20261027/28/29 registered togetherbeforeanyGPUexecution. FreshPython
random.Random(seed),8timesfreshlist(range64) shuffledwithcontinuinggenerator,
concatenate512;resetpairedstream/modelRNGperarm. Report all3seeds,notbestseed.
Performancefailurealone doesnot cancel remaining registeredseeds;contract/frozen/
nonfinite/auditfailure stopsfurthermodels pendingdiagnosis,noautomaticretry/refund.

## Evaluation and audit

Samehash-pinned64Train/16consumedparentseenTrainprobes only,no newdata/Test/Native/
independentconfirmation. Same originalprompt/repair/scorer/min2max96/greedybatch1/
wrongdonor. Parentcorrect16 + bothfinalarms correct/zero/wrong16 =>112requests.
256updates/1024backwards/1024trainingLM/1136Stage2/genLM<=10752.
Sameparameter/update/exposure/LMcounts;auxiliary adds work,not exactFLOPmatch.

Fixedoriginalpilotgate:candidateF1>=bothparent/control+.02,EMnotlower,no source drop
>.02,correct>=zero/wrong+.02. Fullsource metrics andallseed outcomesreported.
Seal checkpoints/optimizer/steps/targets/order/semanticreceipts/losscomponents/outputs
beforeanalysis. CPUauditor independentlyrebuilds originaltokenIDs/order andactual
semantic targetindex/tablefingerprint perforward; re-tokenizesTrainentitymetadata and
rebuilds prototypes from originalhashpinnedCPU safetensorrows; checks lossarithmetic,
optimizer/frozenbanks/seals/requests/originalgenerationscore. Not independentfullGPU
baseweightreplay. Privateweights/prototypes/targets/predictions remain local.

## Budget and integration

Existingnewcampaignresearch_campaign_20261022_v2:8x7200s/57600s,singleworker,
sharedleastoccupiedsufficientmemoryGPU UUIDpinned,20GiBallocator/startupfree24000MiB.
Slots1–3 completed;these3 executions charge slots4–6,leaving2unregisteredslots.
Loading/control/evaluation/failure included,no refunds/retries. Alloldledgerimmutable.
TargetfullCI mandatory,portablepassnotasubstitute;modelmerge requires effect+
protections+audit+allrequiredchecks. NoSOTA/promotion from consumedtinyTrainprobes.

CPUpreflight:30relatedtestsPASS/15.05s;realTrain frozenwordprototype8x2048 per source
reconstructed/audited with0model loads/forwards. OneinitialCPUcommand had a nonexistent
testfilename and exitedbeforecollection;correctedbyrepositorysearch,not a modeltrial.
