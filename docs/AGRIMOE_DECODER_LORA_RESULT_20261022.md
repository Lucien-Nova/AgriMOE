# Correct original-answer LoRA pilot: effect and grounding gate PASS

Runtime3b29939/controller0177089,config0352cb1077c1bfc6bb49414081e3a90b540b7d8c5599722b9770fcbefa93e49d.
CPU_AUDIT_PASS:1024originalTrain/actualcausalIDreceiptsindependentlyrebuilt;
256updates/1024backwards/1024teacherLM/1136Stage2/112nativegenerations/623genLM.
Fullfrozenruntimefingerprints/independentCPUsmallbankchecks/optimizersteps128perarm
andLoRAchangescope pass. Wall467.749354s,Torchpeak6726MiB. NotfullbaseGPUreplay.

|Condition|F1|EM|CDDMF1|PlantExpertF1|
|---|---:|---:|---:|---:|
|Parent/controlcorrect|.412500|.0625|.825000|0|
|Candidatecorrect|.529167|.1875|.850000|.208333|
|Candidatezero/wrong(each)|.454167|.0625|.825000|.083333|

Allfour originalpilotchecksPASS:gain+.116667,EMnotlower,nosourcedrop,
correctminuszero/wrong+.075. Retaincandidateforreplication,notformalpromotion.
Fixedfinal128,original64Trainorder8passes/16consumedparent-seenTrainprobes;
noindependentgeneralization/SOTA/newTest/Nativeclaim. Rawrows/weightsstaylocal.
CandidateTrainmeanCEperepoch1.544867,1.262787,1.109658,1.016402,.925398,.821269,
.738283,.671890;lossnotusedforcheckpointselection. Control1.587357->1.121634.

Portableisolatedsource4665pass/6skip/52historicaldeselected,87.33s,0originalproject
opensunderPythonaudithook(notOSsandbox). RequiredcompleteCIstillmustpassbefore
merge. Slot2/4reserved14400/28800s. Nextpriority ispairedTrainorder/seedreplication,
notanunrelatedarchitecturechange orlargerdata. Allseedsreported,notbestselected.
