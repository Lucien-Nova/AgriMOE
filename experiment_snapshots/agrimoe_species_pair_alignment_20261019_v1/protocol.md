# Fixed paired image/species connector training, 2026-10-19

Four existing Train samples (CDDM cherry/corn, PlantExpert apple/cherry).
No new selection, Dev/Test/Native reference use, independent confirmation or promotion.
Both arms start from matched-v2 label_blind.pt, not from the formal model or
separately selected best checkpoint. Both use blind conditioning with aux=0.

For each source, first selected sample supplies the SAME question, text embedding,
task and concept-free semantics for BOTH image views. Copy visual payload only.
Keep original answer spelling/case/templates, sample-balanced crop-token CE,
excluding EOS. At evaluation standard eight-candidate/free-generation uses the
original per-sample questions; paired flip diagnostics use source-fixed question.

Let Lij be mean crop-token NLL of answer j under image i, common question.
CE=(L00+L11)/2. m0=L01-L00; m1=L11-L10. Correct mapping requires m0>0,m1<0.
Absolute penalty=[softplus(1-m0)+softplus(1+m1)]/2.
Interaction penalty=softplus(1-(m0-m1)), cancelling a shared additive answer bias.
Control loss=CE; proposed loss=CE+0.5*absolute+0.5*interaction.
All four loss graphs are traversed (zero coefficient on unused CE off-diagonals),
matching candidate forwards/updates/backward calls; not a proof of identical walltime.
This differs from old whole-answer image-margin hinge with coefficient0.1:
it supervises species tokens, explicitly contrasts BOTH images and BOTH answers,
uses a common question and jointly requires absolute reversal and image interaction.

Each arm fixed32updates, pair micro1 x accumulation2 (four positive images),
AdamW lr1e-4/wd.01/betas(.9,.999)/eps1e-8, clip1, seed20261019.
Bridge-only; LM/LoRA/MoE frozen; eval-with-grad; capacity2; router noise0;
checkpointing disabled; semantic route scales remain0 in inherited tuning build.
Fresh optimizer and exact bank/seed reset between arms; fixed final checkpoint.

Total64updates,128backwards,256training Stage2 forwards,512training LM forwards.
Three evaluation phases: shared before, after control, after proposed.
Standard eval:288candidate LM,36prefix,36fresh generations (max96/min2).
Paired eval:36Stage2,72LM, zero new generation. Total Stage2 upper bound364.
Prior32updates in warm-start bank are historical and not counted as new training.

Gate: both source pairs correctly reverse; correct8-way crop>=.75 and >=.25 gain
vscontrol; >=.25 correct-minus-zero/wrong; freeF1 not worse than control; finite,
changed active, unchanged frozen, exact budget. Still diagnostic-only, no promotion.
Raw predictions, four-cell losses, histories, checkpoints/state audit sealed BEFORE
summary. CPU audit independently recomputes objective formula, summaries/budget,
bank invariants/hashes and gate. No automatic retry, added steps or seed search.
GPU0 explicit user shared authorization, >=24000MiB free, allocator cap20GiB.
No other user's processes terminated and old frozen artifacts never edited.
