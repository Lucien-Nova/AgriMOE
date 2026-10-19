# Frozen-prefix decision trace, Train-only

No training, SFT, new data selection, test evaluation, promotion or retries.
Use precisely the prior matched four Train rows and same-source different-species
donors. Compare parent and matched-v2 label_blind small bank, both frozen.
Use original questions and original target/donor answers (including case and
multi-token species). All conditioning labels cleared. Crop-token mean NLL
excludes EOS. Positive margin = donor NLL - target NLL favors target.
These two-candidate margins are NOT 8-way rank accuracy or free-generation EM.

For each original question compute correct and swapped-image Stage2 prefixes.
Then hold original Stage2/semantic routing inputs fixed while directly replacing
only decoder prefix: correct; wrong prefix; pair mean; all-zero decoder prefix;
pair-mean+4*(correct-pair-mean); correct+.01*(wrong-correct).
Token-dependent MoE routing remains part of the decoder response. Explicit
semantic routing scales are zero in this inherited tuning build; conclusions
are not a test of the full formal semantic-MoE configuration.
Zero decoder prefix is NOT identical to zero cached visual tokens upstream.
Pair-mean and amplified differences are interventions, potentially off-manifold;
responses do not prove an appropriate training fix or a good learned manifold.

Compute separate crop-NLL gradients wrt an external detached prefix leaf for
correct target/donor; subtract to obtain margin gradient. Save prefix tensors,
both gradients, raw NLL and contracts. Check parameters remain requires_grad
false and .grad None, restore parent after bank switching and verify full state
fingerprint. All measurements sealed before summary. CPU audit recomputes
geometry, NLL margins, means, hashes and budget; it does not rerun GPU gradients.

Budget: 16 Stage2 sample forwards, 96 candidate teacher-forced LM forwards,
16 prefix autograd calls, zero optimizer updates and zero fresh generations.
No interpretive pass/fail threshold or performance promotion. Inspect per-source
correct-minus-wrong margins, gradient projection on swap direction and amplified
response, avoiding equating nonzero gradients with useful visual reasoning.
Use GPU0 UUID, min24000MiB free, allocator cap20GiB, user-authorized sharing.
No formal Test, Native references, old assets edits or other process termination.
