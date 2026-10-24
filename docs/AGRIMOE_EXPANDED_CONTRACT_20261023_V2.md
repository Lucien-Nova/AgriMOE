# Expanded contract v2 result

The second charged opportunity reran the corrected integrity-only contract after the
v1 guard diagnosis. It used only the immutable 512-Train/192 historically consumed
Development pack; no sealed Test/Native content was accessed.

- Real run: exit 0, 384.625 seconds, one GPU4 worker.
- 16 optimizer updates, 64 backward calls, 84 generation requests.
- Independent CPU audit: `CPU_AUDIT_PASS`.
- Verified: 64 original answer/EOS target receipts, 64 Train-only semantic receipts,
  and 148 actual visual-collation receipts.
- Control residual L2: 0; candidate residual L2: 2.4285720288094543.
- No performance scorer was run. This is not evidence of a metric improvement, promotion,
  independent confirmation, or SOTA.

The first opportunity remains a charged failure; v2 is a corrected integrity pass, not a
retry of v1. The campaign now has 6 opportunities / 43,200 reserved seconds remaining.
Execution is disabled pending a separately registered local-native baseline stage.
Raw generations, targets, references, tensors and checkpoints remain local ignored output;
only aggregate values and hashes are committed.
