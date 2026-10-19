"""CPU synthetic fault reproduction metrics; not real-data model accuracy."""
import importlib.util
import json
from pathlib import Path

import torch
from agrimoe.models.fusion.projector import MultimodalProjector
from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector
from agrimoe.models.language.qwen_candidate_padding_v1 import install_candidate_padding_fix
from scripts.agrimoe_development_repair import install_generation_repair

spec = importlib.util.spec_from_file_location('candidate_fixture', 'tests/test_qwen_candidate_padding_v1.py')
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
torch.manual_seed(31)
bridge = fixture.model().eval()
install_generation_repair(bridge)
questions = ('short', 'long')
candidates = (('A', 'B'), ('A', 'B'))
def probe():
    with torch.no_grad():
        batched = bridge.score_candidate_first_tokens(fixture.batch(questions), candidates)
        singles = [bridge.score_candidate_first_tokens(fixture.batch((q,)), (c,))[0]
                   for q, c in zip(questions, candidates)]
    disagreements = sum(max(range(2), key=lambda j: a[j]) != max(range(2), key=lambda j: b[j])
                        for a, b in zip(batched, singles))
    return {'batch_single_ranking_disagreements': disagreements, 'count': 2,
            'max_abs_logprob_error': (torch.tensor(batched) - torch.tensor(singles)).abs().max().item()}
candidate_before = probe()
install_candidate_padding_fix(bridge)
candidate_after = probe()
tokens = torch.randn(1, 2, 4)
tokens[:, 1] = float('nan')
mask = torch.tensor([[True, False]])
ids = torch.tensor([[1, -1]])
old = MultimodalProjector(4, 6)
fixed = MultimodalProjector(4, 6)
fixed.load_state_dict(old.state_dict())
install_mask_safe_projector(fixed)
def backward_probe(projector):
    output = projector(tokens, mask, ids)
    output[:, 0].square().sum().backward()
    grads = [p.grad for p in projector.parameters() if p.grad is not None]
    return {'forward_finite': bool(torch.isfinite(output).all()),
            'parameters_with_nonfinite_gradients': sum(not bool(torch.isfinite(g).all()) for g in grads),
            'parameters_with_gradients': len(grads)}
result = {'scope': 'CPU synthetic fault-injection fixtures only; not frozen 3B accuracy or data quality evidence',
          'optimizer_updates': 0, 'candidate_padding': {'before': candidate_before, 'after': candidate_after},
          'masked_nan_projector': {'before': backward_probe(old), 'after': backward_probe(fixed)}}
path = Path(__file__).with_name('robustness_metrics.json')
with path.open('x') as f:
    json.dump(result, f, indent=2); f.write('\n')
print(json.dumps(result, indent=2))
