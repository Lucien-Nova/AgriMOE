"""CPU-only probe of regularizer timing; never patch the sealed model code."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]


def probe() -> dict:
    from agrimoe.models.moe.semantic_revision2 import Revision2SemanticMoEConfig, Revision2SemanticSparseMoE
    from agrimoe.models.moe.qwen_revision2 import QwenRevision2MoEController
    config = Revision2SemanticMoEConfig(hidden_size=4, condition_dim=4,
        num_tasks=2, num_concepts=2, num_modalities=3, visual_feature_dim=4,
        task_mi_weight=0., balance_weight=.01, z_loss_weight=.001)
    layer = Revision2SemanticSparseMoE(torch.nn.Linear(4, 4), config)
    layer.last_diagnostics = SimpleNamespace(balance_loss=torch.tensor(2., requires_grad=True),
        z_loss=torch.tensor(3., requires_grad=True), modality_mi_loss=torch.tensor(0.))
    controller = QwenRevision2MoEController([layer], (0,))
    controller._context_from_batch = lambda *args: SimpleNamespace()
    with controller.route(None):
        inside = float(controller.auxiliary_loss().detach())
    outside = float(controller.auxiliary_loss().detach())
    bridge_path = ROOT / 'agrimoe/models/language/qwen_bridge.py'
    tree = ast.parse(bridge_path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'QwenVisionLanguageBridge')
    forward = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')
    route = next(node for node in ast.walk(forward) if isinstance(node, ast.With)
                 and any('self.moe_controller.route' in ast.unparse(item.context_expr) for item in node.items))
    loss = next(node for node in ast.walk(forward) if isinstance(node, ast.Assign)
                and 'self.moe_controller.auxiliary_loss()' in ast.unparse(node.value))
    reads_after_context = loss.lineno > route.end_lineno
    assert inside > 0 and outside == 0 and reads_after_context
    return {'status': 'REGULARIZER_LIFECYCLE_DEFECT_REPRODUCED',
        'inside_context_regularizer': inside, 'after_context_regularizer': outside,
        'context_cleared_on_exit': layer.context is None,
        'bridge_reads_regularizer_after_route_exit': reads_after_context,
        'bridge_route_line': route.lineno, 'bridge_route_end_line': route.end_lineno,
        'bridge_regularizer_read_line': loss.lineno,
        'bridge_sha256': hashlib.sha256(bridge_path.read_bytes()).hexdigest(),
        'optimizer_updates': 0, 'data_records_read': 0, 'gpu_forwards': 0,
        'model_code_modified': False,
        'caveat': 'Proves this lifecycle loses regularization; does not prove fixing it improves generalization.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = probe()
    if args.output.exists():
        raise ValueError('refusing to overwrite lifecycle probe')
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
