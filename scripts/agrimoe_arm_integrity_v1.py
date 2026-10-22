"""Capture integrity AFTER selecting an arm's trainable parameters, before updates."""
from scripts.agrimoe_prefix_probe_protocol_v1 import require
from scripts.diagnose_agrimoe_prefix_ablation_v1 import runtime_contract
from scripts import agrimoe_expanded_contract_v1 as protocol


def capture_arm_integrity(model, active_names):
    parameters = dict(model.named_parameters())
    names = tuple(sorted(active_names))
    require(names and len(names) == len(set(names)), 'Active names must be nonempty and unique')
    require(set(names) <= set(parameters), 'Active parameters absent')
    actual = tuple(sorted(n for n, value in parameters.items() if value.requires_grad))
    require(actual == names, 'Trainable parameter whitelist differs')
    controls = runtime_contract(model)
    require(not controls['any_training'], 'Model must remain in eval mode')
    frozen = {n: value for n, value in model.state_dict().items() if n not in names}
    return {'active_names': list(names), 'controls': controls,
            'frozen_sha256': protocol.shared.legacy.fingerprint(frozen)}


def assert_arm_integrity(model, before):
    after = capture_arm_integrity(model, before['active_names'])
    require(after['controls'] == before['controls'], 'Arm runtime controls changed')
    require(after['frozen_sha256'] == before['frozen_sha256'], 'Frozen model tensors changed')
    return after
