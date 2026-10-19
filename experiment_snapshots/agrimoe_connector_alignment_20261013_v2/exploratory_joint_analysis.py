"""Post-seal exploratory joint-vs-parent comparison; does not amend the gate."""
import json
from pathlib import Path
from scripts.audit_agrimoe_connector_alignment_v1 import checked, read_json, compare, gate

out = Path(__file__).resolve().parent
assert read_json(out/'pipeline_status.json')['phase'] == 'COMPLETE'
assert read_json(out/'completion_audit.json')['status'] == 'AUDIT_PASS'
config = read_json(out/'registration.json')
phase1 = read_json(checked(config['visual_path_registration']))
prior = read_json(checked(phase1['contract_registration']))
evidence = read_json(checked(prior['artifacts']['prior_evidence_manifest']))['artifacts']
parent_raw = checked(prior['artifacts']['baseline_predictions'])
parent_scores = parent_raw.with_name('predictions_scored.json')
assert any(Path(spec['path']).resolve() == parent_scores.resolve() for spec in evidence)
parent = read_json(parent_scores)
joint = read_json(out/'joint/scored.json')
result = {'scope':'Post-hoc descriptive Development comparison; not preregistered control promotion or independent confirmation',
          'additional_model_forwards':0,'additional_optimizer_updates':0,'registered_gate_unchanged':True,
          'joint_vs_parent':compare(parent,joint)}
result['passes_same_numerical_safety_gate_vs_parent'] = gate(result['joint_vs_parent'])
with (out/'exploratory_joint_vs_parent.json').open('x') as f:
    json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result,indent=2))
