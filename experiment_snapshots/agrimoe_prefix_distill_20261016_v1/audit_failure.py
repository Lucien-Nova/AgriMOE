"""CPU-only immutable failure audit. Does not launch or retry any experiment."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(name):
    return json.loads((HERE / name).read_text())


def main():
    products = ('failure_audit.json', 'FAILURE.md', 'failure_evidence_manifest.json')
    assert not any((HERE / n).exists() for n in products)
    prepared, config, failure = read('prepare.json'), read('registration.json'), read('failure.json')
    assert prepared['config'] == config == read('config.json')
    assert (HERE / 'exit_code.txt').read_text().strip() == '1'
    assert failure['error_type'] == 'TypeError'
    assert failure['message'] == "evaluate() missing 2 required positional arguments: 'prefix' and 'mask'"
    assert failure['automatic_retry'] is False
    assert (HERE / 'run_started.lock').exists()
    status = read('status.json')
    assert status == {'phase':'EVALUATE_BEFORE','update':0}
    assert not any((HERE / n).exists() for n in ('history.json','history_partial.json','connector.pt',
        'prefix_measurements.pt','result.json','measurement_seal.json','completion_audit.json','actual_budget.json'))
    for path, expected in prepared['inputs'].items():
        assert sha(path) == expected, path
    for path, expected in prepared['runtime'].items():
        assert sha(ROOT/path) == expected, path
    source = (HERE / 'run_distill.py').read_text()
    tree = ast.parse(source)
    failing = min(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
        and isinstance(n.func,ast.Attribute) and n.func.attr == 'evaluate'
        and isinstance(n.func.value,ast.Name) and n.func.value.id == 'tiny')
    optimizer = min(n.lineno for n in ast.walk(tree) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Attribute) and n.func.attr == 'AdamW')
    assert failing < optimizer
    log = (HERE/'run_attached.log').read_text()
    assert f'line {failing}, in main' in log
    assert '\nRan 3 tests' in (HERE/'signature_regression_fixed.log').read_text()
    assert (HERE/'signature_regression_fixed.log').read_text().rstrip().endswith('OK')
    report = {'status':'FAILURE_AUDIT_PASS','experiment_status':'PRETRAIN_EVALUATION_INTERFACE_FAILURE',
        'training_updates':0,'training_exposures':0,'new_accuracy_metrics_available':False,
        'optimizer_not_constructed':True,'frozen_inputs_and_runtime_unchanged':True,
        'verified_input_count':len(prepared['inputs']), 'automatic_retry':False,'promote':False,
        'failure':failure,'scope':config['scope'],
        'fix':'Pass prefix=None, mask=None explicitly at both tiny.evaluate call sites; patch only, not applied to frozen runtime',
        'regression_tests':3,'next_run_requires_new_registration':True}
    with (HERE/'failure_audit.json').open('x') as f:
        json.dump(report,f,indent=2);f.write('\n')
    text = '''# Prefix distillation: engineering failure, no new accuracy result

- Failure audit: **FAILURE_AUDIT_PASS** (not experimental success).
- Training updates / exposures: **0 / 0**. No optimizer was constructed.
- Model loading and before-prefix assertion were reached before the failure;
  no numeric prefix measurement artifact was saved.
- Cause: both new tiny.evaluate calls omitted required prefix and mask arguments.
- New accuracy, F1, final MSE or checkpoint: **not available**.
- Frozen run code/config preserved. No automatic rerun and no budget increase.
- Minimal correction is sealed in fix_evaluate_signature.patch, not applied to
  the frozen run. Three CPU signature regression tests reproduce the error and
  validate the corrected call against the real helper signature.
- All prepared input and runtime hashes were rechecked, including protected
  formal aggregate and Native400 predictions. No Native references were read.
- Any corrected GPU attempt requires a new independent preregistration and must
  retain this failed attempt in its audit trail.
'''
    with (HERE/'FAILURE.md').open('x') as f:
        f.write(text)
    artifacts = [p for p in sorted(HERE.iterdir()) if p.is_file()]
    manifest = {'status':'SEALED_FAILURE','promote':False,'automatic_retry':False,
        'artifacts':[{'path':str(p.relative_to(ROOT)),'sha256':sha(p),'bytes':p.stat().st_size}
                     for p in artifacts]}
    with (HERE/'failure_evidence_manifest.json').open('x') as f:
        json.dump(manifest,f,indent=2);f.write('\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
