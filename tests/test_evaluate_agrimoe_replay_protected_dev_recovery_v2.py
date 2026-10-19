import sys
from types import SimpleNamespace
from scripts import evaluate_agrimoe_replay_protected_dev_recovery_v2 as recovery


def test_recovery_binds_exact_scoring_module_before_cli(monkeypatch):
    calls = []
    scoring = SimpleNamespace(token_summary=object())
    evaluator = SimpleNamespace()
    def main():
        assert evaluator.balanced is scoring
        calls.append('cli')
    evaluator.main = main
    monkeypatch.setitem(sys.modules, 'scripts.evaluate_agrimoe_replay_protected_dev', evaluator)
    monkeypatch.setitem(sys.modules, 'scripts.evaluate_agrimoe_balanced_expansion_dev', scoring)
    recovery.main()
    assert calls == ['cli']
