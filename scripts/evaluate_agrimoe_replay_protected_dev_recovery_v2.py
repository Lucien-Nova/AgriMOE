"""Bind the missing scoring-module name without altering the sealed evaluator."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from scripts import evaluate_agrimoe_replay_protected_dev as evaluator
    from scripts import evaluate_agrimoe_balanced_expansion_dev as scoring

    evaluator.balanced = scoring
    evaluator.main()


if __name__ == '__main__':
    main()
