import torch

from scripts.run_w35_candidate_head_pilot_gpu5 import head_batch, target_indices


def test_heads_receive_only_public_embeddings_and_wrong_donor_is_different():
    inventory = {"cat": ["a", "b"]}
    records = [{"sample_id": str(i), "source_category": "cat"} for i in range(3)]
    pack = {
        "records": records,
        "visual": [torch.full((2, 256), float(i)) for i in range(3)],
        "question": torch.zeros(3, 2048),
        "candidate_embeddings": {"cat": torch.zeros(2, 2048)},
    }
    matched = head_batch(pack, [0, 1, 2], inventory, "cpu")
    wrong = head_batch(pack, [0, 1, 2], inventory, "cpu", wrong=True)
    assert matched[0][:, 0, 0].tolist() == [0, 1, 2]
    assert wrong[0][:, 0, 0].tolist() == [1, 2, 0]
    assert len(matched) == 5
    assert target_indices(records, {"0": "a", "1": "b", "2": "a"}, inventory) == [0, 1, 0]
