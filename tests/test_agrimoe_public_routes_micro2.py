from scripts import tune_agrimoe_public_routes_micro2 as profile


def test_micro2_preserves_full_experiment_scope_and_restores_default():
    original = profile.pilot.BUDGET
    with profile.micro2_profile() as runner:
        assert runner.BUDGET["micro_batch"] == 2 and runner.BUDGET["accumulation"] == 64
        assert runner.BUDGET["micro_batch"] * runner.BUDGET["accumulation"] == 128
        assert runner.BUDGET["updates_per_arm"] == 32
        assert runner.BUDGET["train_exposures_per_arm"] == 4096
        assert runner.BUDGET["calibration_per_arm"] == 256
        assert runner.ARMS == ("dense", "token_moe", "public_semantic_moe")
        assert "microbatch_resource_api" in runner.FILES
    assert profile.pilot.BUDGET is original
    assert profile.pilot.BUDGET["micro_batch"] == 4
