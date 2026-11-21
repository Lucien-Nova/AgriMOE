import copy
import json
from pathlib import Path

import pytest

from scripts import agrimoe_paper_campaign_v3 as recovery


@pytest.fixture
def config():
    return json.loads(
        (Path(recovery.shared.ROOT) / "configs/development/agrimoe_paper_final_20261121_v3.json").read_text()
    )


def test_resume_registration_excludes_failed_job(config):
    assert config["resume_inheritance"]["failed_job"] == "test_24"
    assert "test_24" not in config["resume_inheritance"]["jobs"]
    assert len(config["resume_inheritance"]["jobs"]) == 33
    assert config["budget"]["automatic_retries"] == 0


def test_resume_rejects_failed_job_inheritance(config):
    config = copy.deepcopy(config)
    source = config["resume_inheritance"]["jobs"]["test_23"]
    config["resume_inheritance"]["jobs"]["test_24"] = source
    with pytest.raises(ValueError):
        recovery.validate(config)
