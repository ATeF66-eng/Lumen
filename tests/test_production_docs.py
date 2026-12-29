"""Keep the pilot documentation linked to the actual profile and owner decisions."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "production"


def test_pilot_decision_references_and_links():
    decisions = (DOCS / "DECISIONS_REQUIRED.md").read_text(encoding="utf-8")
    defined = set(re.findall(r"^\| (D\d+) ", decisions, re.MULTILINE))
    assert defined
    for filename in (
        "PRODUCTION_READINESS_AUDIT.md",
        "TARGET_ARCHITECTURE.md",
        "PRODUCTION_ROADMAP.md",
        "OPERATIONS_AND_DATA_GOVERNANCE.md",
    ):
        text = (DOCS / filename).read_text(encoding="utf-8")
        assert set(re.findall(r"\bD\d+\b", text)) <= defined
        for link in re.findall(r"\]\(([^:/)]+\.md)\)", text):
            assert (DOCS / link).is_file(), link


def test_documented_safety_profile_matches_staged_model_names():
    profile = yaml.safe_load((ROOT / "configs" / "final_config.yaml").read_text(encoding="utf-8"))
    architecture = (DOCS / "TARGET_ARCHITECTURE.md").read_text(encoding="utf-8")
    for stage in ("detector", "person_check", "pose", "phone_detection", "ppe"):
        assert Path(profile["perception"][stage]["model"]).name in architecture
    assert f"{profile['ingestion']['target_fps']:g} FPS" in architecture
