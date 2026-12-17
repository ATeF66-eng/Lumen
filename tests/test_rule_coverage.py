"""Configuration, serialization, and isolated storage checks for rule coverage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from lumen.api import create_app
from lumen.config import AppConfig, ConfigError, PresetConfig, Settings, load_config, with_config
from lumen.eval.annotations import read_manifest
from lumen.pipeline.manifest import write_manifest
from lumen.schemas import EventType, ReviewStatus, RunManifest, RunRuleCoverage
from lumen.storage import Repository
from lumen.storage.models import RunRow
from tests.helpers import make_event, make_manifest


@pytest.fixture
def coverage_payload() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "outcome": "complete_with_skips",
        "config_hash": "a" * 64,
        "profile_id": "pilot",
        "context_hash": "b" * 64,
        "processing_interval": {"start_video_time_s": 0.0, "end_video_time_s": 2.0},
        "termination_reason": "end_of_input",
        "rules": [
            {
                "rule_id": "restricted_zone_entry",
                "rule_version": "1.0",
                "intent": "required",
                "readiness": "ready",
                "evaluation": "evaluated",
                "candidate_count": 0,
                "applicable_opportunities": 3,
                "evaluated_opportunities": 3,
                "targets": [
                    {
                        "scope": "zone",
                        "target_id": "restricted",
                        "readiness": "ready",
                        "evaluation": "evaluated",
                        "candidate_count": 0,
                    },
                    {
                        "scope": "zone",
                        "target_id": "restricted-empty",
                        "readiness": "ready",
                        "evaluation": "not_applicable",
                        "reason_codes": ["no_applicable_opportunities"],
                        "applicable_opportunities": 0,
                    },
                ],
            },
            {
                "rule_id": "possible_phone_use",
                "rule_version": "2.0",
                "intent": "optional",
                "readiness": "skipped",
                "evaluation": "not_started",
                "reason_codes": ["missing_backend"],
            },
            {
                "rule_id": "possible_missing_ppe",
                "rule_version": "1.0",
                "intent": "disabled",
                "readiness": "skipped",
                "evaluation": "not_started",
                "reason_codes": ["disabled_by_config"],
            },
        ],
    }


def test_required_rules_default_preserves_effective_yaml_and_hash(config_path: Path) -> None:
    old_config = load_config(config_path)
    assert old_config.config.events.required_rules == []
    explicit = old_config.config.model_dump(mode="json")
    assert explicit["events"]["required_rules"] == []
    config_path.write_text(yaml.safe_dump(explicit), encoding="utf-8")
    loaded = load_config(config_path)
    assert loaded.config_hash == old_config.config_hash
    effective = with_config(old_config, loaded.config)
    assert effective.config_text is not None
    assert "required_rules" not in yaml.safe_load(effective.config_text)["events"]


def test_required_rules_survive_preset_and_yaml_round_trip(config_path: Path) -> None:
    base = load_config(config_path)
    config = base.config.model_dump(mode="json")
    config["events"]["required_rules"] = ["restricted_zone_entry", "possible_missing_ppe"]
    config["events"]["possible_missing_ppe"]["enabled"] = True
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    loaded = load_config(config_path)
    assert loaded.config_hash != base.config_hash
    preset = PresetConfig.model_validate({"ingestion": {"target_fps": 3}})
    loaded = load_config(config_path, preset=preset)
    assert loaded.config.events.required_rules == [
        EventType.RESTRICTED_ZONE_ENTRY,
        EventType.POSSIBLE_MISSING_PPE,
    ]
    assert loaded.config_text is not None
    reparsed = AppConfig.model_validate(yaml.safe_load(loaded.config_text))
    assert reparsed == loaded.config
    assert with_config(loaded, reparsed).config_hash == loaded.config_hash


@pytest.mark.parametrize(
    ("events", "message"),
    [
        ({"required_rules": ["zone_entry", "zone_entry"]}, "unique rule identifiers"),
        ({"required_rules": ["unknown_rule"]}, "events.required_rules.0"),
        ({"required_rules": ["possible_missing_ppe"]}, "disabled rules: possible_missing_ppe"),
        (
            {"required_rules": ["zone_entry"], "zone_entry": {"enabled": False}},
            "disabled rules: zone_entry",
        ),
    ],
)
def test_invalid_required_rules_in_yaml(
    config_path: Path, events: dict[str, Any], message: str
) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["events"] = events
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(config_path)


def test_effective_config_rejects_disabled_required_rule_override(config_path: Path) -> None:
    loaded = load_config(config_path)
    events = loaded.config.events
    override = events.model_copy(
        update={
            "required_rules": [EventType.ZONE_ENTRY],
            "zone_entry": events.zone_entry.model_copy(update={"enabled": False}),
        }
    )
    with pytest.raises(ConfigError, match="disabled rules: zone_entry"):
        with_config(loaded, loaded.config.model_copy(update={"events": override}))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rule_id": "unknown_rule"}, "rule_id"),
        ({"readiness": "pending"}, "evaluation requires ready"),
        (
            {
                "readiness": "skipped",
                "evaluation": "not_started",
                "reason_codes": ["missing_context"],
                "evaluated_opportunities": None,
            },
            "required rule must be blocked",
        ),
        ({"evaluated_opportunities": 4}, "must not exceed"),
        ({"evaluated_opportunities": 2}, "full coverage"),
        ({"candidate_count": True}, "candidate_count"),
        ({"reason_codes": ["free-text status"]}, "reason_codes"),
    ],
)
def test_invalid_rule_coverage(
    coverage_payload: dict[str, Any], changes: dict[str, Any], message: str
) -> None:
    coverage_payload["rules"][0].update(changes)
    with pytest.raises(ValidationError, match=message):
        RunRuleCoverage.model_validate(coverage_payload)


def test_partial_target_prevents_complete_rule_and_run(coverage_payload: dict[str, Any]) -> None:
    rule = coverage_payload["rules"][0]
    rule["targets"][1].update(
        evaluation="partial", reason_codes=["insufficient_observations"], applicable_opportunities=4
    )
    with pytest.raises(ValidationError, match="targets without complete evaluation"):
        RunRuleCoverage.model_validate(coverage_payload)

    rule.update(evaluation="partial", reason_codes=["insufficient_observations"])
    with pytest.raises(ValidationError, match="outcome must be incomplete"):
        RunRuleCoverage.model_validate(coverage_payload)
    coverage_payload["outcome"] = "incomplete"
    assert RunRuleCoverage.model_validate(coverage_payload).rules[0].evaluation == "partial"


def test_blocked_outcome_requires_blocked_rule(coverage_payload: dict[str, Any]) -> None:
    coverage_payload["outcome"] = "blocked"
    with pytest.raises(ValidationError, match="blocked rule requires a blocked outcome"):
        RunRuleCoverage.model_validate(coverage_payload)

    rule = coverage_payload["rules"][0]
    rule.update(
        readiness="blocked",
        evaluation="not_started",
        reason_codes=["missing_context"],
        candidate_count=None,
        applicable_opportunities=None,
        evaluated_opportunities=None,
        targets=[],
    )
    coverage_payload.update(processing_interval=None, termination_reason="coverage_blocked")
    assert RunRuleCoverage.model_validate(coverage_payload).outcome == "blocked"


def test_rule_and_target_identities_are_unique(coverage_payload: dict[str, Any]) -> None:
    rule = coverage_payload["rules"][0]
    rule["targets"].append(rule["targets"][0])
    with pytest.raises(ValidationError, match="targets must have unique identities"):
        RunRuleCoverage.model_validate(coverage_payload)
    rule["targets"].pop()
    coverage_payload["rules"].append(rule)
    with pytest.raises(ValidationError, match="rules must have unique rule IDs"):
        RunRuleCoverage.model_validate(coverage_payload)


def test_coverage_interval_must_be_ordered(coverage_payload: dict[str, Any]) -> None:
    coverage_payload["processing_interval"]["start_video_time_s"] = 4.0
    with pytest.raises(ValidationError, match="must not precede start_video_time_s"):
        RunRuleCoverage.model_validate(coverage_payload)


def test_historical_manifest_does_not_gain_coverage(tmp_path: Path) -> None:
    historical = make_manifest().model_dump(mode="json")
    historical.update(schema_version="1.0", counts={"events": 7})
    assert "rule_coverage" not in historical
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(historical), encoding="utf-8")
    manifest = read_manifest(tmp_path)
    assert manifest.rule_coverage is None
    assert write_and_read_json(manifest_path, manifest) == historical
    with_null = RunManifest.model_validate({**historical, "rule_coverage": None})
    assert json.loads(with_null.model_dump_json()) == historical
    with pytest.raises(ValidationError, match="unexpected_field"):
        RunManifest.model_validate({**historical, "unexpected_field": True})


def write_and_read_json(path: Path, manifest: RunManifest) -> dict[str, Any]:
    write_manifest(path, manifest)
    return json.loads(path.read_text(encoding="utf-8"))


def test_versioned_manifest_coverage_round_trip(
    tmp_path: Path, coverage_payload: dict[str, Any]
) -> None:
    manifest_payload = {**make_manifest().model_dump(), "rule_coverage": coverage_payload}
    manifest = RunManifest.model_validate(manifest_payload)
    serialized = write_and_read_json(tmp_path / "manifest.json", manifest)
    assert read_manifest(tmp_path) == manifest
    assert RunManifest.model_validate_json(manifest.model_dump_json()) == manifest
    rules = serialized["rule_coverage"]["rules"]
    assert rules[0]["candidate_count"] == 0
    assert rules[0]["targets"][0]["evaluated_opportunities"] is None
    assert rules[0]["targets"][1]["applicable_opportunities"] == 0
    assert rules[1]["candidate_count"] is None
    with pytest.raises(ValidationError, match="config_hash must match"):
        RunManifest.model_validate({**manifest_payload, "config_hash": "c" * 64})
    coverage_payload["schema_version"] = "2.0"
    with pytest.raises(ValidationError, match=r"rule_coverage.schema_version"):
        RunManifest.model_validate(manifest_payload)


def test_repository_manifest_json_preserves_coverage_and_historical_review(
    repository: Repository, tmp_path: Path, coverage_payload: dict[str, Any]
) -> None:
    historical = make_manifest()
    repository.save_run(historical, tmp_path / "historical", events=[make_event()])
    repository.review_event("event-1", ReviewStatus.CONFIRMED, note="Reviewed.", actor="reviewer")
    new = RunManifest.model_validate(
        {**historical.model_dump(), "run_id": "new", "rule_coverage": coverage_payload}
    )
    repository.save_run(new, tmp_path / "new")

    with repository.database.session() as session:
        historical_row = session.get(RunRow, historical.run_id)
        new_row = session.get(RunRow, new.run_id)
        assert historical_row is not None and new_row is not None
        assert "rule_coverage" not in json.loads(historical_row.manifest_json)
        assert RunManifest.model_validate_json(new_row.manifest_json) == new
    assert {run.manifest.run_id: run.manifest for run in repository.list_runs()} == {
        historical.run_id: historical,
        new.run_id: new,
    }
    stored = repository.get_run(new.run_id)
    assert stored is not None and stored.manifest == new
    assert repository.list_audit("event-1")[0].note == "Reviewed."


def test_external_manifest_registration_only_validates_and_stores_coverage(
    repository: Repository, tmp_path: Path, coverage_payload: dict[str, Any]
) -> None:
    settings = Settings(
        _env_file=None,
        demo_mode="normal",
        database_url=repository.database_url,
        output_dir=tmp_path / "outputs",
        allow_insecure_local_api=True,
    )
    client = TestClient(
        create_app(settings=settings, repository=repository), client=("127.0.0.1", 50000)
    )
    historical = make_manifest().model_dump(mode="json")
    response = client.post("/runs", json=historical)
    assert response.status_code == 201
    assert "rule_coverage" not in response.json()
    payload = {**historical, "run_id": "external", "rule_coverage": coverage_payload}
    response = client.post("/runs", json=payload)
    assert response.status_code == 201
    returned_coverage = response.json()["rule_coverage"]
    assert returned_coverage == RunRuleCoverage.model_validate(coverage_payload).model_dump(
        mode="json"
    )
    runs = {run["run_id"]: run for run in client.get("/runs").json()}
    assert "rule_coverage" not in runs[historical["run_id"]]
    assert runs["external"]["rule_coverage"] == returned_coverage
    coverage_payload["schema_version"] = "2.0"
    assert client.post("/runs", json={**payload, "run_id": "invalid"}).status_code == 422
