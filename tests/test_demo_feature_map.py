"""Tests for D4 Feature Map catalog (docs/features.yaml) and dashboard page."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lumen.config import get_settings
from lumen.dashboard.registry import DEMO_PAGES, validate_demo_pages
from lumen.demo import (
    DEFAULT_FEATURES_PATH,
    FeatureStatus,
    feature_status_counts,
    load_feature_catalog,
)
from lumen.storage import Repository

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "src" / "lumen" / "dashboard" / "app.py"


def test_docs_features_yaml_is_valid_and_all_evidence_paths_exist() -> None:
    catalog = load_feature_catalog(ROOT / DEFAULT_FEATURES_PATH)
    counts = feature_status_counts(catalog)
    for status in FeatureStatus:
        assert counts[status] >= 1, f"Missing capability examples for status {status.value}"

    for entry in catalog.features:
        assert entry.evidence_paths, f"Feature {entry.id} has no evidence_paths"
        for rel in entry.evidence_paths:
            assert (ROOT / rel).exists(), f"Missing evidence path {rel!r} in feature {entry.id}"


def test_validate_demo_pages_includes_feature_map() -> None:
    assert validate_demo_pages(DEMO_PAGES) == ()
    assert any(page.slug == "demo-feature-map" for page in DEMO_PAGES)


def test_feature_map_apptest_renders_and_filters(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LUMEN_DEMO_MODE", "normal")
    monkeypatch.setenv("LUMEN_DATABASE_URL", repository.database_url)
    get_settings.cache_clear()
    try:
        at = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        at = at.switch_page("app_pages/demo_feature_map.py").run(timeout=60)
        assert not at.exception
        html_text = " ".join(el.value for el in at.html)
        markdown_text = " ".join(el.value for el in at.markdown)
        metric_labels = {m.label for m in at.metric}
        assert "Feature Map" in html_text
        assert {"Implemented", "Prototype", "Simulated (Demo)", "Planned"} <= metric_labels
        assert "Simulated (Demo)" in markdown_text
        assert len(at.table) >= 1

        status_sel = next(s for s in at.selectbox if s.key == "demo_feature_status_filter")
        at = status_sel.select("planned").run(timeout=60)
        assert not at.exception
        assert len(at.table) >= 1
    finally:
        get_settings.cache_clear()
