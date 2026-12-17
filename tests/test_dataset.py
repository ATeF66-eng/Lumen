"""Dataset inventory validation and CLI behavior."""

import json
from hashlib import sha256
from pathlib import Path

import pytest
from typer.testing import CliRunner

from lumen.cli import app
from lumen.config import get_settings
from lumen.dataset import DatasetError, check_dataset


def test_data_check_uses_canonical_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "video.mp4"
    source.touch()
    (tmp_path / "manifest.yaml").write_text(
        "recordings:\n  assembly:\n    video: video.mp4\n", encoding="utf-8"
    )
    monkeypatch.setenv("LUMEN_DATA_ROOT", str(tmp_path))
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(app, ["data", "check"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert "Validated 1 file(s) across 1 recording(s)" in result.stdout
    assert check_dataset(tmp_path) == {"assembly": {"video": source}}


@pytest.mark.parametrize("relative", ["../label.json", "a/../label.json", "C:/label.json", "/etc/file"])
def test_data_check_rejects_nonrelative_assets(tmp_path: Path, relative: str) -> None:
    (tmp_path / "manifest.yaml").write_text(
        f"recordings:\n  assembly:\n    events: '{relative}'\n", encoding="utf-8"
    )
    with pytest.raises(DatasetError, match="root-relative"):
        check_dataset(tmp_path)


def test_data_check_reports_all_missing_assets(tmp_path: Path) -> None:
    (tmp_path / "manifest.yaml").write_text(
        "recordings:\n  assembly:\n    coco: missing.json\n    mot: missing.txt\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=r"(?s)assembly.coco.*assembly.mot"):
        check_dataset(tmp_path)


def test_data_check_rejects_external_symlink(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.touch()
    try:
        (root / "alias.json").symlink_to(outside)
    except OSError:
        pytest.skip("symlink support is unavailable")
    (root / "manifest.yaml").write_text(
        "recordings:\n  assembly:\n    ppe: alias.json\n", encoding="utf-8"
    )
    with pytest.raises(DatasetError, match="escapes the data root"):
        check_dataset(root)


def test_data_check_rejects_unrecognized_label_kind(tmp_path: Path) -> None:
    (tmp_path / "manifest.yaml").write_text(
        "recordings:\n  assembly:\n    unsupported: file.json\n", encoding="utf-8"
    )
    with pytest.raises(DatasetError, match="unsupported"):
        check_dataset(tmp_path)

@pytest.mark.parametrize("group", ["asset_sha256", "source", "factory", "camera", "session", "near_duplicate"])
def test_locked_manifest_rejects_groups_crossing_splits(tmp_path: Path, group: str) -> None:
    first = {"split": "train", "source": "source-a", "asset_sha256": "a" * 64}
    second = {"split": "test", "source": "source-b", "asset_sha256": "b" * 64}
    second[group] = first.setdefault(group, "group-a")
    (tmp_path / "manifest.yaml").write_text(
        json.dumps({
            "version": "v1",
            "recordings": {
                "first": {"image": "one.jpg", "split_lock": first},
                "second": {"image": "two.jpg", "split_lock": second},
            },
        }),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match=f"{group} group .* spans splits"):
        check_dataset(tmp_path)


def test_locked_manifest_checks_hash_and_freshness(tmp_path: Path) -> None:
    image = tmp_path / "one.jpg"
    image.write_bytes(b"original")
    manifest = tmp_path / "manifest.yaml"
    lock = {"split": "test", "source": "source-a", "asset_sha256": sha256(b"original").hexdigest()}
    payload = {"version": "v1", "recordings": {"one": {"image": "one.jpg", "split_lock": lock}}}
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert check_dataset(tmp_path) == {"one": {"image": image}}
    image.write_bytes(b"changed")
    with pytest.raises(DatasetError, match="SHA-256 mismatch"):
        check_dataset(tmp_path)
    lock["prior_development_use"] = True
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DatasetError, match="previously used for development"):
        check_dataset(tmp_path)
