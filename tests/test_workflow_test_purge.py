"""Exact-run workflow test purge and scoped outbox recovery."""

from datetime import timedelta

import pytest

from lumen.schemas import ModelInfo, ReviewStatus
from lumen.storage import repository as storage
from tests.helpers import UTC_START, make_event, make_manifest, write_evidence_files


@pytest.fixture
def workflow_test(repository, tmp_path):
    root = tmp_path / "fake-run"
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    upload = uploads / "camera-test.mp4"
    upload.write_bytes(b"original")
    event = make_event(
        event_id="fake-event", run_id=root.name, clip_path="clips/test.mp4",
        keyframe_paths=("keyframes/test.jpg",),
    )
    write_evidence_files(root, event)
    manifest = make_manifest(run_id=root.name).model_copy(update={
        "models": [ModelInfo(name="fake-detector", backend="fake", device="cpu")],
        "video_path": str(upload),
        "outputs": {"manifest": "manifest.json", "annotated_video": "annotated.mp4"},
    })
    (root / "annotated.mp4").write_bytes(b"annotated")
    (root / "manifest.json").write_text(manifest.model_dump_json())
    repository.save_run(manifest, root, events=[event])
    repository.review_event(event.event_id, ReviewStatus.CONFIRMED, note="test", actor="local")
    return manifest, root, upload, event


@pytest.mark.parametrize("mismatch", ["id", "camera", "time", "disk", "overlap", "real-backend"])
def test_purge_rejects_incorrect_or_ambiguous_identity(repository, workflow_test, tmp_path, mismatch):
    manifest, root, upload, event = workflow_test
    run_id, camera, started = manifest.run_id, manifest.camera_id, UTC_START
    if mismatch == "id":
        run_id = "unknown"
    elif mismatch == "camera":
        camera = "cam02"
    elif mismatch == "time":
        started += timedelta(seconds=1)
    elif mismatch == "disk":
        (root / "manifest.json").write_text(manifest.model_copy(update={"camera_id": "cam02"}).model_dump_json())
    elif mismatch == "overlap":
        repository.save_run(make_manifest(run_id="another", recorded_ml=True), root)
    elif mismatch == "real-backend":
        repository.save_run(make_manifest(run_id=run_id, recorded_ml=True), root, replace=True, events=[event])

    with pytest.raises(ValueError):
        repository.purge_workflow_test(
            run_id, camera_id=camera, started_at=started, output_dir=tmp_path, apply=True,
        )
    assert repository.get_run(manifest.run_id) is not None
    assert repository.get_event(event.event_id) is not None
    assert repository.list_evidence_deletions() == []
    assert upload.is_file()
    assert (root / "annotated.mp4").is_file()


@pytest.mark.parametrize("shared_upload", [False, True])
def test_purge_and_scoped_outbox_recovery(
    repository, workflow_test, tmp_path, monkeypatch, shared_upload,
):
    manifest, root, upload, event = workflow_test
    for number in (1, 2):
        real = make_manifest(run_id=f"real-{number}", recorded_ml=True)
        if number == 1 and shared_upload:
            real = real.model_copy(update={"video_path": str(upload)})
        real_dir = tmp_path / real.run_id
        real_event = make_event(
            event_id=f"real-event-{number}", run_id=real.run_id, clip_path="clips/real.mp4",
        )
        write_evidence_files(real_dir, real_event)
        repository.save_run(real, real_dir, events=[real_event])
        repository.review_event(
            real_event.event_id, ReviewStatus.CONFIRMED, note="real evidence", actor="local",
        )

    options = {"camera_id": "cam01", "started_at": UTC_START, "output_dir": tmp_path}
    preview = repository.purge_workflow_test(manifest.run_id, **options)
    assert preview.reconciliation is None
    assert preview.shared_source is shared_upload
    assert repository.get_run(manifest.run_id) is not None

    unlink = storage._safe_unlink_evidence

    def fail_keyframe(output_dir, relative):
        if relative == "keyframes/test.jpg":
            raise PermissionError("injected failure")
        return unlink(output_dir, relative)

    with monkeypatch.context() as hooks:
        hooks.setattr(storage, "_safe_unlink_evidence", fail_keyframe)
        result = repository.purge_workflow_test(manifest.run_id, apply=True, **options)
    assert result.events == result.clips == 1
    assert result.reconciliation.failed == 1
    assert repository.get_run(manifest.run_id) is None
    assert repository.get_event(event.event_id) is None
    assert repository.get_clip(event.event_id) is None
    assert not (root / "annotated.mp4").exists()
    assert upload.is_file() is shared_upload

    retry = repository.reconcile_evidence_deletions(run_id=manifest.run_id)
    assert retry.processed == retry.deleted == 1
    assert all(entry.status == "completed" for entry in repository.list_evidence_deletions())
    assert not (root / "keyframes/test.jpg").exists()
    assert {run.manifest.run_id for run in repository.list_runs()} == {"real-1", "real-2"}
    for number in (1, 2):
        clip = repository.get_clip(f"real-event-{number}")
        assert repository.resolve_clip_path(clip).is_file()
        assert repository.get_event(clip.event_id).review_status == ReviewStatus.CONFIRMED
    assert [audit.action for audit in repository.list_recent_audit()] == ["purge", "review", "review", "review"]
