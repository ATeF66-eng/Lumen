"""Pipeline contracts."""

from lumen.pipeline.annotate import AnnotationWriter, annotate_frame, blur_heads
from lumen.pipeline.manifest import build_manifest, get_git_state, write_manifest
from lumen.pipeline.run import RunResult, make_run_id, run_ingestion
from lumen.pipeline.writers import JsonlWriter, write_json

__all__ = [
    "AnnotationWriter",
    "JsonlWriter",
    "RunResult",
    "annotate_frame",
    "blur_heads",
    "build_manifest",
    "get_git_state",
    "make_run_id",
    "run_ingestion",
    "write_json",
    "write_manifest",
]
