"""Evidence capture: head blur, keyframes, clips, and H.264 writing."""

from lumen.evidence.blur import blur_heads, clip_bbox
from lumen.evidence.clips import EvidenceError, EvidenceManager
from lumen.evidence.keyframes import write_keyframe
from lumen.evidence.writer import AnnotationWriter

__all__ = [
    "AnnotationWriter",
    "EvidenceError",
    "EvidenceManager",
    "blur_heads",
    "clip_bbox",
    "write_keyframe",
]
