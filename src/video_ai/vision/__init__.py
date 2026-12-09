"""Scene detection, keyframe selection, visual embeddings, and VLM captioning/VQA."""

from video_ai.vision.models import KeyframeRecord, SceneBoundary, VisionArtefact
from video_ai.vision.pipeline import (
    DetectedScene,
    KeyframeExtractorBackend,
    OpenCVKeyframeBackend,
    PySceneDetectBackend,
    SceneDetectorBackend,
    VisionExtractionError,
    VisionPipeline,
    select_keyframe_timestamps,
)
from video_ai.vision.vlm import (
    ExtractiveEvidenceBackend,
    HuggingFaceVLMBackend,
    OpenAICompatibleVLMBackend,
    VLMBackend,
    VLMError,
    build_vlm_backend,
    caption_vision_keyframes,
)

__all__ = [
    "DetectedScene",
    "ExtractiveEvidenceBackend",
    "HuggingFaceVLMBackend",
    "KeyframeExtractorBackend",
    "KeyframeRecord",
    "OpenAICompatibleVLMBackend",
    "OpenCVKeyframeBackend",
    "PySceneDetectBackend",
    "SceneBoundary",
    "SceneDetectorBackend",
    "VLMBackend",
    "VLMError",
    "VisionArtefact",
    "VisionExtractionError",
    "VisionPipeline",
    "build_vlm_backend",
    "caption_vision_keyframes",
    "select_keyframe_timestamps",
]
