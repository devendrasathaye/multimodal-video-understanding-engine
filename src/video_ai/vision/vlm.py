"""Vision-Language Model (VLM) backends for keyframe captioning and grounded VQA."""

import base64
import re
from pathlib import Path
from typing import Protocol

import httpx

from video_ai.config import Settings
from video_ai.vision.models import VisionArtefact

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HEADER_TS_RE = re.compile(r"\[[^\]]*\|\s*([0-9.]+s-[0-9.]+s)")
_QA_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


class VLMError(RuntimeError):
    """Raised when a VLM backend fails to caption frames or answer a question."""


class VLMBackend(Protocol):
    """Pluggable VLM interface for frame captioning and evidence-grounded VQA."""

    model_name: str

    def caption_frame(
        self,
        image_path: Path,
        *,
        prompt: str = "Describe what is visually shown in this video frame concisely.",
    ) -> str: ...

    def answer_with_evidence(
        self,
        question: str,
        context_text: str,
        frame_paths: list[Path],
    ) -> str: ...


class ExtractiveEvidenceBackend:
    """Deterministic zero-dependency fallback synthesizing answers strictly from evidence."""

    model_name = "extractive:grounded"

    def caption_frame(
        self,
        image_path: Path,
        *,
        prompt: str = "Describe what is visually shown in this video frame concisely.",
    ) -> str:
        return f"Keyframe extracted at {image_path.name}."

    def answer_with_evidence(
        self,
        question: str,
        context_text: str,
        frame_paths: list[Path],
    ) -> str:
        blocks = [b.strip() for b in context_text.split("\n\n") if b.strip()]
        if not blocks:
            return "Insufficient evidence in the retrieved video segments."

        q_tokens = {t for t in _TOKEN_RE.findall(question.lower()) if t not in _QA_STOPWORDS}
        scored_items: list[tuple[int, int, str]] = []
        for idx, block in enumerate(blocks):
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            ts_match = _HEADER_TS_RE.search(lines[0]) if lines else None
            ts_label = f"[{ts_match.group(1)}]" if ts_match else ""

            content_parts: list[str] = []
            for ln in lines[1:]:
                if ln.startswith("Transcript:"):
                    content_parts.append(ln.removeprefix("Transcript:").strip())
                elif ln.startswith("Visual:"):
                    content_parts.append(ln.removeprefix("Visual:").strip())
                else:
                    content_parts.append(ln)
            content = " ".join(p for p in content_parts if p).strip()
            if not content:
                continue

            c_tokens = set(_TOKEN_RE.findall(content.lower()))
            overlap = len(q_tokens & c_tokens)
            formatted = f"{ts_label} {content}".strip()
            scored_items.append((overlap, -idx, formatted))

        if not scored_items:
            return "Insufficient evidence in the retrieved video segments."

        scored_items.sort(reverse=True)
        top_snippets = [item[2] for item in scored_items[:3]]
        return " ".join(top_snippets)


class BLIPCaptionerBackend:
    """Lightweight open-weights BLIP image captioning backend (BSD-3)."""

    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base") -> None:
        self.model_name = model_name
        self._processor = None
        self._model = None
        self._extractive = ExtractiveEvidenceBackend()

    def _load(self):
        if self._model is None or self._processor is None:
            try:
                import torch
                from PIL import Image
                from transformers import BlipForConditionalGeneration, BlipProcessor
            except ImportError as exc:
                raise VLMError(
                    "transformers, torch, and pillow are required for BLIP captioning."
                ) from exc
            self._torch = torch
            self._image_cls = Image
            self._processor = BlipProcessor.from_pretrained(self.model_name)
            self._model = BlipForConditionalGeneration.from_pretrained(self.model_name)
            self._model.eval()
        return self._processor, self._model

    def caption_frame(
        self,
        image_path: Path,
        *,
        prompt: str = "Describe what is visually shown in this video frame concisely.",
    ) -> str:
        if not image_path.is_file():
            raise VLMError(f"Keyframe image not found: {image_path}")
        processor, model = self._load()
        with self._image_cls.open(image_path) as img:
            rgb = img.convert("RGB")
            inputs = processor(images=rgb, return_tensors="pt")
        with self._torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=40)
        return str(processor.decode(output_ids[0], skip_special_tokens=True)).strip()

    def answer_with_evidence(
        self,
        question: str,
        context_text: str,
        frame_paths: list[Path],
    ) -> str:
        return self._extractive.answer_with_evidence(question, context_text, frame_paths)


class OpenAICompatibleVLMBackend:
    """Remote or local (e.g. Ollama) OpenAI-compatible multimodal chat completions client."""

    def __init__(
        self,
        *,
        api_base: str,
        model_name: str,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def _encode_image_data_url(path: Path) -> str:
        raw = path.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        suffix = path.suffix.lower().lstrip(".") or "jpeg"
        mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
        return f"data:{mime};base64,{b64}"

    def _chat(self, messages: list[dict]) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.0,
        }
        url = f"{self.api_base}/chat/completions"
        try:
            response = httpx.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            return str(data["choices"][0]["message"]["content"]).strip()
        except Exception as exc:
            raise VLMError(f"VLM request failed ({url}): {exc}") from exc

    def caption_frame(
        self,
        image_path: Path,
        *,
        prompt: str = "Describe what is visually shown in this video frame concisely.",
    ) -> str:
        if not image_path.is_file():
            raise VLMError(f"Keyframe image not found: {image_path}")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": self._encode_image_data_url(image_path)},
                    },
                ],
            }
        ]
        return self._chat(messages)

    def answer_with_evidence(
        self,
        question: str,
        context_text: str,
        frame_paths: list[Path],
    ) -> str:
        content: list[dict] = [
            {
                "type": "text",
                "text": (
                    "Answer the user's question strictly from the provided video evidence "
                    "(timestamps, transcripts, and keyframes). Cite timestamps in [start-end] "
                    "seconds. If the evidence does not support an answer, respond with "
                    "'Insufficient evidence'.\n\n"
                    f"Evidence:\n{context_text}\n\nQuestion: {question}"
                ),
            }
        ]
        for path in frame_paths:
            if path.is_file():
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": self._encode_image_data_url(path)},
                    }
                )
        return self._chat(
            [
                {
                    "role": "system",
                    "content": "You are a precise, evidence-grounded video QA assistant.",
                },
                {"role": "user", "content": content},
            ]
        )


class HuggingFaceVLMBackend:
    """Lazy-loaded local Hugging Face image-text-to-text VLM backend."""

    def __init__(self, model_name: str = "Qwen/Qwen2-VL-2B-Instruct") -> None:
        self.model_name = model_name
        self._pipeline = None

    def _get_pipeline(self):
        if self._pipeline is None:
            try:
                from PIL import Image
                from transformers import pipeline
            except ImportError as exc:
                raise VLMError(
                    "transformers and pillow are required for local Hugging Face VLM inference."
                ) from exc
            self._image_cls = Image
            self._pipeline = pipeline("image-text-to-text", model=self.model_name)
        return self._pipeline

    def caption_frame(
        self,
        image_path: Path,
        *,
        prompt: str = "Describe what is visually shown in this video frame concisely.",
    ) -> str:
        if not image_path.is_file():
            raise VLMError(f"Keyframe image not found: {image_path}")
        pipe = self._get_pipeline()
        with self._image_cls.open(image_path) as img:
            rgb = img.convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rgb},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            out = pipe(text=messages, max_new_tokens=128)
        return str(out[0]["generated_text"][-1]["content"]).strip()

    def answer_with_evidence(
        self,
        question: str,
        context_text: str,
        frame_paths: list[Path],
    ) -> str:
        pipe = self._get_pipeline()
        content: list[dict] = []
        opened = []
        try:
            for path in frame_paths:
                if path.is_file():
                    img = self._image_cls.open(path).convert("RGB")
                    opened.append(img)
                    content.append({"type": "image", "image": img})
            content.append(
                {
                    "type": "text",
                    "text": (
                        "Answer strictly from the provided video evidence and cite timestamps. "
                        "Say 'Insufficient evidence' if unsupported.\n\n"
                        f"Evidence:\n{context_text}\n\nQuestion: {question}"
                    ),
                }
            )
            out = pipe(text=[{"role": "user", "content": content}], max_new_tokens=256)
            return str(out[0]["generated_text"][-1]["content"]).strip()
        finally:
            for img in opened:
                img.close()


def build_vlm_backend(settings: Settings) -> VLMBackend:
    """Instantiate the configured VLM backend for grounded QA."""
    if settings.vlm_backend == "ollama":
        return OpenAICompatibleVLMBackend(
            api_base=settings.vlm_api_base or settings.ollama_base_url,
            model_name=settings.vlm_model_name,
            api_key=settings.vlm_api_key or "ollama",
            timeout_seconds=settings.vlm_timeout_seconds,
        )
    if settings.vlm_backend == "openai_compatible":
        if not settings.vlm_api_base:
            raise VLMError("VIDEO_AI_VLM_API_BASE must be set for openai_compatible backend.")
        return OpenAICompatibleVLMBackend(
            api_base=settings.vlm_api_base,
            model_name=settings.vlm_model_name,
            api_key=settings.vlm_api_key,
            timeout_seconds=settings.vlm_timeout_seconds,
        )
    if settings.vlm_backend == "hf":
        return HuggingFaceVLMBackend(model_name=settings.vlm_model_name)
    return ExtractiveEvidenceBackend()


def build_caption_backend(settings: Settings) -> VLMBackend | None:
    """Instantiate the configured keyframe captioning backend, if enabled."""
    if not settings.enable_keyframe_captioning or settings.caption_backend == "none":
        return None
    if settings.caption_backend == "blip":
        return BLIPCaptionerBackend(model_name=settings.caption_model_name)
    if settings.caption_backend == "hf":
        return HuggingFaceVLMBackend(model_name=settings.caption_model_name)
    if settings.caption_backend == "ollama":
        return OpenAICompatibleVLMBackend(
            api_base=settings.vlm_api_base or settings.ollama_base_url,
            model_name=settings.caption_model_name,
            api_key=settings.vlm_api_key or "ollama",
            timeout_seconds=settings.vlm_timeout_seconds,
        )
    if settings.caption_backend == "openai_compatible":
        if not settings.vlm_api_base:
            raise VLMError("VIDEO_AI_VLM_API_BASE must be set for openai_compatible captioning.")
        return OpenAICompatibleVLMBackend(
            api_base=settings.vlm_api_base,
            model_name=settings.caption_model_name,
            api_key=settings.vlm_api_key,
            timeout_seconds=settings.vlm_timeout_seconds,
        )
    return None


def caption_vision_keyframes(
    vision: VisionArtefact,
    vlm: VLMBackend,
) -> dict[str, str]:
    """Generate captions for extracted keyframes keyed by frame_id."""
    captions: dict[str, str] = {}
    for kf in vision.keyframes:
        path = Path(kf.image_path)
        if path.is_file():
            captions[kf.frame_id] = vlm.caption_frame(path)
    return captions
