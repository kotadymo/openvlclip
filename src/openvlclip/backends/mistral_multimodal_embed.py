"""Pinned official Mistral Multimodal Embed inference."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from os import PathLike
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from openvlclip._dimensions import validate_positive_embedding_dimension
from openvlclip.backends.base import MultimodalInput, ProcessedImageBatch, VideoInput
from openvlclip.capabilities import capabilities_for_modalities, freeze_capabilities
from openvlclip.embedding_space import EmbeddingSpaceMetadata

MODEL_NAME = "mistral-multimodal-embed-1b"
MODEL_ID = "mistralai/Mistral-Multimodal-Embed-1B"
REVISION = "4d0e936674cff0439f1727058fcf98fc15066090"
BACKEND_ID = "mistral-clipstral-hf"
DIMENSION = 1024
MAX_VIDEO_FRAMES = 64


def _check_features(features: object, count: int) -> torch.Tensor:
    if (
        not isinstance(features, torch.Tensor)
        or count <= 0
        or features.shape != (count, DIMENSION)
        or not features.is_floating_point()
    ):
        raise RuntimeError(
            f"Clipstral must return embeddings of shape ({count}, {DIMENSION})."
        )
    if not torch.isfinite(features).all().item():
        raise RuntimeError("Clipstral returned non-finite embeddings.")
    return features


def _device_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    try:
        parameter = next(model.parameters())
    except StopIteration as error:
        raise RuntimeError("Clipstral model has no parameters.") from error
    return parameter.device, parameter.dtype


def _pixels(processor: Any, images: list[Image.Image]) -> list[torch.Tensor]:
    result = processor(images)
    if not isinstance(result, Mapping):
        raise TypeError("Clipstral image processor must return a mapping.")
    pixels = result.get("pixel_values")
    if not isinstance(pixels, (list, tuple)) or len(pixels) != len(images):
        raise RuntimeError(
            "Clipstral keep_ratio processor must return one tensor per image."
        )
    result_tensors = list(pixels)
    for pixel in result_tensors:
        _validate_pixel(pixel)
    return result_tensors


def _validate_pixel(pixel: object) -> None:
    if (
        not isinstance(pixel, torch.Tensor)
        or pixel.ndim != 3
        or pixel.shape[0] != 3
        or pixel.shape[1] == 0
        or pixel.shape[2] == 0
        or pixel.shape[1] % 28
        or pixel.shape[2] % 28
        or not pixel.is_floating_point()
    ):
        raise ValueError(
            "Clipstral images must be floating [3,H,W] tensors on a 28-pixel grid."
        )
    if not torch.isfinite(pixel).all().item():
        raise ValueError("Clipstral image tensors must contain finite values.")


class ClipstralPreprocess:
    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if not isinstance(image, Image.Image):
            raise TypeError("preprocess expects a PIL image.")
        return _pixels(self.processor, [image.convert("RGB")])[0]


class ClipstralModel(nn.Module):
    def __init__(
        self,
        backend: nn.Module,
        tokenizer: Any,
        image_processor: Any,
        video_processor: Any,
        inference_backend: ClipstralBackend,
        *,
        output_dict: bool,
        logit_scale_mode: str,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.video_processor = video_processor
        self.inference_backend = inference_backend
        self.output_dict = output_dict
        self.logit_scale_mode = logit_scale_mode

    @property
    def capabilities(self) -> Mapping[str, bool]:
        return self.inference_backend.capabilities

    @property
    def embedding_space_metadata(self) -> EmbeddingSpaceMetadata:
        return self.inference_backend.embedding_space_metadata

    @property
    def native_video_max_frames(self) -> int:
        return MAX_VIDEO_FRAMES

    @property
    def native_video_processing_metadata(self) -> Mapping[str, object]:
        try:
            processor_version = (
                f"clipstral-keep-ratio-224-cv2-pyav-pts-uniform-v1;"
                f"transformers=={version('transformers')};"
                f"opencv-python-headless=={version('opencv-python-headless')};"
                f"av=={version('av')}"
            )
        except PackageNotFoundError as error:
            raise RuntimeError(
                'Native Clipstral video indexing requires `pip install "openvlclip[clipstral,video]"`.'
            ) from error
        return {
            "processor_version": processor_version,
            "total_pixels": 224 * 224 * MAX_VIDEO_FRAMES,
        }

    def validate_embedding_dimension(self, value: object | None, *, name: str) -> int:
        return self.inference_backend.validate_embedding_dimension(value, name=name)

    def to(self, *args: Any, **kwargs: Any) -> ClipstralModel:
        requested_dtype = kwargs.get("dtype")
        for argument in args:
            if isinstance(argument, torch.dtype):
                requested_dtype = argument
            elif isinstance(argument, torch.Tensor):
                requested_dtype = argument.dtype
        if requested_dtype == torch.float16:
            raise ValueError("FP16 is not supported; use FP32 or BF16.")
        return super().to(*args, **kwargs)

    def half(self) -> ClipstralModel:
        raise ValueError("FP16 is not supported; use FP32 or BF16.")

    def encode_texts(
        self,
        texts: str | Sequence[str],
        *,
        instruction: str | None = None,
        normalize: bool = False,
        truncate_dim: int | None = None,
    ) -> torch.Tensor:
        self.validate_embedding_dimension(truncate_dim, name="truncate_dim")
        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a bool.")
        if instruction is not None:
            raise NotImplementedError("Clipstral does not support instructions.")
        if isinstance(texts, str):
            values = [texts]
        elif isinstance(texts, Sequence) and not isinstance(texts, (bytes, bytearray)):
            values = list(texts)
        else:
            raise TypeError("texts must be a string or sequence of strings.")
        if not values:
            raise ValueError("texts must not be empty.")
        if any(not isinstance(text, str) for text in values):
            raise TypeError("texts must contain only strings.")
        tokens = self.tokenizer(values, padding=True, return_tensors="pt")
        if not isinstance(tokens, Mapping):
            raise TypeError("Clipstral tokenizer must return a mapping.")
        ids, mask = tokens.get("input_ids"), tokens.get("attention_mask")
        if not isinstance(ids, torch.Tensor) or not isinstance(mask, torch.Tensor):
            raise TypeError(
                "Clipstral tokenizer must return input_ids and attention_mask."
            )
        if ids.ndim != 2 or mask.shape != ids.shape or ids.shape[0] != len(values):
            raise RuntimeError(
                "Clipstral tokenizer returned invalid token or mask shapes."
            )
        device, _ = _device_dtype(self.backend)
        with torch.inference_mode():
            features = self.backend.get_text_features(
                ids.to(device), mask.to(device), normalize=normalize
            )
        return _check_features(features, len(values))

    def encode_text(
        self,
        text: torch.Tensor,
        normalize: bool = False,
        *,
        truncate_dim: int | None = None,
    ) -> NoReturn:
        raise NotImplementedError(
            "Clipstral token IDs do not carry the attention mask; use encode_texts()."
        )

    def encode_image(
        self,
        image: ProcessedImageBatch,
        normalize: bool = False,
        *,
        truncate_dim: int | None = None,
    ) -> torch.Tensor:
        self.validate_embedding_dimension(truncate_dim, name="truncate_dim")
        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a bool.")
        if isinstance(image, torch.Tensor):
            if image.ndim == 3:
                pixels = [image]
            elif image.ndim == 4:
                pixels = list(image.unbind(0))
            else:
                raise ValueError(
                    "Clipstral images must have shape [3,H,W] or [B,3,H,W]."
                )
        elif isinstance(image, Sequence) and not isinstance(
            image, (str, bytes, bytearray)
        ):
            pixels = list(image)
        else:
            raise TypeError(
                "Use the Clipstral preprocess on PIL images before encode_image()."
            )
        if not pixels:
            raise ValueError("Image batch must not be empty.")
        for pixel in pixels:
            _validate_pixel(pixel)
        device, dtype = _device_dtype(self.backend)
        with torch.inference_mode():
            features = self.backend.get_image_features(
                [pixel.to(device=device, dtype=dtype) for pixel in pixels]
            )
        return _check_features(features, len(pixels))

    def encode_video(
        self,
        video: VideoInput,
        *,
        normalize: bool = False,
        truncate_dim: int | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
    ) -> torch.Tensor:
        self.validate_embedding_dimension(truncate_dim, name="truncate_dim")
        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a bool.")
        limit = 16 if max_frames is None else max_frames
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("max_frames must be an integer.")
        if not 1 <= limit <= MAX_VIDEO_FRAMES:
            raise ValueError(f"max_frames must be between 1 and {MAX_VIDEO_FRAMES}.")
        if fps is not None:
            if isinstance(fps, bool) or not isinstance(fps, (int, float)):
                raise TypeError("fps must be a positive finite number or None.")
            if not isfinite(fps) or fps <= 0:
                raise ValueError("fps must be a positive finite number.")
        if isinstance(video, (str, PathLike)):
            path = Path(video).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Video file does not exist: {path}")
            frames = _sample_file(path, fps=fps, limit=limit)
        elif isinstance(video, Sequence) and not isinstance(video, (bytes, bytearray)):
            if fps is not None:
                raise ValueError(
                    "fps is only valid for video files, not decoded frames."
                )
            if not video:
                raise ValueError("Video frame sequence must not be empty.")
            if any(
                not isinstance(frame, (Image.Image, str, PathLike)) for frame in video
            ):
                raise TypeError("Video frames must be PIL images or local image paths.")
            frames = []
            try:
                for index in _sample_indices(len(video), limit):
                    frame = video[index]
                    if isinstance(frame, Image.Image):
                        frames.append(frame.convert("RGB"))
                    else:
                        with Image.open(frame) as source:
                            frames.append(source.convert("RGB"))
            except (OSError, ValueError):
                for frame in frames:
                    frame.close()
                raise
        else:
            raise TypeError("video must be a local path or sequence of frames.")
        try:
            if not frames:
                raise ValueError("Video contains no sampled frames.")
            pixels = _pixels(self.video_processor, frames)
            if any(pixel.shape != pixels[0].shape for pixel in pixels):
                raise ValueError(
                    "Video frames must have consistent aspect ratios after preprocessing."
                )
            device, dtype = _device_dtype(self.backend)
            clip = torch.stack(pixels).to(device=device, dtype=dtype)
            with torch.inference_mode():
                features = self.backend.get_video_features([clip])
            return _check_features(features, 1)
        finally:
            for frame in frames:
                frame.close()

    def encode_multimodal(
        self,
        items: MultimodalInput,
        *,
        normalize: bool = False,
        truncate_dim: int | None = None,
    ) -> NoReturn:
        raise NotImplementedError("Clipstral does not support joint multimodal inputs.")

    def encode_patches(
        self, image: ProcessedImageBatch, normalize: bool = False
    ) -> NoReturn:
        raise NotImplementedError("Clipstral does not expose patch embeddings.")

    def similarity_map(
        self,
        image: ProcessedImageBatch,
        text: str | Sequence[str],
        output_size: tuple[int, int] | None = None,
    ) -> NoReturn:
        raise NotImplementedError("Clipstral does not expose similarity maps.")

    def forward(
        self,
        image: ProcessedImageBatch | None = None,
        text: torch.Tensor | None = None,
        *,
        truncate_dim: int | None = None,
    ) -> (
        tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]
        | dict[str, object]
    ):
        if image is None and text is None:
            raise ValueError("At least one of image or text must be provided.")
        self.validate_embedding_dimension(truncate_dim, name="truncate_dim")
        image_features = (
            self.encode_image(image, normalize=True) if image is not None else None
        )
        text_features = None
        if text is not None:
            if not isinstance(text, torch.Tensor) or not text.is_floating_point():
                raise NotImplementedError(
                    "Pass encode_texts() features, not token IDs."
                )
            if text.ndim != 2 or text.shape[0] == 0:
                raise ValueError("text features must be a non-empty Tensor[B,1024].")
            text_features = F.normalize(_check_features(text, text.shape[0]), dim=-1)
        device, _ = _device_dtype(self.backend)
        scale = (
            self.backend.logit_scale.float().exp().squeeze()
            if self.logit_scale_mode == "strict"
            else torch.ones((), dtype=torch.float32, device=device)
        )
        if self.output_dict:
            return {
                "image_features": image_features,
                "text_features": text_features,
                "logit_scale": scale,
            }
        return image_features, text_features, scale

    def get_logits(
        self,
        image: ProcessedImageBatch,
        text: torch.Tensor,
        *,
        truncate_dim: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = self.forward(image, text, truncate_dim=truncate_dim)
        if isinstance(result, dict):
            image_features, text_features, scale = (
                result["image_features"],
                result["text_features"],
                result["logit_scale"],
            )
        else:
            image_features, text_features, scale = result
        logits = scale * (image_features @ text_features.T)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Clipstral produced non-finite logits.")
        return logits, logits.T


def _sample_indices(count: int, limit: int) -> list[int]:
    return np.linspace(0, count - 1, min(count, limit)).round().astype(int).tolist()


def _file_frames(path: Path, fps: float | None) -> Iterator[Image.Image]:
    from openvlclip.video_search import _iter_sampled_frames, _load_av

    if fps is not None:
        for sample in _iter_sampled_frames(path, Fraction(1, 1) / Fraction(str(fps))):
            yield sample.image
        return
    av = _load_av()
    try:
        with av.open(str(path), mode="r") as container:
            if not container.streams.video:
                raise ValueError(f"Video contains no video stream: {path}")
            for frame in container.decode(video=0):
                yield frame.to_image().convert("RGB")
    except (OSError, ValueError, av.error.FFmpegError) as error:
        raise ValueError(f"Could not decode video {path}: {error}") from error


def _sample_file(path: Path, *, fps: float | None, limit: int) -> list[Image.Image]:
    count = 0
    for frame in _file_frames(path, fps):
        count += 1
        frame.close()
    selected = set(_sample_indices(count, limit)) if count else set()
    frames: list[Image.Image] = []
    for index, frame in enumerate(_file_frames(path, fps)):
        if index in selected:
            frames.append(frame)
        else:
            frame.close()
    return frames


class ClipstralBackend:
    backend_id = BACKEND_ID
    capabilities = freeze_capabilities(
        {
            "image_embedding": True,
            "text_embedding": True,
            "image_text_similarity": True,
            "patch_embedding": False,
            "text_similarity_map": False,
            "mrl": False,
            "selective_loading": False,
            "video_embedding": True,
            "multimodal_embedding": False,
            "instruction_aware": False,
            "variable_resolution": True,
            "sigmoid_logits": False,
        }
    )
    embedding_space_metadata = EmbeddingSpaceMetadata(
        backend_id=BACKEND_ID,
        model_id=MODEL_ID,
        model_revision=REVISION,
        embedding_strategy="clipstral-eos-vision-temporal-v1",
        normalization="native-image-video-l2-text-optional-v1",
        preprocessing_id="clipstral-keep-ratio-448-cv2-inter-area-grid28-video224-v1",
        index_prompt=None,
        query_prompt_name=None,
        query_prompt=None,
    )

    def capabilities_for(self, modalities: tuple[str, ...]) -> Mapping[str, bool]:
        return capabilities_for_modalities(self.capabilities, modalities)

    def validate_embedding_dimension(self, value: object | None, *, name: str) -> int:
        dimension = (
            DIMENSION
            if value is None
            else validate_positive_embedding_dimension(value, name=name)
        )
        if dimension != DIMENSION:
            raise ValueError(f"{name} must be {DIMENSION} for Clipstral.")
        return dimension

    def load_model(
        self,
        *,
        model_id: str,
        revision: str,
        cache_dir: str | None,
        device: torch.device,
        dtype: torch.dtype,
        output_dict: bool,
        logit_scale_mode: str,
        modalities: tuple[str, ...] | None,
    ) -> ClipstralModel:
        if model_id != MODEL_ID or revision != REVISION:
            raise ValueError(
                "Only the registered pinned Clipstral checkpoint is supported."
            )
        if modalities not in (None, ("text", "image")):
            raise NotImplementedError("Clipstral does not support selective loading.")
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Clipstral supports FP32 and BF16 only.")
        try:
            import cv2  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                'Clipstral requires `pip install "openvlclip[clipstral]"`.'
            ) from error
        options = {
            "revision": REVISION,
            "cache_dir": cache_dir,
            "trust_remote_code": True,
        }
        loaded = AutoModel.from_pretrained(
            MODEL_ID,
            **options,
            use_safetensors=True,
            dtype=dtype,
            output_loading_info=True,
        )
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise RuntimeError("Transformers did not return Clipstral loading details.")
        model, loading_info = loaded
        if not isinstance(model, nn.Module) or not isinstance(loading_info, Mapping):
            raise TypeError("Transformers returned invalid Clipstral loading details.")
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            issues = loading_info.get(key, ())
            if not isinstance(issues, (Sequence, set)):
                raise TypeError(f"Transformers returned invalid {key} loading details.")
            if issues:
                raise RuntimeError(
                    f"Clipstral checkpoint loading reported {key}: {issues}"
                )
        if (
            getattr(model.config, "model_type", None) != "mistral_contrastive"
            or getattr(model.config, "projection_dim", None) != DIMENSION
            or getattr(model, "temporal_encoder", None) is None
        ):
            raise RuntimeError(
                "The Clipstral checkpoint has an unexpected model configuration."
            )
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
        if tokenizer.padding_side != "right":
            raise RuntimeError("Clipstral requires right-padding tokenization.")
        image_processor = AutoImageProcessor.from_pretrained(MODEL_ID, **options)
        video_processor = AutoImageProcessor.from_pretrained(
            MODEL_ID, **options, size=224
        )
        for processor, size in ((image_processor, 448), (video_processor, 224)):
            if (
                processor.transform != "keep_ratio"
                or processor.size != size
                or processor.use_cv2_resize is not True
            ):
                raise RuntimeError(
                    "The Clipstral processor configuration does not match the pinned policy."
                )
        model = model.to(device=device, dtype=dtype).eval()
        return ClipstralModel(
            model,
            tokenizer,
            image_processor,
            video_processor,
            self,
            output_dict=output_dict,
            logit_scale_mode=logit_scale_mode,
        ).eval()

    def create_tokenizer(
        self,
        *,
        model_id: str,
        revision: str,
        cache_dir: str | None,
        prompt_name: str | None,
        context_length: int | None,
    ) -> NoReturn:
        raise NotImplementedError(
            "Clipstral token IDs do not carry the attention mask; use encode_texts()."
        )

    def create_preprocess(self, model: ClipstralModel) -> ClipstralPreprocess:
        return ClipstralPreprocess(model.image_processor)

    def encode_image(
        self,
        model: ClipstralModel,
        image: ProcessedImageBatch,
        *,
        normalize: bool,
        truncate_dim: int | None,
    ) -> torch.Tensor:
        return model.encode_image(image, normalize=normalize, truncate_dim=truncate_dim)

    def encode_text(
        self,
        model: ClipstralModel,
        text: torch.Tensor,
        *,
        normalize: bool,
        truncate_dim: int | None,
    ) -> torch.Tensor:
        return model.encode_text(text, normalize=normalize, truncate_dim=truncate_dim)
