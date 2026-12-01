"""Pinned IBM Granite Embedding Vision R2 inference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from openvlclip._dimensions import validate_positive_embedding_dimension
from openvlclip.backends.base import MultimodalInput, ProcessedImageBatch, VideoInput
from openvlclip.capabilities import capabilities_for_modalities, freeze_capabilities
from openvlclip.embedding_space import EmbeddingSpaceMetadata

MODEL_NAME = "granite-embedding-748m-vision-r2"
MODEL_ID = "ibm-granite/granite-embedding-748m-vision-r2"
REVISION = "7998c8b63ecc66aa266005eff1bba8b920c1b2d5"
BACKEND_ID = "granite-vision-multivector"
DIMENSIONS = (768, 512, 384, 256, 128)


def _texts(texts: str | Sequence[str]) -> list[str]:
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, Sequence) or isinstance(texts, (bytes, bytearray)):
        raise TypeError("texts must be a string or sequence of strings.")
    if not texts:
        raise ValueError("texts must not be empty.")
    if any(not isinstance(text, str) for text in texts):
        raise TypeError("texts must contain only strings.")
    if any(not text.strip() for text in texts):
        raise ValueError("texts must not contain empty strings.")
    return list(texts)


def _images(images: ProcessedImageBatch) -> list[Image.Image]:
    if isinstance(images, Image.Image):
        images = [images]
    if not isinstance(images, Sequence) or isinstance(images, (str, bytes, bytearray)):
        raise TypeError("images must be PIL images returned by preprocess.")
    if not images:
        raise ValueError("images must not be empty.")
    if any(not isinstance(image, Image.Image) for image in images):
        raise TypeError("images must contain only PIL images.")
    return list(images)


def maxsim(
    queries: Sequence[torch.Tensor], documents: Sequence[torch.Tensor]
) -> torch.Tensor:
    """Return the query-by-document MaxSim matrix of token-vector inner products."""
    for name, vectors in (("queries", queries), ("documents", documents)):
        if not isinstance(vectors, Sequence) or not vectors:
            raise ValueError(f"{name} must be a non-empty sequence.")
        for vector in vectors:
            if (
                not isinstance(vector, torch.Tensor)
                or vector.ndim != 2
                or vector.shape[0] == 0
                or vector.shape[1] != 128
                or not vector.is_floating_point()
            ):
                raise ValueError(
                    f"{name} must contain non-empty floating [T,128] tensors."
                )
            if not torch.isfinite(vector).all().item():
                raise ValueError(f"{name} must contain finite values.")
    return torch.stack(
        [
            torch.stack([(query @ doc.T).max(dim=1).values.sum() for doc in documents])
            for query in queries
        ]
    )


class GranitePreprocess:
    def __call__(self, image: Image.Image) -> Image.Image:
        if not isinstance(image, Image.Image):
            raise TypeError("preprocess expects a PIL image.")
        return image.convert("RGB")


class GraniteModel(nn.Module):
    def __init__(
        self,
        backend: nn.Module,
        inference_backend: GraniteBackend,
        *,
        output_dict: bool,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.inference_backend = inference_backend
        self.output_dict = output_dict

    @property
    def capabilities(self) -> Mapping[str, bool]:
        return self.inference_backend.capabilities

    @property
    def embedding_space_metadata(self) -> EmbeddingSpaceMetadata:
        return self.inference_backend.embedding_space_metadata

    def validate_embedding_dimension(self, value: object | None, *, name: str) -> int:
        return self.inference_backend.validate_embedding_dimension(value, name=name)

    def to(self, *args: Any, **kwargs: Any) -> GraniteModel:
        dtype = kwargs.get("dtype")
        for arg in args:
            if isinstance(arg, torch.dtype):
                dtype = arg
            elif isinstance(arg, torch.Tensor):
                dtype = arg.dtype
        if dtype == torch.float16:
            raise ValueError("FP16 is not supported; use FP32 or BF16.")
        return super().to(*args, **kwargs)

    def half(self) -> GraniteModel:
        raise ValueError("FP16 is not supported; use FP32 or BF16.")

    def _encode(self, items: list[Any], *, query: bool) -> list[Mapping[str, Any]]:
        method = self.backend.encode_query if query else self.backend.encode_document
        outputs = method(items, output_value=None, show_progress_bar=False)
        if not isinstance(outputs, list) or len(outputs) != len(items):
            raise RuntimeError("Granite returned an invalid number of outputs.")
        if any(not isinstance(output, Mapping) for output in outputs):
            raise RuntimeError("Granite returned invalid feature mappings.")
        return outputs

    def _single(
        self,
        outputs: list[Mapping[str, Any]],
        *,
        normalize: bool,
        truncate_dim: int | None,
    ) -> torch.Tensor:
        dimension = self.validate_embedding_dimension(truncate_dim, name="truncate_dim")
        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a bool.")
        features = [output.get("sentence_embedding") for output in outputs]
        if any(
            not isinstance(value, torch.Tensor)
            or value.shape != (768,)
            or not value.is_floating_point()
            or not torch.isfinite(value).all().item()
            for value in features
        ):
            raise RuntimeError("Granite returned invalid 768-dimensional embeddings.")
        result = torch.stack(features)[:, :dimension]
        return F.normalize(result, dim=-1) if normalize or dimension != 768 else result

    def _multi(self, outputs: list[Mapping[str, Any]]) -> list[torch.Tensor]:
        result = []
        for output in outputs:
            tokens, mask = output.get("token_embeddings"), output.get("attention_mask")
            if (
                not isinstance(tokens, torch.Tensor)
                or tokens.ndim != 2
                or tokens.shape[1] != 128
                or not tokens.is_floating_point()
                or not isinstance(mask, torch.Tensor)
                or mask.ndim != 1
                or mask.shape[0] != tokens.shape[0]
                or not torch.isfinite(tokens).all().item()
                or not torch.isfinite(mask).all().item()
                or not ((mask == 0) | (mask == 1)).all().item()
            ):
                raise RuntimeError(
                    "Granite returned invalid token embeddings or attention mask."
                )
            selected = tokens[mask.bool()]
            if selected.shape[0] == 0:
                raise RuntimeError("Granite returned no valid tokens.")
            result.append(selected)
        return result

    def encode_texts(
        self,
        texts: str | Sequence[str],
        *,
        instruction: str | None = None,
        normalize: bool = False,
        truncate_dim: int | None = None,
    ) -> torch.Tensor:
        if instruction is not None:
            raise NotImplementedError("Granite custom instructions are not supported.")
        return self._single(
            self._encode(_texts(texts), query=True),
            normalize=normalize,
            truncate_dim=truncate_dim,
        )

    def encode_document_texts(
        self,
        texts: str | Sequence[str],
        *,
        normalize: bool = False,
        truncate_dim: int | None = None,
    ) -> torch.Tensor:
        return self._single(
            self._encode(_texts(texts), query=False),
            normalize=normalize,
            truncate_dim=truncate_dim,
        )

    def encode_image(
        self,
        image: ProcessedImageBatch,
        normalize: bool = False,
        *,
        truncate_dim: int | None = None,
    ) -> torch.Tensor:
        return self._single(
            self._encode(_images(image), query=False),
            normalize=normalize,
            truncate_dim=truncate_dim,
        )

    def encode_query_multivectors(
        self, texts: str | Sequence[str]
    ) -> list[torch.Tensor]:
        return self._multi(self._encode(_texts(texts), query=True))

    def encode_document_multivectors(
        self, documents: str | Image.Image | Sequence[str] | Sequence[Image.Image]
    ) -> list[torch.Tensor]:
        if isinstance(documents, str):
            items = _texts(documents)
        elif isinstance(documents, Image.Image):
            items = _images(documents)
        elif (
            isinstance(documents, Sequence)
            and documents
            and all(isinstance(item, str) for item in documents)
        ):
            items = _texts(documents)
        else:
            items = _images(documents)
        return self._multi(self._encode(items, query=False))

    def encode_text(
        self,
        text: torch.Tensor,
        normalize: bool = False,
        *,
        truncate_dim: int | None = None,
    ) -> NoReturn:
        raise NotImplementedError(
            "Granite token IDs omit role and attention mask; use encode_texts()."
        )

    def encode_multimodal(
        self,
        items: MultimodalInput,
        *,
        normalize: bool = False,
        truncate_dim: int | None = None,
    ) -> NoReturn:
        raise NotImplementedError("Granite does not support mixed document batches.")

    def encode_video(
        self,
        video: VideoInput,
        *,
        normalize: bool = False,
        truncate_dim: int | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
    ) -> NoReturn:
        raise NotImplementedError("Granite does not support video encoding.")

    def encode_patches(
        self, image: ProcessedImageBatch, normalize: bool = False
    ) -> NoReturn:
        raise NotImplementedError(
            "Use encode_document_multivectors() for token embeddings."
        )

    def similarity_map(
        self,
        image: ProcessedImageBatch,
        text: str | Sequence[str],
        output_size: tuple[int, int] | None = None,
    ) -> NoReturn:
        raise NotImplementedError("Granite does not support similarity maps.")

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
        dimension = self.validate_embedding_dimension(truncate_dim, name="truncate_dim")
        image_features = (
            self.encode_image(image, normalize=True, truncate_dim=dimension)
            if image is not None
            else None
        )
        text_features = None
        if text is not None:
            if not isinstance(text, torch.Tensor) or not text.is_floating_point():
                raise NotImplementedError(
                    "Pass encode_texts() features, not token IDs."
                )
            if (
                text.ndim != 2
                or text.shape[0] == 0
                or text.shape[1] != dimension
                or not torch.isfinite(text).all().item()
            ):
                raise ValueError(
                    "text must contain finite encoded features at the selected dimension."
                )
            text_features = F.normalize(text, dim=-1)
        scale = next(self.backend.parameters()).new_ones(())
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
            image_features, text_features = (
                result["image_features"],
                result["text_features"],
            )
        else:
            image_features, text_features, _ = result
        logits = image_features @ text_features.T
        return logits, logits.T


class GraniteBackend:
    backend_id = BACKEND_ID
    capabilities = freeze_capabilities(
        {
            "image_embedding": True,
            "text_embedding": True,
            "image_text_similarity": True,
            "patch_embedding": False,
            "text_similarity_map": False,
            "mrl": True,
            "selective_loading": False,
            "video_embedding": False,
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
        embedding_strategy="granite-query-document-dense-mrl-v1",
        normalization="native-l2-truncated-renormalized-v1",
        preprocessing_id="granite-naflex-patch16-min576-max2880-rgb-v1",
        index_prompt=None,
        query_prompt_name=None,
        query_prompt=None,
    )

    def capabilities_for(self, modalities: tuple[str, ...]) -> Mapping[str, bool]:
        return capabilities_for_modalities(self.capabilities, modalities)

    def validate_embedding_dimension(self, value: object | None, *, name: str) -> int:
        dimension = (
            768
            if value is None
            else validate_positive_embedding_dimension(value, name=name)
        )
        if dimension not in DIMENSIONS:
            raise ValueError(f"{name} must be one of {DIMENSIONS} for Granite.")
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
    ) -> GraniteModel:
        if model_id != MODEL_ID or revision != REVISION:
            raise ValueError(
                "Only the registered pinned Granite checkpoint is supported."
            )
        if modalities not in (None, ("text", "image")):
            raise NotImplementedError("Granite does not support selective loading.")
        if logit_scale_mode != "cosine":
            raise ValueError(
                'Granite has no CLIP logit scale; use logit_scale_mode="cosine".'
            )
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("Granite supports FP32 and BF16 only.")
        try:
            from sentence_transformers import MultiVectorEncoder
        except ImportError as error:
            raise RuntimeError(
                'Granite requires `pip install "openvlclip[granitevision]"`.'
            ) from error
        model = (
            MultiVectorEncoder(
                MODEL_ID,
                revision=REVISION,
                trust_remote_code=True,
                cache_folder=cache_dir,
                device=str(device),
                model_kwargs={"dtype": dtype},
            )
            .to(device=device, dtype=dtype)
            .eval()
        )
        return GraniteModel(model, self, output_dict=output_dict).eval()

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
            "Granite token IDs omit role and attention mask; use encode_texts()."
        )

    def create_preprocess(self, model: GraniteModel) -> GranitePreprocess:
        return GranitePreprocess()

    def encode_image(
        self,
        model: GraniteModel,
        image: ProcessedImageBatch,
        *,
        normalize: bool,
        truncate_dim: int | None,
    ) -> torch.Tensor:
        return model.encode_image(image, normalize=normalize, truncate_dim=truncate_dim)

    def encode_text(
        self,
        model: GraniteModel,
        text: torch.Tensor,
        *,
        normalize: bool,
        truncate_dim: int | None,
    ) -> torch.Tensor:
        return model.encode_text(text, normalize=normalize, truncate_dim=truncate_dim)
