"""Streaming image-file embedding API."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Protocol

import torch
from PIL import Image

from openvlclip._dimensions import (
    DEFAULT_EMBEDDING_DIMENSION,
)
from openvlclip.backends.base import (
    ProcessedImage,
    ProcessedImageBatch,
    stack_processed_images,
    validate_model_embedding_dimension,
)

type ImagePath = str | PathLike[str]
type ImageEmbedding = tuple[Path, torch.Tensor]
_DEFAULT_BATCH_SIZE = 8

__all__ = ["ImageEmbedding", "ImagePath", "iter_image_embeddings"]


class _ImageEncoder(Protocol):
    def parameters(self) -> Iterator[torch.nn.Parameter]: ...

    def encode_image(
        self,
        image: ProcessedImageBatch,
        *,
        truncate_dim: int | None = None,
    ) -> torch.Tensor: ...


def _validate_batch_size(batch_size: int) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be a positive integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")


def iter_image_embeddings(
    model: torch.nn.Module,
    preprocess: Callable[[Image.Image], ProcessedImage],
    image_paths: Iterable[ImagePath],
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    embedding_dim: int | None = None,
) -> Iterator[ImageEmbedding]:
    """Lazily encode image paths and yield ordered paths with CPU embeddings.

    The encoder is taken from the supplied model, whose parameters determine the
    inference device. If ``embedding_dim`` is omitted, the model's native
    embedding dimension is used. Each returned embedding is a CPU Tensor.
    """
    _validate_batch_size(batch_size)
    embedding_dim = validate_model_embedding_dimension(
        model,
        embedding_dim,
        name="embedding_dim",
    )
    if isinstance(image_paths, (str, PathLike)):
        raise TypeError("image_paths must be an iterable of paths, not one path.")

    try:
        paths = iter(image_paths)
    except TypeError as error:
        raise TypeError("image_paths must be an iterable of paths.") from error

    return _stream_image_embeddings(
        model,
        preprocess,
        paths,
        batch_size,
        embedding_dim,
    )


_iter_image_embeddings = iter_image_embeddings


def _stream_image_embeddings(
    model: _ImageEncoder,
    preprocess: Callable[[Image.Image], ProcessedImage],
    image_paths: Iterator[ImagePath],
    batch_size: int,
    embedding_dim: int,
) -> Iterator[ImageEmbedding]:
    def image_items() -> Iterator[tuple[int, Path, ProcessedImage]]:
        for input_index, image_path in enumerate(image_paths):
            try:
                path = Path(image_path)
            except TypeError as error:
                raise TypeError(
                    f"Image path at input index {input_index} must be a string or Path."
                ) from error
            yield input_index, path, _load_preprocessed_image(
                path, preprocess, input_index
            )

    yield from _stream_indexed_embeddings(
        model, image_items(), batch_size, "images", embedding_dim
    )


def _iter_preprocessed_embeddings[EmbeddingKey](
    model: _ImageEncoder,
    image_items: Iterable[tuple[EmbeddingKey, ProcessedImage]],
    *,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    item_kind: str = "images",
    embedding_dim: int | None = None,
) -> Iterator[tuple[EmbeddingKey, torch.Tensor]]:
    """Batch preprocessed image tensors, yielding their keys and CPU embeddings."""
    _validate_batch_size(batch_size)
    embedding_dim = validate_model_embedding_dimension(
        model,
        embedding_dim,
        name="embedding_dim",
    )
    if isinstance(image_items, (str, PathLike)):
        raise TypeError("image_items must be an iterable of keyed image tensors.")
    try:
        items = iter(image_items)
    except TypeError as error:
        raise TypeError(
            "image_items must be an iterable of keyed image tensors."
        ) from error

    return _stream_preprocessed_embeddings(
        model,
        items,
        batch_size,
        item_kind,
        embedding_dim,
    )


def _stream_preprocessed_embeddings[EmbeddingKey](
    model: _ImageEncoder,
    image_items: Iterator[tuple[EmbeddingKey, ProcessedImage]],
    batch_size: int,
    item_kind: str,
    embedding_dim: int,
) -> Iterator[tuple[EmbeddingKey, torch.Tensor]]:
    def validated_items() -> Iterator[tuple[int, EmbeddingKey, ProcessedImage]]:
        for input_index, item in enumerate(image_items):
            try:
                key, image_tensor = item
            except (TypeError, ValueError) as error:
                raise TypeError(
                    f"Preprocessed item at input index {input_index} must be a (key, Tensor) pair."
                ) from error
            yield input_index, key, _validate_processed_image(
                image_tensor,
                input_index=input_index,
                source="Preprocessed item",
            )

    yield from _stream_indexed_embeddings(
        model, validated_items(), batch_size, item_kind, embedding_dim
    )


def _stream_indexed_embeddings[EmbeddingKey](
    model: _ImageEncoder,
    image_items: Iterator[tuple[int, EmbeddingKey, ProcessedImage]],
    batch_size: int,
    item_kind: str,
    embedding_dim: int,
) -> Iterator[tuple[EmbeddingKey, torch.Tensor]]:
    pending: list[tuple[int, EmbeddingKey, ProcessedImage]] = []
    for item in image_items:
        pending.append(item)
        if len(pending) == batch_size:
            yield from _encode_image_chunk(
                model,
                pending,
                batch_size,
                item_kind=item_kind,
                embedding_dim=embedding_dim,
            )
            pending.clear()

    if pending:
        yield from _encode_image_chunk(
            model,
            pending,
            batch_size,
            item_kind=item_kind,
            embedding_dim=embedding_dim,
        )


def _load_preprocessed_image(
    path: Path,
    preprocess: Callable[[Image.Image], ProcessedImage],
    input_index: int,
) -> ProcessedImage:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image.load()
                image_tensor = preprocess(image)
                return _validate_processed_image(
                    image_tensor,
                    input_index=input_index,
                    source=f"Preprocessing image ({path})",
                )
    except (
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise ValueError(
            f"Could not read image at input index {input_index} ({path}): {error}"
        ) from error


def _validate_processed_image(
    image: object,
    *,
    input_index: int,
    source: str,
) -> ProcessedImage:
    if isinstance(image, torch.Tensor):
        if image.ndim != 3:
            raise ValueError(
                f"{source} at input index {input_index} must return a [C,H,W] Tensor; "
                f"received {tuple(image.shape)}."
            )
        return image
    if isinstance(image, Image.Image):
        return image.copy()
    if not isinstance(image, Mapping):
        raise TypeError(
            f"{source} at input index {input_index} did not return a Tensor, "
            "PIL image, or processor mapping."
        )
    if not image or any(
        not isinstance(key, str)
        or not isinstance(value, torch.Tensor)
        or value.ndim == 0
        for key, value in image.items()
    ):
        raise TypeError(
            f"{source} at input index {input_index} must return a non-empty "
            "mapping of names to non-scalar Tensors."
        )
    return image


def _processed_image_shape_key(
    image: ProcessedImage,
) -> tuple[object, ...]:
    if isinstance(image, torch.Tensor):
        return ("tensor", tuple(image.shape))
    if isinstance(image, Image.Image):
        return ("pil",)
    return (
        "mapping",
        tuple(
            sorted(
                (key, tuple(value.shape))
                for key, value in image.items()
                if isinstance(value, torch.Tensor)
            )
        ),
    )


def _encode_image_chunk[EmbeddingKey](
    model: _ImageEncoder,
    items: list[tuple[int, EmbeddingKey, ProcessedImage]],
    batch_size: int,
    *,
    item_kind: str = "images",
    embedding_dim: int = DEFAULT_EMBEDDING_DIMENSION,
) -> Iterator[tuple[EmbeddingKey, torch.Tensor]]:
    try:
        model_device = next(model.parameters()).device
    except StopIteration as error:
        raise RuntimeError(
            "The model has no parameters to determine its device."
        ) from error

    groups: dict[
        tuple[object, ...],
        list[tuple[int, tuple[int, EmbeddingKey, ProcessedImage]]],
    ] = {}
    for position, item in enumerate(items):
        groups.setdefault(_processed_image_shape_key(item[2]), []).append(
            (position, item)
        )

    ordered_features: list[torch.Tensor | None] = [None] * len(items)
    for group in groups.values():
        positions = [position for position, _ in group]
        input_indices = [item[0] for _, item in group]
        processed_images = [item[2] for _, item in group]
        if all(isinstance(image, Image.Image) for image in processed_images):
            image_batch = processed_images
        else:
            image_batch = stack_processed_images(
                processed_images,
                backend_name="image",
            )
        try:
            if isinstance(image_batch, torch.Tensor):
                image_batch = image_batch.to(model_device)
            elif isinstance(image_batch, Mapping):
                image_batch = {
                    key: value.to(model_device) for key, value in image_batch.items()
                }
            elif not (
                isinstance(image_batch, Sequence)
                and all(isinstance(image, Image.Image) for image in image_batch)
            ):
                raise TypeError(
                    "Image batching requires Tensor, processor mapping, or PIL inputs."
                )
            with torch.inference_mode():
                if embedding_dim == DEFAULT_EMBEDDING_DIMENSION:
                    features = model.encode_image(image_batch)
                else:
                    features = model.encode_image(
                        image_batch,
                        truncate_dim=embedding_dim,
                    )
        except torch.cuda.OutOfMemoryError as error:
            raise RuntimeError(
                f"CUDA ran out of memory while embedding {item_kind} at input indices "
                f"{input_indices} (items={[str(item[1]) for _, item in group]}, "
                f"batch_size={batch_size}); reduce batch_size."
            ) from error
        finally:
            for _, (_, _, processed_image) in group:
                if isinstance(processed_image, Image.Image):
                    processed_image.close()

        expected_shape = (len(group), embedding_dim)
        if (
            not isinstance(features, torch.Tensor)
            or tuple(features.shape) != expected_shape
        ):
            actual_shape = (
                tuple(features.shape)
                if isinstance(features, torch.Tensor)
                else type(features).__name__
            )
            raise RuntimeError(
                "Image encoder returned an invalid embedding batch: "
                f"expected {expected_shape}, received {actual_shape}."
            )
        if not torch.isfinite(features).all().item():
            raise RuntimeError("Image encoder returned non-finite embeddings.")

        cpu_features = features.detach().to(device="cpu")
        for position, embedding in zip(positions, cpu_features.unbind(0), strict=True):
            ordered_features[position] = embedding

    for item, embedding in zip(items, ordered_features, strict=True):
        if embedding is None:
            raise RuntimeError("Image encoder did not produce an embedding.")
        yield item[1], embedding
