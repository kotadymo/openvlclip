"""Opt-in CPU FP32 comparison with the pinned official Clipstral model."""

from __future__ import annotations

import platform
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from openvlclip import create_model_and_transforms
from openvlclip.backends.mistral_multimodal_embed import MODEL_ID, REVISION
from openvlclip.batching import iter_image_embeddings

ATOL = 1e-5
RTOL = 1e-5


def compare(name: str, actual: torch.Tensor, reference: torch.Tensor) -> None:
    if actual.shape != reference.shape or not torch.isfinite(actual).all():
        raise AssertionError(f"{name}: invalid shape or non-finite values")
    difference = (actual.float() - reference.float()).abs().max().item()
    print(f"{name}: max_abs_error={difference:.9g} atol={ATOL} rtol={RTOL}", flush=True)
    torch.testing.assert_close(actual, reference, atol=ATOL, rtol=RTOL)


def main() -> None:
    print(
        f"python={sys.version} platform={platform.platform()} "
        f"torch={torch.__version__} transformers={transformers.__version__} "
        f"numpy={np.__version__} cv2={cv2.__version__} revision={REVISION}",
        flush=True,
    )
    options = {"revision": REVISION, "trust_remote_code": True}
    print("Loading independent official CPU FP32 model...", flush=True)
    official = AutoModel.from_pretrained(
        MODEL_ID, **options, use_safetensors=True, dtype=torch.float32
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **options)
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, **options)
    video_processor = AutoImageProcessor.from_pretrained(MODEL_ID, **options, size=224)
    print("Loading independent OpenVLCLIP CPU FP32 model...", flush=True)
    model, preprocess, _ = create_model_and_transforms("clipstral", precision="fp32")
    assert model.backend is not official

    texts = ["A red square.", "青い空の下にいる猫"]
    tokens = tokenizer(texts, padding=True, return_tensors="pt")
    wrapper_tokens = model.tokenizer(texts, padding=True, return_tensors="pt")
    for key in ("input_ids", "attention_mask"):
        compare(f"text {key}", wrapper_tokens[key], tokens[key])
    with torch.inference_mode():
        expected_text = official.get_text_features(
            tokens["input_ids"], tokens["attention_mask"]
        )
        actual_text = model.encode_texts(texts, normalize=True)
        expected_raw_text = official.get_text_features(
            tokens["input_ids"], tokens["attention_mask"], normalize=False
        )
        actual_raw_text = model.encode_texts(texts, normalize=False)
    compare("text embeddings", actual_text, expected_text)
    compare("raw text embeddings", actual_raw_text, expected_raw_text)

    images = [Image.new("RGB", (192, 96), "red"), Image.new("RGB", (96, 192), "blue")]
    expected_pixels = processor(images)["pixel_values"]
    actual_pixels = [preprocess(image) for image in images]
    for i, (actual, expected) in enumerate(
        zip(actual_pixels, expected_pixels, strict=True)
    ):
        compare(f"image {i} preprocessing", actual, expected)
    print("Comparing image embeddings...", flush=True)
    with torch.inference_mode():
        expected_image = official.get_image_features(expected_pixels)
        actual_image = model.encode_image(actual_pixels, normalize=True)
    compare("image embeddings", actual_image, expected_image)
    with tempfile.TemporaryDirectory() as directory:
        paths = [Path(directory) / f"{index}.png" for index in range(3)]
        for path, image in zip(paths, (images[0], images[1], images[0]), strict=True):
            image.save(path)
        streamed = list(iter_image_embeddings(model, preprocess, paths, batch_size=3))
        if [path for path, _ in streamed] != paths:
            raise AssertionError("image streaming did not preserve input order")
        streamed_features = torch.stack([feature for _, feature in streamed])
    compare(
        "streamed image embeddings",
        streamed_features,
        expected_image[[0, 1, 0]],
    )
    with torch.inference_mode():
        official_output = official(
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
            pixel_values=expected_pixels,
        )
    actual_logits, actual_logits_t = model.get_logits(actual_pixels, actual_text)
    compare("image logits", actual_logits, official_output.logits_per_image)
    compare("text logits", actual_logits_t, official_output.logits_per_text)

    frames = [Image.new("RGB", (224, 224), (i * 13, i * 7, i * 3)) for i in range(16)]
    expected_video_pixels = video_processor(frames)["pixel_values"]
    actual_video_pixels = model.video_processor(frames)["pixel_values"]
    for i, (actual, expected) in enumerate(
        zip(actual_video_pixels, expected_video_pixels, strict=True)
    ):
        compare(f"video frame {i} preprocessing", actual, expected)
    print("Comparing native 16-frame video embeddings...", flush=True)
    with torch.inference_mode():
        expected_video = official.get_video_features(
            [torch.stack(expected_video_pixels)]
        )
        actual_video = model.encode_video(frames, normalize=True, max_frames=16)
    compare("video embeddings", actual_video, expected_video)
    for name, value in (
        ("text", actual_text),
        ("image", actual_image),
        ("video", actual_video),
    ):
        compare(f"{name} L2 norms", value.norm(dim=-1), torch.ones(value.shape[0]))
    print("PASS: all CPU FP32 comparisons", flush=True)


if __name__ == "__main__":
    main()
