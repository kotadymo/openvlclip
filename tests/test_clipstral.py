from __future__ import annotations

import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from openvlclip import create_model_and_transforms, get_tokenizer
from openvlclip.backends import mistral_multimodal_embed as clipstral
from openvlclip.image_search import (
    ImageIndexCompatibilityError,
    build_or_update_image_index,
    search_images,
)
from openvlclip.registry import get_default_registry
from openvlclip.video_search import (
    VideoIndexCompatibilityError,
    build_or_update_native_video_index,
    search_native_video,
)


class FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(()))
        self.logit_scale = nn.Parameter(torch.tensor([2.0]))
        self.config = SimpleNamespace(
            model_type="mistral_contrastive", projection_dim=1024
        )
        self.temporal_encoder = object()
        self.mask = None
        self.video = None

    def get_text_features(self, ids, mask, *, normalize):
        self.mask = mask.clone()
        features = torch.zeros((ids.shape[0], 1024))
        features[:, 0] = 2
        return F.normalize(features, dim=-1) if normalize else features

    def get_image_features(self, images):
        features = torch.zeros((len(images), 1024))
        for i, image in enumerate(images):
            features[i, 0] = image.mean()
            features[i, 1] = 1
        return F.normalize(features, dim=-1)

    def get_video_features(self, videos):
        self.video = videos[0].clone()
        features = torch.zeros((1, 1024))
        features[0, 0] = 1
        return features


class FakeTokenizer:
    padding_side = "right"

    def __call__(self, texts, *, padding, return_tensors):
        assert padding is True and return_tensors == "pt"
        assert texts == ["hello", "日本語の文章"] or len(texts) == 1
        if len(texts) == 2:
            return {
                "input_ids": torch.tensor([[1, 4, 2, 0], [1, 5, 6, 2]]),
                "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
            }
        return {
            "input_ids": torch.tensor([[1, 4, 2]]),
            "attention_mask": torch.ones((1, 3)),
        }


class FakeProcessor:
    transform = "keep_ratio"
    use_cv2_resize = True

    def __init__(self, size=448):
        self.size = size

    def __call__(self, images):
        return {
            "pixel_values": [
                torch.full(
                    (3, 28, 56 if image.width > image.height else 28),
                    image.getpixel((0, 0))[0] / 255,
                )
                for image in images
            ]
        }


@pytest.fixture
def model_and_preprocess(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.setattr(clipstral, "version", lambda package: f"test-{package}")

    def load_model(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return FakeModel(), {}

    def load_processor(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return FakeProcessor(kwargs.get("size", 448))

    def load_tokenizer(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return FakeTokenizer()

    monkeypatch.setattr(clipstral.AutoModel, "from_pretrained", load_model)
    monkeypatch.setattr(clipstral.AutoImageProcessor, "from_pretrained", load_processor)
    monkeypatch.setattr(clipstral.AutoTokenizer, "from_pretrained", load_tokenizer)
    model, preprocess, _ = create_model_and_transforms("clipstral")
    assert len(calls) == 4
    assert all(
        name == clipstral.MODEL_ID
        and options["revision"] == clipstral.REVISION
        and options["trust_remote_code"] is True
        for name, options in calls
    )
    return model, preprocess


def test_text_and_logits(model_and_preprocess):
    model, preprocess = model_and_preprocess
    features = model.encode_texts(["hello", "日本語の文章"], normalize=True)
    assert features.shape == (2, 1024)
    assert model.backend.mask.tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert torch.allclose(features.norm(dim=1), torch.ones(2))
    assert model.encode_texts("hello", normalize=False)[0, 0] == 2
    image = preprocess(Image.new("RGB", (4, 8), (255, 0, 0)))
    logits, transpose = model.get_logits(image, features)
    assert torch.allclose(
        logits, model.backend.logit_scale.exp() * 2**-0.5 * torch.ones(1, 2)
    )
    assert torch.equal(logits.T, transpose)
    model.output_dict = True
    assert set(model.forward(image, features)) == {
        "image_features",
        "text_features",
        "logit_scale",
    }
    model.logit_scale_mode = "cosine"
    assert torch.allclose(
        model.get_logits(image, features)[0], logits / model.backend.logit_scale.exp()
    )
    with pytest.raises(NotImplementedError, match="encode_texts"):
        model.encode_text(torch.ones(1, 3, dtype=torch.long))
    with pytest.raises(NotImplementedError, match="encode_texts"):
        get_tokenizer("clipstral")


def test_variable_images_and_native_video(model_and_preprocess):
    model, preprocess = model_and_preprocess
    images = [
        Image.new("RGB", (4, 8), (30, 0, 0)),
        Image.new("RGB", (8, 4), (90, 0, 0)),
    ]
    pixels = [preprocess(image) for image in images]
    assert pixels[0].shape != pixels[1].shape
    features = model.encode_image(pixels)
    assert features.shape == (2, 1024)
    assert features[0, 0] < features[1, 0]
    frames = [Image.new("RGB", (8, 4), (i, 0, 0)) for i in range(20)]
    assert model.encode_video(frames).shape == (1, 1024)
    assert model.backend.video.shape == (16, 3, 28, 56)
    observed = (model.backend.video[:, 0, 0, 0] * 255).round().int().tolist()
    assert observed == [0, 1, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19]
    with pytest.raises(ValueError, match="aspect"):
        model.encode_video(images)
    with pytest.raises(ValueError, match="fps"):
        model.encode_video(frames, fps=1)
    with pytest.raises(ValueError, match="max_frames"):
        model.encode_video(frames, max_frames=65)
    with pytest.raises(ValueError, match="empty"):
        model.encode_video([])
    with pytest.raises(ValueError, match="1024"):
        model.encode_image(pixels, truncate_dim=512)
    with pytest.raises(ValueError, match="grid"):
        model.encode_image(torch.zeros(3, 29, 28))
    with pytest.raises(NotImplementedError):
        model.encode_multimodal({"text": "a", "image": images[0]})
    with pytest.raises(TypeError, match="frames"):
        model.encode_video([*frames, object()])
    with pytest.raises(ValueError, match="FP16"):
        model.half()
    with pytest.raises(ValueError, match="1024"):
        model.forward(text=torch.zeros(1024))


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"max_frames": True}, TypeError, "max_frames"),
        ({"max_frames": 0}, ValueError, "max_frames"),
        ({"max_frames": 65}, ValueError, "max_frames"),
        ({"fps": True}, TypeError, "fps"),
        ({"fps": 0}, ValueError, "fps"),
        ({"fps": float("inf")}, ValueError, "fps"),
        ({"fps": 1}, ValueError, "decoded frames"),
    ],
)
def test_video_sampling_rejects_invalid_settings(
    model_and_preprocess, kwargs, error, message
):
    model, _ = model_and_preprocess
    with pytest.raises(error, match=message):
        model.encode_video([Image.new("RGB", (4, 4))], **kwargs)


def test_video_frame_paths_preserve_order(model_and_preprocess, tmp_path):
    model, _ = model_and_preprocess
    paths = []
    for i in range(5):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (4, 4), (i * 20, 0, 0)).save(path)
        paths.append(path)
    model.encode_video(paths, max_frames=3)
    observed = (model.backend.video[:, 0, 0, 0] * 255).round().int().tolist()
    assert observed == [0, 40, 80]


def test_image_and_native_video_indexes(model_and_preprocess, tmp_path, monkeypatch):
    model, preprocess = model_and_preprocess
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.new("RGB", (8, 4), (200, 0, 0)).save(image_dir / "a.png")
    Image.new("RGB", (4, 8), (20, 0, 0)).save(image_dir / "b.png")
    image_index = tmp_path / "image-index"
    assert (
        build_or_update_image_index(model, preprocess, image_dir, image_index).added
        == 2
    )
    assert len(search_images(model, image_index, "hello")) == 2

    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    (video_dir / "a.mp4").write_bytes(b"fake")
    sampled = []

    def file_frames(path: Path, fps: float | None):
        sampled.append(fps)
        return iter(Image.new("RGB", (8, 4), (i, 0, 0)) for i in range(20))

    monkeypatch.setattr(clipstral, "_file_frames", file_frames)
    video_index = tmp_path / "video-index"
    result = build_or_update_native_video_index(
        model, video_dir, video_index, fps=2, max_frames=16
    )
    assert result.added_videos == 1
    assert sampled == [2, 2]
    assert len(search_native_video(model, video_index, "hello")) == 1
    with pytest.raises(VideoIndexCompatibilityError):
        build_or_update_native_video_index(
            model, video_dir, video_index, fps=3, max_frames=16
        )
    other = get_default_registry().resolve("siglip2-base").embedding_space_metadata
    assert model.embedding_space_metadata != other
    monkeypatch.setattr(model.inference_backend, "embedding_space_metadata", other)
    with pytest.raises(ImageIndexCompatibilityError):
        search_images(model, image_index, "hello")


def test_missing_optional_dependency_is_explicit(monkeypatch):
    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("cv2 missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(RuntimeError, match=r"openvlclip\[clipstral\]"):
        create_model_and_transforms("clipstral")


def test_actual_pyav_file_sampling(model_and_preprocess, tmp_path):
    av = pytest.importorskip("av")
    model, _ = model_and_preprocess
    path = tmp_path / "clip.mp4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(8):
            image = Image.new("RGB", (32, 32), (i * 25, 0, 0))
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    model.encode_video(path, fps=2, max_frames=3)
    sampled = model.backend.video[:, 0, 0, 0]
    assert len(sampled) == 3
    assert bool(torch.all(sampled[1:] > sampled[:-1]))
    model.encode_video(path, max_frames=4)
    assert model.backend.video.shape[0] == 4
