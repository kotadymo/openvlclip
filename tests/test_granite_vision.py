from __future__ import annotations

import builtins
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from openvlclip import create_model_and_transforms, get_tokenizer
from openvlclip.backends import granite_vision as granite
from openvlclip.image_search import (
    ImageIndexCompatibilityError,
    build_or_update_image_index,
    search_images,
)


class FakeEncoder(nn.Module):
    def __init__(self, model_id, **kwargs):
        super().__init__()
        self.anchor = nn.Parameter(torch.ones(()))
        self.loaded = model_id, kwargs
        self.calls = []

    def encode_query(self, inputs, **kwargs):
        self.calls.append(("query", inputs, kwargs))
        return self.outputs(inputs, 1)

    def encode_document(self, inputs, **kwargs):
        self.calls.append(("document", inputs, kwargs))
        return self.outputs(inputs, 2)

    def outputs(self, inputs, role):
        results = []
        for i, value in enumerate(inputs):
            dense = torch.arange(1, 769, dtype=torch.float32)
            dense[0] = role + i
            tokens = torch.zeros((4, 128))
            tokens[:, 0] = torch.tensor([role, i + 1, 99, 99])
            mask = torch.tensor([1, 1, 0, 0])
            results.append(
                {
                    "sentence_embedding": F.normalize(dense, dim=0),
                    "token_embeddings": tokens,
                    "attention_mask": mask,
                }
            )
        return results


@pytest.fixture
def model_and_preprocess(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(MultiVectorEncoder=FakeEncoder),
    )
    model, preprocess, _ = create_model_and_transforms(
        "granite-vision-r2", logit_scale_mode="cosine"
    )
    model_id, options = model.backend.loaded
    assert model_id == granite.MODEL_ID
    assert options["revision"] == granite.REVISION
    assert options["trust_remote_code"] is True
    return model, preprocess


def test_routes_mrl_masks_and_maxsim(model_and_preprocess):
    model, preprocess = model_and_preprocess
    texts = ["日本語", "English longer query"]
    query = model.encode_texts(texts)
    document = model.encode_document_texts(texts)
    assert query.shape == document.shape == (2, 768)
    assert not torch.equal(query, document)
    assert model.backend.calls[0][0] == "query"
    assert model.backend.calls[1][0] == "document"
    assert all(call[2]["output_value"] is None for call in model.backend.calls)
    for dim in granite.DIMENSIONS:
        actual = model.encode_texts(texts, truncate_dim=dim)
        expected = query if dim == 768 else F.normalize(query[:, :dim], dim=-1)
        assert torch.allclose(actual, expected)
        assert torch.allclose(actual.norm(dim=-1), torch.ones(2))
    images = [
        preprocess(Image.new("RGB", (10, 20))),
        preprocess(Image.new("RGB", (20, 10))),
    ]
    assert model.encode_image(images).shape == (2, 768)
    assert [image.size for image in model.backend.calls[-1][1]] == [(10, 20), (20, 10)]
    q = model.encode_query_multivectors(texts)
    d = model.encode_document_multivectors(images)
    assert [x.shape for x in q] == [(2, 128), (2, 128)]
    assert torch.equal(granite.maxsim(q, d), torch.tensor([[4.0, 4.0], [6.0, 6.0]]))
    logits, transpose = model.get_logits(images, query)
    assert logits.shape == (2, 2)
    assert torch.equal(logits.T, transpose)


def test_invalid_inputs(model_and_preprocess):
    model, _ = model_and_preprocess
    with pytest.raises(ValueError):
        model.encode_texts([""])
    with pytest.raises(TypeError):
        model.encode_texts([1])
    with pytest.raises(ValueError):
        model.encode_texts("hello", truncate_dim=300)
    with pytest.raises(TypeError):
        model.encode_document_multivectors(["text", Image.new("RGB", (4, 4))])
    with pytest.raises(ValueError):
        granite.maxsim([torch.full((1, 128), float("nan"))], [torch.ones(1, 128)])
    with pytest.raises(NotImplementedError, match="encode_texts"):
        model.encode_text(torch.ones(1, 2, dtype=torch.long))
    with pytest.raises(NotImplementedError, match="encode_texts"):
        get_tokenizer(granite.MODEL_NAME)
    with pytest.raises(ValueError, match="FP16"):
        model.half()
    model.backend.outputs = lambda inputs, role: [
        {
            "sentence_embedding": torch.ones(768),
            "token_embeddings": torch.ones(2, 128),
            "attention_mask": torch.tensor([0, 0]),
        }
    ]
    with pytest.raises(RuntimeError, match="no valid tokens"):
        model.encode_query_multivectors("query")


def test_image_index_and_space(model_and_preprocess, tmp_path):
    model, preprocess = model_and_preprocess
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (10, 20)).save(images / "a.png")
    Image.new("RGB", (20, 10)).save(images / "b.png")
    index = tmp_path / "index"
    assert (
        build_or_update_image_index(
            model, preprocess, images, index, embedding_dim=512
        ).added
        == 2
    )
    assert len(search_images(model, index, "日本語")) == 2
    with pytest.raises(ImageIndexCompatibilityError):
        build_or_update_image_index(model, preprocess, images, index, embedding_dim=384)


def test_optional_dependency_error(monkeypatch):
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(RuntimeError, match="granitevision"):
        create_model_and_transforms(granite.MODEL_NAME, logit_scale_mode="cosine")


def test_listing_does_not_import_optional_dependency():
    code = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.startswith("sentence_transformers"):
        raise AssertionError("optional dependency imported during discovery")
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from openvlclip import list_models, list_pretrained
assert len(list_models()) == 12
assert ("granite-embedding-748m-vision-r2", "official") in list_pretrained()
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_requires_cosine_mode():
    with pytest.raises(ValueError, match="cosine"):
        create_model_and_transforms(granite.MODEL_NAME)
