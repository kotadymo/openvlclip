"""Opt-in CPU FP32 comparison with the independently loaded official encoder."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from openvlclip import create_model_and_transforms
from openvlclip.backends.granite_vision import (
    DIMENSIONS,
    MODEL_ID,
    MODEL_NAME,
    REVISION,
    maxsim,
)
from openvlclip.image_search import build_or_update_image_index, search_images

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("OPENVLCLIP_GRANITE_PARITY") != "1",
        reason="Set OPENVLCLIP_GRANITE_PARITY=1 to download and load two Granite models.",
    ),
]


def test_cpu_fp32_official_parity(tmp_path):
    from sentence_transformers import MultiVectorEncoder

    tolerance = 1e-5
    print(f"revision={REVISION}; atol={tolerance}; rtol={tolerance}", flush=True)
    official = (
        MultiVectorEncoder(
            MODEL_ID,
            revision=REVISION,
            trust_remote_code=True,
            device="cpu",
            model_kwargs={"dtype": torch.float32},
        )
        .to(dtype=torch.float32)
        .eval()
    )
    model, preprocess, _ = create_model_and_transforms(
        MODEL_NAME, device="cpu", precision="fp32", logit_scale_mode="cosine"
    )
    queries = ["営業報告書の売上高", "What is the annual revenue?"]
    documents = [
        "売上高は前年比で増加しました。",
        "Annual revenue increased this year.",
    ]
    pages = [
        Image.new("RGB", (192, 320), "white"),
        Image.new("RGB", (320, 192), "white"),
    ]
    for i, page in enumerate(pages):
        ImageDraw.Draw(page).text((12, 12), f"Revenue report {i}", fill="black")

    def compare(name, actual, expected):
        assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
        error = (actual - expected).abs().max().item()
        print(f"{name}: max_abs_error={error:.9g}", flush=True)
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)

    for label, inputs, task in (
        ("query", queries, "query"),
        ("page", pages, "document"),
    ):
        reference_features = official.preprocess(inputs, task=task)
        wrapper_inputs = (
            [preprocess(page) for page in inputs] if label == "page" else inputs
        )
        wrapper_features = model.backend.preprocess(wrapper_inputs, task=task)
        assert reference_features.keys() == wrapper_features.keys()
        for key, reference in reference_features.items():
            observed = wrapper_features[key]
            if isinstance(reference, torch.Tensor):
                assert observed.dtype == reference.dtype
                compare(
                    f"{label}_preprocess_{key}", observed.float(), reference.float()
                )
            else:
                assert observed == reference

    query_raw = official.encode_query(
        queries, output_value=None, show_progress_bar=False
    )
    document_raw = official.encode_document(
        documents, output_value=None, show_progress_bar=False
    )
    page_raw = official.encode_document(
        pages, output_value=None, show_progress_bar=False
    )
    for label, inputs, raw, encode in (
        ("query", queries, query_raw, model.encode_texts),
        ("document", documents, document_raw, model.encode_document_texts),
        ("page", [preprocess(page) for page in pages], page_raw, model.encode_image),
    ):
        expected = torch.stack([entry["sentence_embedding"] for entry in raw])
        for dim in DIMENSIONS:
            target = expected if dim == 768 else F.normalize(expected[:, :dim], dim=-1)
            actual = encode(inputs, truncate_dim=dim)
            compare(f"{label}_{dim}", actual, target)
            compare(f"{label}_{dim}_norm", actual.norm(dim=-1), torch.ones(len(inputs)))

    for label, inputs, raw, encoder in (
        ("query", queries, query_raw, model.encode_query_multivectors),
        ("document", documents, document_raw, model.encode_document_multivectors),
        ("page", pages, page_raw, model.encode_document_multivectors),
    ):
        observed_raw = model._encode(inputs, query=label == "query")
        observed = encoder(inputs)
        for i, (actual, own, reference) in enumerate(zip(observed, observed_raw, raw)):
            compare(
                f"{label}_{i}_mask",
                own["attention_mask"].float(),
                reference["attention_mask"].float(),
            )
            expected = reference["token_embeddings"][reference["attention_mask"].bool()]
            compare(f"{label}_{i}_tokens", actual, expected)

    reference_queries = [
        entry["token_embeddings"][entry["attention_mask"].bool()] for entry in query_raw
    ]
    reference_pages = [
        entry["token_embeddings"][entry["attention_mask"].bool()] for entry in page_raw
    ]
    compare(
        "maxsim",
        maxsim(
            model.encode_query_multivectors(queries),
            model.encode_document_multivectors(pages),
        ),
        official.similarity(reference_queries, reference_pages),
    )
    image_dir = tmp_path / "pages"
    image_dir.mkdir()
    for i, page in enumerate(pages):
        page.save(image_dir / f"{i}.png")
    index = tmp_path / "index"
    assert build_or_update_image_index(model, preprocess, image_dir, index).added == 2
    results = search_images(model, index, queries[0])
    assert len(results) == 2
    expected_scores = F.normalize(
        torch.stack([entry["sentence_embedding"] for entry in page_raw]), dim=-1
    ) @ F.normalize(query_raw[0]["sentence_embedding"], dim=-1)
    for result in results:
        page_index = int(result.path.stem)
        compare(
            f"image_search_{page_index}",
            torch.tensor(result.score),
            expected_scores[page_index],
        )
    print("image_index_search=PASS", flush=True)
