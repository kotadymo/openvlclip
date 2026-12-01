from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from openvlclip.image_search import _load_index, _save_index
from openvlclip.index_storage import (
    IndexArchiveError,
    _open_numpy_archive,
    _save_numpy_archive_atomic,
)
from openvlclip.video_search import (
    _load_native_video_index,
    _load_video_index,
    _save_native_video_index,
    _save_video_index,
)


@pytest.mark.parametrize(
    ("name", "loader", "saver", "space_id"),
    [
        (
            "index.npz",
            _load_index,
            lambda path, index: _save_index(path, index, "fp32"),
            "805d1ca348939bcf41414e4d225ab7c17bb13b67d8e52c86110e2941793f3888",
        ),
        (
            "video-index.npz",
            _load_video_index,
            lambda path, index: _save_video_index(path, index, "fp32"),
            "b4de19fd582b0529ca63572325f542704e48c6ac19e10bcc35ecae5fcdbe6a66",
        ),
        (
            "native-video-index.npz",
            _load_native_video_index,
            _save_native_video_index,
            "d473dc70f5dd2e3d3c1ed85f363e90d97603d873fdb54db373ff77fa76bf8fd9",
        ),
    ],
)
def test_v090_indexes_preserve_metadata_and_vectors(
    tmp_path: Path, name: str, loader, saver, space_id: str
) -> None:
    # These synthetic archives were written by the released v0.9.0 implementation.
    fixtures = Path(__file__).parent / "fixtures" / "v0.9.0_indexes"
    index = loader(fixtures)
    assert index.embedding_space.embedding_space_id == space_id
    saver(tmp_path, index)
    with (
        _open_numpy_archive(fixtures / name, expected_arrays=frozenset({"embeddings"})) as old,
        _open_numpy_archive(tmp_path / name, expected_arrays=frozenset({"embeddings"})) as new,
    ):
        assert old[0] == new[0]
        np.testing.assert_array_equal(old[1]["embeddings"], new[1]["embeddings"])


def test_numpy_archive_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "index.npz"
    embeddings = np.arange(12, dtype=np.float32).reshape(3, 4)
    _save_numpy_archive_atomic(
        path,
        {"kind": "test", "format_version": 1},
        {"embeddings": embeddings},
    )

    with _open_numpy_archive(path, expected_arrays=frozenset({"embeddings"})) as (
        metadata,
        archive,
    ):
        assert metadata == {"kind": "test", "format_version": 1}
        np.testing.assert_array_equal(archive["embeddings"], embeddings)


def test_rejects_npy_header_with_unbacked_huge_shape_before_loading(tmp_path: Path) -> None:
    path = tmp_path / "malformed.npz"
    metadata_buffer = io.BytesIO()
    np.save(
        metadata_buffer,
        np.frombuffer(b"{}", dtype=np.uint8),
        allow_pickle=False,
    )

    malicious_array = io.BytesIO()
    header = repr(
        {
            "descr": np.dtype(np.float32).str,
            "fortran_order": False,
            "shape": (1_000_000_000,),
        }
    ).encode("latin1")
    padding = 64 - ((10 + len(header) + 1) % 64)
    header += b" " * (padding - 1) + b"\n"
    malicious_array.write(b"\x93NUMPY\x01\x00")
    malicious_array.write(len(header).to_bytes(2, "little"))
    malicious_array.write(header)
    with zipfile.ZipFile(path, mode="w") as archive:
        archive.writestr("metadata.npy", metadata_buffer.getvalue())
        archive.writestr("embeddings.npy", malicious_array.getvalue())

    with (
        pytest.raises(IndexArchiveError, match="payload size does not match"),
        _open_numpy_archive(path, expected_arrays=frozenset({"embeddings"})),
    ):
        pytest.fail("The invalid archive should be rejected before opening.")


def test_rejects_archive_above_configured_file_size_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "index.npz"
    _save_numpy_archive_atomic(
        path,
        {"kind": "test"},
        {"embeddings": np.ones((1, 2), dtype=np.float32)},
    )
    monkeypatch.setattr("openvlclip.index_storage._MAX_ARCHIVE_BYTES", 1)

    with (
        pytest.raises(IndexArchiveError, match="size limit"),
        _open_numpy_archive(path, expected_arrays=frozenset({"embeddings"})),
    ):
        pytest.fail("The oversized archive should be rejected.")
