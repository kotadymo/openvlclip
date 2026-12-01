"""Check that a built wheel contains only the intended Python package."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from readme_validation import (
    read_project_config,
    validate_distribution_metadata,
    validate_readme,
)

REQUIRED_MODULES = {
    "openvlclip/__init__.py",
    "openvlclip/_dimensions.py",
    "openvlclip/_search_common.py",
    "openvlclip/backends/__init__.py",
    "openvlclip/backends/base.py",
    "openvlclip/backends/dinov2_dinotxt.py",
    "openvlclip/backends/dinotxt_tokenizer.py",
    "openvlclip/backends/embeddinggemma2.py",
    "openvlclip/backends/granite_vision.py",
    "openvlclip/backends/mistral_multimodal_embed.py",
    "openvlclip/backends/qwen3_vl_embedding.py",
    "openvlclip/backends/siglip2.py",
    "openvlclip/batching.py",
    "openvlclip/capabilities.py",
    "openvlclip/constants.py",
    "openvlclip/embedding_space.py",
    "openvlclip/factory.py",
    "openvlclip/image_search.py",
    "openvlclip/index_storage.py",
    "openvlclip/model.py",
    "openvlclip/registry.py",
    "openvlclip/tokenizer.py",
    "openvlclip/transforms.py",
    "openvlclip/video_search.py",
}
WEIGHT_SUFFIXES = {".bin", ".ckpt", ".onnx", ".pt", ".pth", ".safetensors"}
MAX_WHEEL_FILE_SIZE = 50_000_000


def verify_wheel(wheel_path: Path, expected_version: str | None = None) -> None:
    if not wheel_path.is_file() or wheel_path.suffix != ".whl":
        raise ValueError(f"Not a wheel file: {wheel_path}")

    project_root = Path(__file__).resolve().parents[1]
    project = read_project_config(project_root / "pyproject.toml")
    if expected_version is None:
        project_version = project.get("version")
        if not isinstance(project_version, str) or not project_version:
            raise ValueError("Project pyproject.toml does not declare a version.")
        expected_version = project_version
    readme_path = project_root / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    validate_readme(readme, readme_path, "README.md", expected_version)

    with zipfile.ZipFile(wheel_path) as archive:
        entries = archive.infolist()
        names = {entry.filename for entry in entries}
        missing_modules = REQUIRED_MODULES.difference(names)
        if missing_modules:
            raise ValueError(
                f"Wheel is missing package modules: {sorted(missing_modules)}"
            )

        package_entries = {
            name
            for name in names
            if name.startswith("openvlclip/") or ".dist-info/" in name
        }
        unexpected = names.difference(package_entries)
        if unexpected:
            raise ValueError(f"Wheel contains unexpected paths: {sorted(unexpected)}")

        weight_files = [
            name for name in names if Path(name).suffix.lower() in WEIGHT_SUFFIXES
        ]
        if weight_files:
            raise ValueError(
                f"Wheel must not contain model or checkpoint files: {weight_files}"
            )

        oversized = [
            (entry.filename, entry.file_size)
            for entry in entries
            if entry.file_size > MAX_WHEEL_FILE_SIZE
        ]
        if oversized:
            raise ValueError(f"Wheel contains unexpectedly large files: {oversized}")

        metadata_files = [
            name for name in names if name.endswith(".dist-info/METADATA")
        ]
        wheel_files = [name for name in names if name.endswith(".dist-info/WHEEL")]
        if len(metadata_files) != 1 or len(wheel_files) != 1:
            raise ValueError("Wheel must contain one METADATA and one WHEEL file.")
        license_files = [
            name for name in names if name.endswith(".dist-info/licenses/LICENSE")
        ]
        if len(license_files) != 1:
            raise ValueError("Wheel must contain the project LICENSE file.")

        metadata = (
            archive.read(metadata_files[0])
            .decode("utf-8")
            .replace(
                "\r\n",
                "\n",
            )
        )
        validate_distribution_metadata(
            metadata,
            expected_version,
            project,
            readme,
            "wheel",
            readme_path,
        )
        if "Name: openvlclip\n" not in metadata:
            raise ValueError("Wheel metadata has an unexpected distribution name.")
        if f"Version: {expected_version}\n" not in metadata:
            raise ValueError("Wheel metadata has an unexpected version.")
        if "Author: kotadymo\n" not in metadata:
            raise ValueError("Wheel metadata has an unexpected author.")
        if any(line.startswith("Author-email:") for line in metadata.splitlines()):
            raise ValueError("Wheel metadata must not contain an author email.")
        if "License-Expression: Apache-2.0\n" not in metadata:
            raise ValueError("Wheel metadata has an unexpected license expression.")
        expected_license = (
            (Path(__file__).resolve().parents[1] / "LICENSE")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        )
        packaged_license = archive.read(license_files[0]).replace(b"\r\n", b"\n")
        if packaged_license != expected_license:
            raise ValueError("Wheel LICENSE does not match the project LICENSE.")

    print(f"Verified wheel contents: {wheel_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--expected-version")
    args = parser.parse_args()
    try:
        verify_wheel(args.wheel, expected_version=args.expected_version)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"Wheel verification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
