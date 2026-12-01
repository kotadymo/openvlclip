# GitHub Copilot Instructions — OpenVLCLIP

## Current feature focus (v0.10.0 — IBM Granite Embedding Vision R2)

**For v0.10.0 work, first read [docs/v0.10.0-spec.md](../docs/v0.10.0-spec.md).** OpenVLCLIP v0.9.1 is the latest released baseline. The v0.9.0 Clipstral, v0.8.1 and earlier sections below are historical instructions and must NOT override v0.10.0 scope.

- Add one IBM `ibm-granite/granite-embedding-748m-vision-r2` model with official `sentence_transformers.MultiVectorEncoder` (not `SentenceTransformer`); preserve the eleven existing models and current image/video index formats.
- **Before implementation, verify and pin the full Hugging Face commit SHA using the primary HF API.** The specification does not claim a verified SHA as of planning. Never use floating `main` as the pinned implementation or silently enable remote code during module import or list_models().
- Single-vector: 768-dimensional normalized CLS with supported MRL 512/384/256/128. Keep query (`encode_query`), document text and page images (`encode_document`) as distinct official pathways. Preserve official variable-resolution page preprocessing.
- Multi-vector: token-level variable-length 128-dimensional tensors with attention-mask filtering; official MaxSim scoring. Never mix multi-vectors into the existing dense `.npz` image index. Persistent multi-vector index and PDF decoding are outside v0.10.0 scope.
- Keep heavy dependencies behind an optional extra, narrow deterministic mock tests in regular CI and one opt-in real-checkpoint CPU FP32 parity pass for query/document/page, MRL, token embeddings and MaxSim. Record PASS/FAIL/BLOCKED; no release-ready claim or version bump while mandatory real-weight validation is blocked.
- Do not add DINOv3, Qwen 8B, FAISS/ANN, unrelated search refactoring, GPU sweeps or new CI matrices. Preserve all v0.9.1 public interfaces and EmbeddingSpace identities; document any necessary minimal compatibility adaptations.
- **This user request authorizes v0.10.0 specification creation and push only.** Implementation, PR merge, version bump, v* tag, GitHub Release and PyPI publication remain unauthorized until separately instructed. A release tag triggers production PyPI workflows; the human GitHub Environment reviewer must approve manually, never by an automated agent.
- Report progress and blockers in Japanese.

## Repository identity and source of truth

This project is **openvlclip** (Python import: `openvlclip`), not the older `openclip-gemma` project. Preserve the OpenCLIP-inspired multi-backend API and existing released behavior. Before any v0.8.0 work, read **`docs/v0.8.0-copilot-handoff.md`** and **`docs/v0.8.0-scope.md`**. Use the current source code as the authority on what is already implemented; do not reimplement merged work. Consult `docs/openclip-compatibility-v0.3.0.md` and `docs/compatibility-spec-v0.1.0.md` for baseline historical behavior, resolving any discrepancies in favor of currently documented released contracts unless explicitly directed otherwise.

## v0.8.0 guardrails

- In scope: validate three already-registered SigLIP 2 FixRes checkpoints, finish optional PE-Core T/S integration, validate measured NumPy exact top-k search improvement, prepare documentation and package release.
- OUT of scope: DINOv3 and DINOv3+dino.txt, FAISS/ANN, new model families, training, fine-tuning, new CLI/UI, unrelated refactors.
- Existing model/image/video APIs, scoring/ranking/tie ordering, checkpoint identity, EmbeddingSpace validation, and index on-disk formats must remain compatible.
- Preserve pinned Hugging Face commit revisions and load weights only on explicit request; never redistribute model weights or licenses as if they were part of the package.
- Keep PE-Core's `open-clip-torch` optional; importing `openvlclip` or listing models must not require it.
- Validate the **actual** preprocessing pipeline before fixing PE-Core preprocessing identity. Do not claim real-weight numerical parity from mocked tests. Clearly distinguish PE-Core's OpenCLIP-converted checkpoint from the independently packaged Meta originals.
- Python support: respect `pyproject.toml`; FP32 numerical reference, BF16 only when measured.

## Fast development workflow

1. Inspect code and git state, then list only truly unfinished requirements from the handoff.
2. Implement minimal changes with focused commits; avoid unrelated formatting, generated files and new abstractions.
3. Run narrow, deterministic unit/regression checks for changed modules, plus only essential lint/build/smoke checks. Do **not** run full matrices, heavyweight downloads or all-model integration in normal CI.
4. Real-checkpoint comparisons are manual/opt-in release gates; if hardware or network is unavailable, write the exact command and an honest BLOCKED status. Never fabricate parity or performance numbers and never declare the release ready until required checks have actually passed.
5. Benchmark search against previous implementation using representative sizes, tie cases and end-to-end and top-k-only latency; report hardware/software conditions and whether any improvement is real.
6. Report progress and results in Japanese, with changed files, tests executed, pending blockers, and evidence.
7. Do not publish PyPI, create a release or version tag without explicit user authorization. Normal feature commits/PRs and merges are permitted only when explicitly requested for that task.

See `docs/v0.8.0-copilot-handoff.md` for prioritized actions and acceptance criteria.
