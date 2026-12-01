"""Shared search conventions independent of the indexed media type."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping


def _path_key(path: str) -> str:
    return os.path.normcase(path.replace("/", os.sep))


def _policy_json(policy: Mapping[str, object]) -> str:
    return json.dumps(
        policy,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
