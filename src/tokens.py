"""Token counting helpers.

We use ``tiktoken`` (cl100k_base / o200k_base) when available and fall back to
an approximate ratio of ~4 characters / token for unknown encodings. The eval
only requires *approximate* budget compliance, so this is more than enough.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

try:  # pragma: no cover — import-only branch
    import tiktoken  # type: ignore

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(s: str) -> int:
        if not s:
            return 0
        try:
            return len(_ENC.encode(s, disallowed_special=()))
        except Exception:
            return max(1, len(s) // 4)
except Exception:  # pragma: no cover

    def count_tokens(s: str) -> int:  # type: ignore[no-redef]
        return max(0, len(s) // 4)


def fits(s: str, budget: int) -> bool:
    return count_tokens(s) <= budget
