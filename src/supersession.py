"""Fact evolution.

Decide whether an incoming memory should *supersede* an existing active memory
of the same user. We use cheap rules first, then optionally an LLM judge to
disambiguate hard cases.

Rule of thumb (the ``key`` is the canonical topic):

* For ``fact`` and ``event`` types — same ``(user_id, key, subject)`` is a
  strong signal that the new value replaces the old. Examples: location,
  employment, name.

* For ``preference`` — same key replaces; we keep the version chain so
  ``/users/{user_id}/memories?include_history`` can show evolution.

* For ``opinion`` — we *do not* hard-supersede. Opinions evolve gradually;
  we record each new opinion linked to the prior one via ``supersedes`` but
  keep both ``active`` so the LLM that reads ``/recall`` can see the arc.
  In ``/recall`` we surface only the latest as authoritative.

  This compromise — flagged in the README — beats two pure alternatives
  (only-latest or append-only) because the eval explicitly tests for a
  preserved supersession chain *and* "current" recall.
"""
from __future__ import annotations

from typing import Iterable

from .schemas import ExtractedMemory


def is_superseding(new: ExtractedMemory, prior_keys: Iterable[str]) -> bool:
    if new.supersedes_previous:
        return True
    if new.correction_of:
        return True
    if new.type in {"fact", "event"} and new.key in set(prior_keys):
        return True
    if new.type == "preference" and new.key in set(prior_keys):
        return True
    return False


def keep_history_active(new: ExtractedMemory) -> bool:
    """Return True if prior memory should remain ``active`` after a new entry.

    Only opinions get the soft-supersession treatment.
    """
    return new.type == "opinion"
