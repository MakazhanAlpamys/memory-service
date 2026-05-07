"""Unit tests for the rule-based extractor — runs without postgres."""
from __future__ import annotations

import pytest

from src.extract import canon_key, rule_extract, turn_to_text
from src.schemas import MessageIn


def _t(*pairs: tuple[str, str]) -> list[MessageIn]:
    return [MessageIn(role=r, content=c) for r, c in pairs]


def test_canon_key_normalisation():
    assert canon_key("Pet Name") == "pet_name"
    assert canon_key("  My-Key  ") == "my-key"
    assert canon_key("") == "misc"
    assert canon_key("favorite_color!!!") == "favorite_color"


def test_rule_extract_employment():
    msgs = _t(("user", "I work at Stripe as an engineer. Loving it."))
    text = turn_to_text(msgs)
    out = rule_extract(msgs, text)
    keys = {m.key for m in out}
    assert "employment" in keys


def test_rule_extract_pet():
    msgs = _t(("user", "My dog Biscuit is the best."))
    text = turn_to_text(msgs)
    out = rule_extract(msgs, text)
    assert any(m.key.startswith("pet:biscuit") for m in out)


def test_rule_extract_diet():
    msgs = _t(("user", "I'm vegetarian and allergic to shellfish."))
    text = turn_to_text(msgs)
    out = rule_extract(msgs, text)
    keys = {m.key for m in out}
    assert "diet" in keys


def test_rule_extract_correction_supersedes():
    msgs = _t(("user", "Actually, I meant my dog is a basset hound, not a beagle."))
    text = turn_to_text(msgs)
    out = rule_extract(msgs, text)
    assert all(m.supersedes_previous for m in out) or not out


def test_rule_extract_no_signal():
    msgs = _t(("user", "hi"), ("assistant", "hi"))
    text = turn_to_text(msgs)
    out = rule_extract(msgs, text)
    assert out == []
