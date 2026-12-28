"""Small readings of a catalogue entry shared by the steps of the model."""
from __future__ import annotations


def food_group_of(ingredient: dict | None) -> str:
    return ((ingredient or {}).get("food_group") or "").strip() or "other"
