"""What an ingredient takes from its parent food (`extends`).

Knowledge links the shapes and varieties of one food to it: spaghetti extends pasta and stores its
name, its density and its portion. Everything it does not store comes from the parent: how it is
eaten and served, its raw profile, its cooking. Knowledge allows one level only, so a parent never
depends on another food.

Names are the food's own, and so is the density: a cup of macaroni and a cup of spaghetti do not
weigh the same.
"""
from __future__ import annotations

import math
from typing import Any, TypeVar

Value = TypeVar("Value")

_INHERITED_FIELDS = (
    "can_eat_raw", "can_eat_cooked", "typical_state", "serving_unit_types", "display_unit",
    "serving_mode", "absorption_factors",
)
_COUNTED_BY_UNIT = "item"


def parent_of(ingredient: dict | None) -> str:
    """The id of the food this one extends, or "" when it extends none."""
    return (ingredient or {}).get("extends") or ""


def _names_its_unit(ingredient: dict) -> bool:
    return any(entry.get("unit_label") for entry in (ingredient.get("names") or {}).values())


def _states(child: dict, parent: dict) -> dict[str, dict]:
    """The child's states, with the parent's portions when it gives none at all.

    A child with one portion keeps only its own: 134 g of raw macaroni next to the 116 g of cooked
    pasta would make it lose weight in the water.
    """
    own, inherited = child.get("states") or {}, parent.get("states") or {}
    if any((meta or {}).get("portion_g") is not None for meta in own.values()):
        return own
    portions = {
        state: {"portion_g": meta["portion_g"]}
        for state, meta in inherited.items()
        if (meta or {}).get("portion_g") is not None
    }
    return {
        state: {**portions.get(state, {}), **{k: v for k, v in (own.get(state) or {}).items() if v is not None}}
        for state in (*own, *(state for state in portions if state not in own))
    }


def with_inherited_fields(ingredients: dict[str, dict]) -> dict[str, dict]:
    """The catalogue, where a food carries the fields it leaves to its parent."""
    resolved: dict[str, dict] = {}
    for ingredient_id, child in ingredients.items():
        parent = ingredients.get(parent_of(child))
        if parent is None:
            resolved[ingredient_id] = child
            continue
        fields: dict[str, Any] = {
            field: parent[field] for field in _INHERITED_FIELDS if parent.get(field) is not None
        }
        if fields.get("serving_mode") == _COUNTED_BY_UNIT and not _names_its_unit(child):
            del fields["serving_mode"]
        own = {field: value for field, value in child.items() if value is not None}
        resolved[ingredient_id] = {**fields, **own, "states": _states(child, parent)}
    return resolved


def _has_energy(profile: dict | None) -> bool:
    energy = (profile or {}).get("energy_kcal")
    return energy is not None and not math.isnan(energy)


def with_inherited_profiles(profiles: dict[str, dict], ingredients: dict[str, dict]) -> dict[str, dict]:
    """The raw profiles, where a food without one of its own has its parent's.

    A profile without energy answers nothing, so it does not replace the parent's.
    """
    inherited = {
        ingredient_id: profiles[parent_of(ingredient)]
        for ingredient_id, ingredient in ingredients.items()
        if parent_of(ingredient) in profiles and not _has_energy(profiles.get(ingredient_id))
    }
    return {**profiles, **inherited}


def with_inherited_methods(
    by_ingredient: dict[str, dict[str, Value]], ingredients: dict[str, dict], link: str = "extends",
) -> dict[str, dict[str, Value]]:
    """Values per cooking method, where a food takes those it has not from the food it is linked to."""
    result = dict(by_ingredient)
    for ingredient_id, ingredient in ingredients.items():
        inherited = by_ingredient.get(ingredient.get(link) or "")
        if inherited:
            result[ingredient_id] = {**inherited, **by_ingredient.get(ingredient_id, {})}
    return result
