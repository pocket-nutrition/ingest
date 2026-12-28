"""Shared utilities for the pocket-nutrition-ingest pipeline."""
from __future__ import annotations

import math
import re
import unicodedata

from pipeline.cooking import NEAREST_METHODS

_FR_LIGATURES = str.maketrans({"œ": "oe", "æ": "ae", "Œ": "OE", "Æ": "AE"})
# Every apostrophe reads as the straight one, so "d’orge" and "d'orge" give the same slug:
# the catalogue writes French with ’, the iPhone keyboard types ’ and most Android keyboards type '.
# Without this, ’ was dropped by the ASCII step ("dorge") while ' split the word ("d_orge").
# Mirrored in Slugify.kt.
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201b": "'", "\u02bc": "'", "\u2032": "'"})
_NON_WORD = re.compile(r"[^\w]+")

def _missing(v: float | None) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def impute_water_g(
    protein_g: float | None,
    fat_g: float | None,
    carbohydrates_g: float | None,
    fiber_g: float | None = None,
) -> float | None:
    if any(_missing(v) for v in (protein_g, fat_g, carbohydrates_g)):
        return None
    fiber = fiber_g if not _missing(fiber_g) else 0.0
    dry_matter = protein_g + fat_g + carbohydrates_g + fiber  # type: ignore[operator]
    return max(0.0, min(100.0, 100.0 - dry_matter))


def slugify(name: str) -> str:
    """Convert a food name to a stable ASCII slug used as ingredient_id."""
    s = name.lower().translate(_FR_LIGATURES).translate(_APOSTROPHES)
    s = unicodedata.normalize("NFKD", s)
    s = s.encode("ascii", "ignore").decode("ascii")
    s = _NON_WORD.sub("_", s).strip("_")
    return s[:128]


def normalize_to_raw_basis(profile: dict, yield_f: float) -> dict:
    """Convert nutrient density from 'per 100g cooked' to 'per 100g raw input'."""
    return {k: (v * yield_f if v is not None else None) for k, v in profile.items()}


_COOKING_METHODS = frozenset({"boiled", "steamed", "grilled", "roasted", "fried"})


def usual_method(ingredient: dict | None) -> str | None:
    """The way the food is usually cooked: its typical_state when that is a cooking method."""
    typical = (ingredient or {}).get("typical_state")
    return typical if typical in _COOKING_METHODS else None


# Nobody measured a "cooked" vegetable: the tables' rows that name no method make it 15 % too
# heavy, where its boiled yield is 8 % away from the measured ones.
_DEFAULT_METHOD_OF_GROUP = {"vegetable": "boiled"}


# How Knowledge starts the `ignored` reason of a vegetable fried in oil: the row is left out, except
# for the weight of the cooked food.
_WEIGHT_ONLY = "weight only:"


def is_weight_only(mapping: dict) -> bool:
    return (mapping.get("ignored") or "").startswith(_WEIGHT_ONLY)


def is_used(mapping: dict) -> bool:
    """False for a row a curator left out."""
    return not mapping.get("ignored") or is_weight_only(mapping)


def answered_method(ingredient: dict | None) -> str | None:
    """The method that answers "cooked": the food's usual one, else the default of its food group."""
    return usual_method(ingredient) or _DEFAULT_METHOD_OF_GROUP.get((ingredient or {}).get("food_group") or "")


def with_usual_method(
    yields: dict[str, dict[str, float]], ingredients: dict[str, dict],
) -> dict[str, dict[str, float]]:
    """The yields, where "cooked" and the food's usual method carry the same number.

    "Cooked" without more detail means the food cooked its usual way.
    A food with a yield for both keeps the one of its usual method (chicken: 1.16 deduced for
    "cooked", 0.72 roasted). A food with a "cooked" yield only gives it to its usual method, so
    rice's "cooked" 2.23 answers "boiled". No "cooked" yield is made up for a food without one,
    and a food usually eaten raw keeps its "cooked" yield as it is, except a vegetable: it takes
    its boiled yield, or its steamed one, as ml answers it (see answered_method). Its "cooked"
    yield is never given to "boiled".
    """
    result: dict[str, dict[str, float]] = {}
    for ingredient_id, by_method in yields.items():
        usual = usual_method(ingredients.get(ingredient_id))
        default = answered_method(ingredients.get(ingredient_id))
        if usual in by_method and "cooked" in by_method:
            result[ingredient_id] = {**by_method, "cooked": by_method[usual]}
        elif usual and "cooked" in by_method:
            result[ingredient_id] = {**by_method, usual: by_method["cooked"]}
        elif default and "cooked" in by_method:
            nearest = (default, *NEAREST_METHODS[default], "cooked")
            result[ingredient_id] = {**by_method, "cooked": next(by_method[m] for m in nearest if m in by_method)}
        else:
            result[ingredient_id] = dict(by_method)
    return result


def knowledge_yields(relationships: list[dict], ingredients: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Cooked/raw weight ratios per ingredient and cooking method, as Knowledge states them.

    "Cooked" and the food's usual method carry the same yield (see with_usual_method). The
    "cooked" key is kept: clients and ml use it as the last, estimated fallback.
    """
    yields: dict[str, dict[str, float]] = {}
    for rel in relationships:
        raw_id = rel.get("raw_id")
        method = rel.get("cooking_method")
        yf = rel.get("yield_factor")
        if raw_id and method and yf is not None and float(yf) > 0:
            yields.setdefault(raw_id, {})[method] = float(yf)
    return with_usual_method(yields, ingredients)
