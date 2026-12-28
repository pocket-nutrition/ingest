"""What a fresh vegetable leaves in the cooking water: protein, carbohydrate and fibre.

A vegetable boiled or steamed loses dry matter into the water, so the dry matter cannot say how much
it weighs once cooked: read that way, broccoli gains a third of its weight. Its weight therefore
comes from yields somebody measured, and the tables' raw and cooked rows say how much of each
nutrient is left at that weight.

Pulses, rice and pasta swell and are cooked in measured water: they are not concerned.
"""
from __future__ import annotations

from collections.abc import Mapping
from statistics import mean, median

from pipeline.cooking import GENERIC_METHOD, LEACHED_KCAL_PER_G, NEAREST_METHODS, water_of
from pipeline.cooking_studies import Study

WATER_METHODS = ("boiled", "steamed")
# "Cooked" without a method is answered as boiled for a vegetable (see utils.answered_method): its
# dry matter says no more about the weight.
WEIGHT_NOT_DEDUCED = (*WATER_METHODS, GENERIC_METHOD)
_FRESH_GROUP = "vegetable"
# Fresh vegetables hold more than half water (cassava, garlic: 60 g); dried ones less than a third.
_MIN_FRESH_WATER_G = 40.0
# Under this amount in 100 g of raw food, a table's rounding hides what is lost.
_MIN_AMOUNT_G = 1.0


def is_fresh_vegetable(food_group: str, raw: dict) -> bool:
    water = water_of(raw)
    return food_group == _FRESH_GROUP and water is not None and water >= _MIN_FRESH_WATER_G


def shares_kept(studies: list[Study] | tuple[Study, ...], yield_factor: float) -> dict[str, float]:
    """Share of each nutrient left in the cooked food, mean of the tables that hold both rows."""
    kept: dict[str, float] = {}
    for col in LEACHED_KCAL_PER_G:
        shares = [
            min(1.0, study.cooked[col] * yield_factor / study.raw[col])
            for study in studies
            if study.own_raw and study.cooked.get(col) is not None and (study.raw.get(col) or 0.0) >= _MIN_AMOUNT_G
        ]
        if shares:
            kept[col] = mean(shares)
    return kept


def usual_shares(by_food: list[tuple[str, dict[str, float]]], min_foods: int) -> dict[str, dict[str, float]]:
    """method → nutrient → the usual share kept, over the (method, shares) of the studied foods."""
    values: dict[tuple[str, str], list[float]] = {}
    for method, shares in by_food:
        for col, share in shares.items():
            values.setdefault((method, col), []).append(share)
    table: dict[str, dict[str, float]] = {}
    for (method, col), found in values.items():
        if len(found) >= min_foods:
            table.setdefault(method, {})[col] = median(found)
    return table


def completed(own: dict[str, float], usual: Mapping[str, dict[str, float]], method: str) -> dict[str, float]:
    """The food's own shares, completed by the usual ones for the method or the nearest one."""
    nearest = next((m for m in (method, *NEAREST_METHODS.get(method, ())) if m in usual), None)
    return {**(usual[nearest] if nearest else {}), **own}
