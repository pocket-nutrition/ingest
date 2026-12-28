"""Cooked values of a food from its raw profile and the model artifact.

Cooking changes four things: the weight (water leaves or enters), the fat (part of it melts
out), part of the vitamins and minerals, and, for fresh vegetables cooked in water or steam, the
protein, carbohydrate and fibre that go into the water. Fat added in the pan is an ingredient of
its own. For each, the artifact holds what the studies of this very food say when there are some,
and otherwise an estimate: the usual value of the food group for the method, corrected by a model
from the composition of the food. When too few
foods of the group were studied cooked this way, there is no estimate and nothing changes.

THIS FILE IS THE SAME IN TWO REPOSITORIES: `pipeline/cooking.py` in pocket-nutrition-ingest,
which uses it to measure the artifact it just built, and `app/cooking.py` in pocket-nutrition-ml,
which serves it. Change both together; the artifact carries `self_check` cases that ml replays
at startup, so a drift between the two copies stops the service instead of serving other numbers.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

COOKING_METHODS = ("boiled", "steamed", "grilled", "roasted", "fried")
# A food "cooked" without saying how: rows of the tables that name no method, and the answer to
# a method the model does not know.
GENERIC_METHOD = "cooked"

COMPOSITION_COLUMNS = ("water_g", "fat_g", "protein_g", "carbohydrates_g", "fiber_g", "energy_kcal")
FAT_FRACTIONS = ("saturated_fat_g", "monounsaturated_fat_g", "polyunsaturated_fat_g")
KCAL_PER_G_FAT = 9.0
# What a fresh vegetable loses into the cooking water, with the energy that goes with it.
LEACHED_KCAL_PER_G = {"protein_g": 4.0, "carbohydrates_g": 4.0, "fiber_g": 2.0}

# Where to look when a food has no yield for the chosen method: the same kind of cooking,
# closest first (water-based vs dry heat). Mirrors resolveYield in the contracts corpus.
NEAREST_METHODS: dict[str, tuple[str, ...]] = {
    "boiled": ("steamed",),
    "steamed": ("boiled",),
    "grilled": ("roasted", "fried"),
    "roasted": ("grilled", "fried"),
    "fried": ("grilled", "roasted"),
}

YIELD_STUDIED = "studied"    # a yield of this very food for this method
YIELD_BORROWED = "borrowed"  # the food's yield for a neighbouring method
YIELD_ESTIMATED = "estimated"  # no yield of its own: the estimate of its food group
YIELD_UNKNOWN = "unknown"    # nobody studied its food group cooked this way: weight unchanged


class Cooked(NamedTuple):
    """What 100 g of raw food becomes once cooked."""

    per_raw: dict[str, float]  # nutrients left in the cooked food, for 100 g of raw input
    yield_factor: float        # cooked weight / raw weight
    studied: bool              # this very food was studied cooked this way
    yield_basis: str           # one of the YIELD_* values
    method: str                # the method answered: the food's usual one when asked "cooked"


def resolve_yield(yields: dict[str, float], method: str) -> tuple[float, bool] | None:
    """Cooked/raw mass ratio for a cooking method, and whether it was borrowed.

    Same rule as the apps (contracts `resolveYield`):
    1. raw: 1, nothing to convert;
    2. the food's yield for this very method;
    3. its yield for the nearest method of the same kind (steamed for boiled...): borrowed;
    4. its generic "cooked" yield: borrowed, unless "cooked" is the method asked for;
    5. None: the food has no yield at all, the caller estimates one.
    """
    if method == "raw":
        return 1.0, False
    own = yields.get(method)
    if own and own > 0:
        return float(own), False
    for nearest in NEAREST_METHODS.get(method, ()):
        candidate = yields.get(nearest)
        if candidate and candidate > 0:
            return float(candidate), True
    generic = yields.get(GENERIC_METHOD)
    if generic and generic > 0:
        return float(generic), method != GENERIC_METHOD
    return None


def water_of(raw: dict) -> float | None:
    """Water of a profile: the measured one, else what the macronutrients leave of 100 g."""
    water = raw.get("water_g")
    if water is not None:
        return float(water)
    protein, fat, carbohydrate = raw.get("protein_g"), raw.get("fat_g"), raw.get("carbohydrates_g")
    if protein is None or fat is None or carbohydrate is None:
        return None
    return max(0.0, min(100.0, 100.0 - protein - fat - carbohydrate - (raw.get("fiber_g") or 0.0)))


def build_features(spec: dict, raw: dict, method: str, food_group: str | None) -> list[float]:
    """Model input: the cooking method, the composition of the raw food, its food group.

    A method or a group the model was not trained on is all zeros; a missing nutrient is NaN,
    which the trees route on their own.
    """
    composition = {**raw, "water_g": water_of(raw)}
    features = [1.0 if method == known else 0.0 for known in spec["methods"]]
    features += [
        float(composition[col]) if composition.get(col) is not None else math.nan
        for col in spec["composition"]
    ]
    features += [1.0 if food_group == known else 0.0 for known in spec["food_groups"]]
    return features


def _predict(model, features: list[float]) -> float:
    return float(model.predict(np.array([features], dtype=float))[0])


def estimate(artifact: dict, raw: dict, method: str, food_group: str | None) -> tuple[float, float] | None:
    """(yield, share of its fat the food keeps) of a food nobody studied cooked this way.

    The usual value of its food group for the method, plus what the model adds from the
    composition. When too few foods of the group were studied cooked this way, the nearest
    method that has enough of them stands in; None when there is none: nothing then says what
    cooking does to the food.
    """
    by_method = (artifact.get("family_estimates") or {}).get(food_group or "") or {}
    known = next((m for m in (method, *NEAREST_METHODS.get(method, ())) if m in by_method), None)
    if known is None:
        return None
    usual = by_method[known]
    features = build_features(artifact["feature_spec"], raw, known, food_group)
    log_yield = usual["log_yield"] + _predict(artifact["yield_model"], features)
    fat_kept = usual["fat_kept"] + _predict(artifact["fat_model"], features)
    return math.exp(log_yield), max(0.0, fat_kept)


def _balanced(
    yield_factor: float, yield_basis: str, fat: float, fat_raw: float, water_raw: float | None, leached: float,
) -> tuple[float, float]:
    """(yield, fat) that a cooked food can hold: its weight is at least its dry matter and its fat.

    Cooking takes water and fat away, and what a vegetable loses into the water (`leached`, in g),
    nothing else. A yield and a fat that come from two places
    can contradict each other: bacon whose own yield is 0.34 with a fat nobody studied would
    keep all of it, 80 g of fat in 100 g cooked. The firmer of the two stands. An estimated
    yield gives way: it cannot dry a food beyond the water it has (a powder, a chip, given the
    usual yield of fresh vegetables). A yield of the food itself stands, and says how much fat
    is left at most.
    """
    if water_raw is None:
        return yield_factor, fat
    lean = 100.0 - water_raw - fat_raw - leached
    if yield_basis == YIELD_ESTIMATED:
        return max(yield_factor, (lean + fat) / 100.0), fat
    return yield_factor, min(fat, max(0.0, 100.0 * yield_factor - lean))


def cook(artifact: dict, ingredient_id: str, method: str, food_group: str | None, raw: dict) -> Cooked:
    """Nutrients of 100 g of raw food once cooked, and the weight it then has.

    Weight: the food's yield for the method, else its yield for a neighbouring method, else the
    estimate, else unchanged. Fat: what the food's studies say, else the estimate; energy
    follows the fat. A vegetable cooked in water keeps the share of its protein, carbohydrate and
    fibre given by `kept`; energy and water follow. Other nutrients: Knowledge's retention for this food, else the usual
    retention of its food group, else unchanged. "Cooked" without more detail is the food
    cooked its usual way, when Knowledge names one.
    """
    if method == GENERIC_METHOD:
        method = (artifact.get("usual_methods") or {}).get(ingredient_id) or method
    vector = ((artifact.get("cooking_vectors") or {}).get(ingredient_id) or {}).get(method) or {}
    retention: dict[str, float] = vector.get("retention") or {}
    family: dict[str, float] = (
        ((artifact.get("family_retention") or {}).get(food_group or "") or {}).get(method) or {}
    )
    estimated = estimate(artifact, raw, method, food_group)
    # Absent from an artifact built before losses into the water were counted, and for every food that loses none.
    kept: dict[str, float] = vector.get("kept") or {}
    lost = {
        col: raw[col] * (1.0 - min(1.0, share))
        for col, share in kept.items()
        if col in LEACHED_KCAL_PER_G and raw.get(col) is not None
    }
    leached = sum(lost.values())

    resolved = resolve_yield((artifact.get("yield_factors") or {}).get(ingredient_id) or {}, method)
    if resolved is not None:
        yield_factor, yield_basis = resolved[0], YIELD_BORROWED if resolved[1] else YIELD_STUDIED
    elif estimated is not None:
        yield_factor, yield_basis = estimated[0], YIELD_ESTIMATED
    else:
        yield_factor, yield_basis = 1.0, YIELD_UNKNOWN

    fat_raw = raw.get("fat_g")
    fat = fat_raw
    if fat_raw is not None:
        fat = fat_raw * vector.get("fat_kept", estimated[1] if estimated is not None else 1.0)
        yield_factor, fat = _balanced(yield_factor, yield_basis, fat, fat_raw, water_of(raw), leached)
    fat_change = (fat - fat_raw) if fat_raw is not None else 0.0

    per_raw: dict[str, float] = {}
    for col in artifact["target_columns"]:
        value = raw.get(col)
        if value is None:
            continue
        if col == "fat_g":
            cooked = fat
        elif col == "energy_kcal":
            cooked = value + KCAL_PER_G_FAT * fat_change - sum(LEACHED_KCAL_PER_G[c] * g for c, g in lost.items())
        elif col in lost:
            cooked = value - lost[col]
        elif col == "sugars_g" and "carbohydrates_g" in lost:
            cooked = value * min(1.0, kept["carbohydrates_g"])  # part of the carbohydrate
        elif col in FAT_FRACTIONS:
            cooked = value * (fat / fat_raw) if fat_raw else value
        elif col == "water_g":
            # Mass balance: the cooked weight, minus the dry matter left in it and the fat it gained.
            cooked = 100.0 * yield_factor - (100.0 - value - leached) - fat_change
        else:
            # Cooking destroys or leaches a nutrient, it does not create one.
            cooked = value * min(1.0, retention.get(col, family.get(col, 1.0)))
        per_raw[col] = max(0.0, float(cooked))

    studied = bool(vector.get("studies")) or yield_basis == YIELD_STUDIED
    return Cooked(per_raw, yield_factor, studied, yield_basis, method)
