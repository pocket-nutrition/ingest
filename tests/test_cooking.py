"""pipeline.cooking: what a food becomes once cooked, from the artifact."""
from __future__ import annotations

import math

import pytest

from pipeline.cooking import (
    YIELD_BORROWED,
    YIELD_ESTIMATED,
    YIELD_STUDIED,
    YIELD_UNKNOWN,
    build_features,
    cook,
    estimate,
    resolve_yield,
    water_of,
)

SPEC = {"methods": ["boiled", "grilled"], "composition": ["water_g", "fat_g"], "food_groups": ["meat", "fish"]}


class _Constant:
    """Stands for a fitted regressor: the same correction for every food."""

    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features):
        return [self.value] * len(features)


def _artifact(**overrides) -> dict:
    artifact = {
        "target_columns": ["energy_kcal", "water_g", "protein_g", "fat_g", "saturated_fat_g", "vitamin_c_mg"],
        "feature_spec": SPEC,
        "family_estimates": {"meat": {"grilled": {"log_yield": math.log(0.75), "fat_kept": 0.8}}},
        "yield_model": _Constant(0.0),
        "fat_model": _Constant(0.0),
        "cooking_vectors": {},
        "family_retention": {},
        "yield_factors": {},
    }
    return {**artifact, **overrides}


RAW = {"energy_kcal": 200.0, "water_g": 65.0, "protein_g": 20.0, "fat_g": 10.0, "saturated_fat_g": 4.0,
       "vitamin_c_mg": 10.0}


def test_resolve_yield_takes_the_method_then_its_neighbour_then_the_generic_one():
    yields = {"boiled": 2.5, "cooked": 2.0}

    assert resolve_yield(yields, "raw") == (1.0, False)
    assert resolve_yield(yields, "boiled") == (2.5, False)
    assert resolve_yield(yields, "steamed") == (2.5, True)
    assert resolve_yield(yields, "grilled") == (2.0, True)
    assert resolve_yield(yields, "cooked") == (2.0, False)
    assert resolve_yield({}, "boiled") is None


def test_water_is_what_the_macronutrients_leave_when_it_was_not_measured():
    assert water_of({"water_g": 70.0, "protein_g": 20.0}) == 70.0
    assert water_of({"protein_g": 20.0, "fat_g": 5.0, "carbohydrates_g": 0.0}) == 75.0
    assert water_of({"protein_g": 20.0}) is None


def test_features_are_method_composition_and_group_with_nan_for_a_missing_nutrient():
    features = build_features(SPEC, {"water_g": 70.0}, "grilled", "fish")

    assert features[:3] == [0.0, 1.0, 70.0]
    assert math.isnan(features[3])
    assert features[4:] == [0.0, 1.0]


def test_estimate_is_the_usual_value_of_the_group_plus_the_correction():
    artifact = _artifact(yield_model=_Constant(math.log(1.1)), fat_model=_Constant(-0.1))

    yield_factor, fat_kept = estimate(artifact, RAW, "grilled", "meat")

    assert yield_factor == pytest.approx(0.75 * 1.1)
    assert fat_kept == pytest.approx(0.7)


def test_estimate_borrows_the_nearest_method_the_group_was_studied_for():
    # Nobody studied roasted meat here: grilled meat stands in.
    assert estimate(_artifact(), RAW, "roasted", "meat")[0] == pytest.approx(0.75)


def test_there_is_no_estimate_for_a_group_nobody_studied_cooked_this_way():
    assert estimate(_artifact(), RAW, "boiled", "meat") is None
    assert estimate(_artifact(), RAW, "grilled", "sweetener") is None


def test_an_unstudied_food_of_an_unstudied_group_is_served_unchanged():
    cooked = cook(_artifact(), "sugar", "grilled", "sweetener", RAW)

    assert cooked.yield_basis == YIELD_UNKNOWN
    assert cooked.yield_factor == 1.0
    assert not cooked.studied
    assert cooked.per_raw["energy_kcal"] == RAW["energy_kcal"]
    assert cooked.per_raw["fat_g"] == RAW["fat_g"]


def test_an_unstudied_food_takes_the_estimate_of_its_group():
    cooked = cook(_artifact(), "ostrich", "grilled", "meat", RAW)

    assert cooked.yield_basis == YIELD_ESTIMATED
    assert cooked.yield_factor == pytest.approx(0.75)
    assert cooked.per_raw["fat_g"] == pytest.approx(8.0)
    # Energy follows the fat that melted out: 2 g at 9 kcal.
    assert cooked.per_raw["energy_kcal"] == pytest.approx(182.0)
    assert cooked.per_raw["saturated_fat_g"] == pytest.approx(3.2)
    assert cooked.per_raw["protein_g"] == 20.0


def test_a_food_with_a_yield_of_its_own_is_served_with_it():
    artifact = _artifact(
        yield_factors={"beef": {"grilled": 0.7}},
        cooking_vectors={"beef": {"grilled": {"studies": 2, "fat_kept": 0.9}}},
    )

    cooked = cook(artifact, "beef", "grilled", "meat", RAW)

    assert (cooked.yield_factor, cooked.yield_basis, cooked.studied) == (0.7, YIELD_STUDIED, True)
    assert cooked.per_raw["fat_g"] == pytest.approx(9.0)


def test_a_yield_of_a_neighbouring_method_is_borrowed_before_the_estimate():
    cooked = cook(_artifact(yield_factors={"beef": {"roasted": 0.66}}), "beef", "grilled", "meat", RAW)

    assert (cooked.yield_factor, cooked.yield_basis) == (0.66, YIELD_BORROWED)
    assert not cooked.studied


def test_water_is_the_cooked_weight_minus_the_dry_matter_and_the_fat():
    cooked = cook(_artifact(), "ostrich", "grilled", "meat", RAW)

    # 75 g cooked − 35 g of dry matter and fat, of which 2 g of fat left.
    assert cooked.per_raw["water_g"] == pytest.approx(75.0 - 35.0 + 2.0)


def test_retention_of_the_food_comes_before_the_one_of_its_group():
    artifact = _artifact(
        cooking_vectors={"beef": {"grilled": {"retention": {"vitamin_c_mg": 0.5}}}},
        family_retention={"meat": {"grilled": {"vitamin_c_mg": 0.8}}},
    )

    assert cook(artifact, "beef", "grilled", "meat", RAW).per_raw["vitamin_c_mg"] == pytest.approx(5.0)
    assert cook(artifact, "ostrich", "grilled", "meat", RAW).per_raw["vitamin_c_mg"] == pytest.approx(8.0)


def test_a_nutrient_the_raw_profile_lacks_is_not_invented():
    cooked = cook(_artifact(), "ostrich", "grilled", "meat", {"energy_kcal": 100.0})

    assert set(cooked.per_raw) == {"energy_kcal"}


# --- a cooked food holds at least its dry matter and its fat ------------------------------------

BACON = {"energy_kcal": 400.0, "water_g": 45.0, "protein_g": 15.0, "fat_g": 37.0}
POWDER = {"energy_kcal": 300.0, "water_g": 4.0, "protein_g": 12.0, "fat_g": 1.0}


def test_a_yield_of_the_food_says_how_much_fat_is_left_when_nobody_studied_its_fat():
    # Bacon keeps a third of its weight: 18 g of it is lean dry matter, so 16 g of fat at most.
    artifact = _artifact(yield_factors={"bacon": {"roasted": 0.34}})

    cooked = cook(artifact, "bacon", "roasted", "processed_meat", BACON)

    assert cooked.yield_factor == 0.34
    assert cooked.per_raw["fat_g"] == pytest.approx(16.0)
    assert cooked.per_raw["water_g"] == pytest.approx(0.0)
    assert cooked.per_raw["energy_kcal"] == pytest.approx(400.0 - 9 * 21.0)


def test_an_estimated_yield_cannot_dry_a_food_beyond_the_water_it_has():
    # A powder filed with the meats would take their usual yield, 0.75: it only has 4 g of water.
    cooked = cook(_artifact(), "meat_powder", "grilled", "meat", POWDER)

    assert cooked.yield_basis == YIELD_ESTIMATED
    assert cooked.yield_factor == pytest.approx(0.958)  # 95 g lean, 0.8 g of fat kept
    assert cooked.per_raw["water_g"] == pytest.approx(0.0)


def test_a_fat_share_studied_on_the_food_is_not_touched_when_the_weight_can_hold_it():
    artifact = _artifact(
        yield_factors={"bacon": {"roasted": 0.6}},
        cooking_vectors={"bacon": {"roasted": {"studies": 2, "fat_kept": 0.5}}},
    )

    cooked = cook(artifact, "bacon", "roasted", "processed_meat", BACON)

    assert cooked.per_raw["fat_g"] == pytest.approx(18.5)
    assert cooked.per_raw["water_g"] == pytest.approx(60.0 - 18.0 - 18.5)


def test_without_a_water_value_nothing_is_balanced():
    artifact = _artifact(yield_factors={"mystery": {"roasted": 0.3}})

    cooked = cook(artifact, "mystery", "roasted", "other", {"energy_kcal": 400.0, "fat_g": 37.0})

    assert cooked.per_raw["fat_g"] == pytest.approx(37.0)


# --- "cooked" without more detail is the food cooked its usual way ----------------

def test_cooked_is_answered_as_the_usual_method_of_the_food():
    artifact = _artifact(
        usual_methods={"chicken": "grilled"},
        yield_factors={"chicken": {"grilled": 0.7, "cooked": 0.7}},
        cooking_vectors={"chicken": {"grilled": {"studies": 2, "fat_kept": 0.5}, "cooked": {"fat_kept": 1.0}}},
    )

    generic = cook(artifact, "chicken", "cooked", "meat", RAW)

    assert generic.method == "grilled"
    assert generic == cook(artifact, "chicken", "grilled", "meat", RAW)
    assert generic.per_raw["fat_g"] == pytest.approx(5.0)


def test_cooked_stays_generic_for_a_food_without_a_usual_method():
    artifact = _artifact(yield_factors={"carrot": {"cooked": 0.85}})

    cooked = cook(artifact, "carrot", "cooked", "vegetable", RAW)

    assert (cooked.method, cooked.yield_factor, cooked.yield_basis) == ("cooked", 0.85, YIELD_STUDIED)


BROCCOLI = {"energy_kcal": 34.0, "water_g": 89.0, "protein_g": 3.0, "fat_g": 0.4, "carbohydrates_g": 3.0,
            "fiber_g": 3.0, "sugars_g": 2.0, "saturated_fat_g": 0.1}
_VEGETABLE_COLUMNS = ["energy_kcal", "water_g", "protein_g", "fat_g", "carbohydrates_g", "fiber_g", "sugars_g"]


def _boiled_broccoli(vector: dict):
    artifact = _artifact(
        target_columns=_VEGETABLE_COLUMNS,
        cooking_vectors={"broccoli": {"boiled": vector}},
        yield_factors={"broccoli": {"boiled": 0.95}},
    )
    return cook(artifact, "broccoli", "boiled", "vegetable", BROCCOLI)


def test_a_boiled_vegetable_leaves_dry_matter_and_its_energy_in_the_water():
    cooked = _boiled_broccoli({"kept": {"protein_g": 0.8, "carbohydrates_g": 0.5, "fiber_g": 0.9}})

    assert cooked.per_raw["protein_g"] == pytest.approx(2.4)
    assert cooked.per_raw["carbohydrates_g"] == pytest.approx(1.5)
    assert cooked.per_raw["sugars_g"] == pytest.approx(1.0)
    assert cooked.per_raw["fiber_g"] == pytest.approx(2.7)
    # 0.6 g of protein and 1.5 g of carbohydrate at 4 kcal, 0.3 g of fibre at 2 kcal.
    assert cooked.per_raw["energy_kcal"] == pytest.approx(34.0 - 2.4 - 6.0 - 0.6)
    # 95 g cooked, less the 11 g of raw dry matter of which 2.4 g left.
    assert cooked.per_raw["water_g"] == pytest.approx(95.0 - 11.0 + 2.4)


def test_an_artifact_without_shares_kept_loses_nothing_into_the_water():
    cooked = _boiled_broccoli({})

    assert cooked.per_raw["protein_g"] == 3.0
    assert cooked.per_raw["energy_kcal"] == 34.0
    assert cooked.per_raw["water_g"] == pytest.approx(84.0)


def test_a_share_above_one_never_adds_a_nutrient():
    assert _boiled_broccoli({"kept": {"protein_g": 1.2}}).per_raw["protein_g"] == 3.0


def test_a_share_kept_of_a_nutrient_the_food_lacks_is_ignored():
    raw = {**BROCCOLI, "fiber_g": None}
    artifact = _artifact(target_columns=_VEGETABLE_COLUMNS, yield_factors={"broccoli": {"boiled": 0.95}},
                         cooking_vectors={"broccoli": {"boiled": {"kept": {"fiber_g": 0.5}}}})

    assert cook(artifact, "broccoli", "boiled", "vegetable", raw).per_raw["energy_kcal"] == 34.0
