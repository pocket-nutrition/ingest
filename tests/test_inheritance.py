"""`extends`: the same food in another shape takes what it does not store from its parent."""
import math

import pytest

from pipeline.cooking_model import cooking_vectors, served_yields
from pipeline.inheritance import with_inherited_fields, with_inherited_methods, with_inherited_profiles
from pipeline.sync_variants import StateRow
from pipeline.transform import assemble

PASTA = {
    "id": "pasta", "food_group": "cereal", "typical_state": "boiled", "can_eat_raw": False,
    "names": {"en": {"name": "pasta"}},
    "states": {"raw": {"portion_g": 75.0, "density_g_ml": 0.4}, "cooked": {"portion_g": 116.0, "density_g_ml": 0.59}},
}
SPAGHETTI = {
    "id": "spaghetti", "food_group": "cereal", "extends": "pasta", "names": {"en": {"name": "spaghetti"}},
    "states": {"raw": {"portion_g": 57.0, "density_g_ml": 0.592}},
}
SHELL = {"id": "pasta_shell", "food_group": "cereal", "extends": "pasta",
         "names": {"en": {"name": "pasta shell"}}, "states": {"raw": {}}}
WHEAT = {"energy_kcal": 350.0, "protein_g": 12.0, "fat_g": 2.0, "water_g": 10.0}


def test_an_absent_field_comes_from_the_parent():
    resolved = with_inherited_fields({"pasta": PASTA, "spaghetti": SPAGHETTI})["spaghetti"]
    assert resolved["typical_state"] == "boiled"
    assert resolved["can_eat_raw"] is False
    assert resolved["names"] == SPAGHETTI["names"]


def test_portions_are_inherited_only_by_a_food_without_any_and_density_never():
    states = with_inherited_fields({"pasta": PASTA, "spaghetti": SPAGHETTI, "pasta_shell": SHELL})
    assert states["spaghetti"]["states"] == {
        "raw": {"portion_g": 57.0, "density_g_ml": 0.592}}
    assert states["pasta_shell"]["states"] == {"raw": {"portion_g": 75.0}, "cooked": {"portion_g": 116.0}}


def test_own_field_wins_even_when_false():
    own = {**SPAGHETTI, "can_eat_raw": True, "typical_state": "fried"}
    resolved = with_inherited_fields({"pasta": {**PASTA, "can_eat_raw": False}, "spaghetti": own})["spaghetti"]
    assert (resolved["can_eat_raw"], resolved["typical_state"]) == (True, "fried")


def test_item_mode_needs_the_name_of_one_unit():
    # "item" without a unit label cannot be shown: a child without its own label does not take it.
    egg = {"id": "egg", "serving_mode": "item", "names": {"en": {"name": "egg", "unit_label": "egg"}}, "states": {"raw": {}}}
    child = {"id": "small_egg", "extends": "egg", "names": {"en": {"name": "small egg"}}, "states": {"raw": {}}}
    labelled = {**child, "names": {"en": {"name": "small egg", "unit_label": "egg"}}}
    assert "serving_mode" not in with_inherited_fields({"egg": egg, "small_egg": child})["small_egg"]
    assert with_inherited_fields({"egg": egg, "small_egg": labelled})["small_egg"]["serving_mode"] == "item"


def test_catalogue_is_not_modified_and_unknown_parent_is_left_alone():
    catalogue = {"pasta": PASTA, "spaghetti": SPAGHETTI, "orphan": {"id": "orphan", "extends": "nope"}}
    resolved = with_inherited_fields(catalogue)
    assert "typical_state" not in SPAGHETTI
    assert resolved["orphan"] == {"id": "orphan", "extends": "nope"}


def test_profile_comes_from_the_parent_until_the_food_has_its_own():
    ingredients = {"pasta": PASTA, "spaghetti": SPAGHETTI}
    assert with_inherited_profiles({"pasta": WHEAT}, ingredients)["spaghetti"] == WHEAT
    own = {"energy_kcal": 360.0}
    assert with_inherited_profiles({"pasta": WHEAT, "spaghetti": own}, ingredients)["spaghetti"] == own


@pytest.mark.parametrize("own", [{"protein_g": 9.0}, {"energy_kcal": None}, {"energy_kcal": math.nan}])
def test_own_row_without_energy_does_not_hide_the_parent(own):
    ingredients = {"pasta": PASTA, "spaghetti": SPAGHETTI}
    assert with_inherited_profiles({"pasta": WHEAT, "spaghetti": own}, ingredients)["spaghetti"] == WHEAT


def test_parent_without_profile_gives_none():
    assert with_inherited_profiles({}, {"pasta": PASTA, "spaghetti": SPAGHETTI}) == {}


def test_methods_are_inherited_one_by_one():
    ingredients = {"pasta": PASTA, "spaghetti": SPAGHETTI}
    values = {"pasta": {"boiled": 2.3, "fried": 1.5}, "spaghetti": {"boiled": 2.1}}
    assert with_inherited_methods(values, ingredients)["spaghetti"] == {"boiled": 2.1, "fried": 1.5}


def test_a_shape_cooks_exactly_like_its_parent_and_is_not_one_more_study():
    cooked = {"energy_kcal": 150.0, "protein_g": 5.2, "fat_g": 0.9, "water_g": 61.0}
    rows = {"pasta": [StateRow("raw", "ciqual", WHEAT, 1.0), StateRow("boiled", "ciqual", cooked, 1.0)]}
    ingredients = with_inherited_fields({"pasta": PASTA, "spaghetti": SPAGHETTI})
    data = assemble(ingredients, [{"raw_id": "pasta", "cooking_method": "boiled", "source": "bls_pair",
                                   "nutrient_retention": {"vitamin_c_mg": 0.6}}], rows)
    assert data.profiles["spaghetti"] == data.profiles["pasta"]
    assert {pair[0] for pair in data.studies} == {"pasta"}
    estimator = {"family_estimates": {}, "study_noise": 0.1}
    yields, vectors = served_yields(data, estimator), cooking_vectors(data, estimator)
    assert yields["spaghetti"] == yields["pasta"]
    assert vectors["spaghetti"] == vectors["pasta"]
