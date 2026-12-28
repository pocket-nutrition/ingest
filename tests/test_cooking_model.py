"""pipeline.cooking_model: the estimate for unstudied foods and its measure."""
from __future__ import annotations

import math

import pytest

from pipeline.cooking import estimate
from pipeline.cooking_model import (
    build_estimator,
    cooking_vectors,
    estimate_spreads,
    example_support,
    examples_of,
    family_estimates,
    family_retention,
    feature_spec_of,
    served_yields,
    study_noise,
    study_weight,
    support_reference,
    weighed,
)
from pipeline.transform import CookingData
from pipeline.utils import with_usual_method
from tests.synthetic import catalogue, raw_meat, study


def test_examples_are_the_studied_pairs_with_their_group_and_fat_share():
    examples = examples_of(catalogue())

    assert len(examples) == 22
    meat = next(e for e in examples if e.ingredient_id == "meat_0")
    assert (meat.method, meat.food_group, len(meat.studies)) == ("grilled", "meat", 2)
    assert meat.fat_kept == pytest.approx(0.85 * 0.74 * (1 / 0.72 + 1 / 0.76) / 2)
    grain = next(e for e in examples if e.ingredient_id == "grain_0")
    assert grain.studies == () and grain.fat_kept is None


def test_a_food_without_energy_is_not_an_example():
    data = catalogue()
    profiles = {**data.profiles, "meat_0": {"protein_g": 20.0}}

    examples = examples_of(data._replace(profiles=profiles))

    assert "meat_0" not in {e.ingredient_id for e in examples}


def test_the_usual_value_of_a_group_is_the_median_of_its_studied_foods():
    usual = family_estimates(examples_of(catalogue()))

    assert set(usual) == {"meat", "cereal"}
    assert math.exp(usual["meat"]["grilled"]["log_yield"]) == pytest.approx(0.7675, abs=1e-3)
    assert usual["meat"]["grilled"]["foods"] == 12
    # No cereal study measured fat: the fat is left as it is.
    assert usual["cereal"]["boiled"]["fat_kept"] == 1.0


def test_a_group_with_too_few_studied_foods_has_no_usual_value():
    assert family_estimates(examples_of(catalogue(meats=7, grains=10))).keys() == {"cereal"}


def test_study_noise_is_the_spread_of_tables_around_their_pair():
    # Every meat has two tables 0.04 apart on a yield near 0.75.
    assert study_noise(examples_of(catalogue())) == pytest.approx(0.038, abs=0.004)
    assert study_noise(examples_of(catalogue(meats=0))) == 0.0


def test_estimate_spread_is_the_root_mean_square_error_on_unseen_foods():
    examples = examples_of(catalogue(meats=2, grains=0))
    held_out = [(examples[0].yield_factor * math.exp(0.1), 1.0), (examples[1].yield_factor * math.exp(-0.3), 1.0)]

    spreads = estimate_spreads(examples, held_out)

    assert spreads[("meat", "grilled")] == pytest.approx(math.sqrt((0.01 + 0.09) / 2))


def test_studies_weigh_more_when_many_and_when_the_estimate_is_unreliable():
    assert study_weight(1, spread=0.1, noise=0.1) == pytest.approx(0.5)
    assert study_weight(3, spread=0.1, noise=0.1) == pytest.approx(0.75)
    assert study_weight(1, spread=0.5, noise=0.1) > 0.95
    assert study_weight(1, spread=0.02, noise=0.1) < 0.05
    assert study_weight(1, spread=None, noise=0.1) == 1.0


def test_a_studied_food_is_its_studies_weighed_against_the_estimate():
    raw = raw_meat(10.0)
    studies = [study("ciqual", raw, 0.6, fat_share=0.5)]

    yield_factor, share = weighed(studies, (0.8, 0.9), spread=0.1, noise=0.1)

    assert yield_factor == pytest.approx(math.sqrt(0.6 * 0.8))
    # Fat left at the served yield: 0.5 × served / 0.6, half-way to the estimate's 0.9.
    assert share == pytest.approx((0.5 * yield_factor / 0.6 + 0.9) / 2)


def test_a_yield_known_to_knowledge_is_not_weighed():
    studies = [study("ciqual", raw_meat(10.0), 0.6)]

    assert weighed(studies, (0.8, 0.9), spread=0.1, noise=0.1, known_yield=0.7)[0] == 0.7


def test_without_an_estimate_the_studies_stand_alone():
    studies = [study("ciqual", raw_meat(10.0), 0.6, fat_share=0.5)]

    assert weighed(studies, None, spread=None, noise=0.1) == pytest.approx((0.6, 0.5))


@pytest.fixture(scope="module")
def built():
    data = catalogue()
    examples = examples_of(data)
    estimator, report = build_estimator(examples, feature_spec_of(examples))
    return data, examples, estimator, report


def test_the_estimator_knows_how_reliable_it_is(built):
    _, _, estimator, _ = built

    assert estimator["family_estimates"]["meat"]["grilled"]["spread"] > 0
    assert estimator["study_noise"] > 0


def test_an_unseen_meat_is_estimated_near_the_usual_value_of_meats(built):
    _, _, estimator, _ = built

    yield_factor, share = estimate(estimator, raw_meat(3.0), "grilled", "meat")

    assert yield_factor == pytest.approx(0.77, abs=0.04)
    assert share == pytest.approx(0.87, abs=0.05)


def test_served_yields_keep_knowledge_and_add_what_the_tables_give(built):
    data, _, estimator, _ = built

    yields = served_yields(data, estimator)

    assert yields["grain_3"] == {"boiled": pytest.approx(2.86)}
    assert 0.70 < yields["meat_0"]["grilled"] < 0.78
    assert "sugar" not in yields
    assert data.yields.get("meat_0") is None  # the input is left as it was


def test_a_variant_inherits_the_yield_computed_for_its_base(built):
    data, _, estimator, _ = built
    ingredients = {**data.ingredients, "meat_0_cut": {"food_group": "meat", "variant_of": "meat_0"}}

    yields = served_yields(data._replace(ingredients=ingredients), estimator)

    # Nothing is stored for either, the base's studies answer for both.
    assert yields["meat_0_cut"] == {"grilled": yields["meat_0"]["grilled"]}


def test_a_variant_keeps_the_yields_of_its_own(built):
    data, _, estimator, _ = built
    # meat_1 has its own grilled studies, and a stored yield for a method its base lacks.
    ingredients = {**data.ingredients, "meat_1": {"food_group": "meat", "variant_of": "meat_0"}}
    stored = {**data.yields, "meat_1": {"boiled": 0.6}}

    alone = served_yields(data, estimator)
    yields = served_yields(data._replace(ingredients=ingredients, yields=stored), estimator)

    assert yields["meat_1"] == {"boiled": 0.6, "grilled": alone["meat_1"]["grilled"]}


def test_a_variant_of_a_food_without_yield_has_none(built):
    data, _, estimator, _ = built
    ingredients = {**data.ingredients, "syrup": {"variant_of": "sugar"}, "orphan": {"variant_of": "nope"}}

    yields = served_yields(data._replace(ingredients=ingredients), estimator)

    assert "syrup" not in yields and "orphan" not in yields


def test_a_cooked_yield_of_knowledge_follows_the_usual_method_the_studies_give(built):
    data, _, estimator, _ = built
    usually_grilled = {**data.ingredients, "meat_0": {"food_group": "meat", "typical_state": "grilled"},
                       "meat_1": {"food_group": "meat", "typical_state": "grilled"}}
    with_generic = {**data.yields, "meat_0": {"cooked": 1.16}}

    yields = served_yields(data._replace(ingredients=usually_grilled, yields=with_generic), estimator)

    # The grilled yield comes from the studies, and the deduced "cooked" gives way.
    assert yields["meat_0"]["cooked"] == yields["meat_0"]["grilled"] < 0.8
    assert "cooked" not in yields["meat_1"]


def test_cooking_vectors_hold_retention_study_count_and_fat_share(built):
    data, _, estimator, _ = built

    vectors = cooking_vectors(data, estimator)

    assert vectors["meat_0"]["grilled"]["retention"] == {"vitamin_c_mg": 0.6}
    assert vectors["meat_0"]["grilled"]["studies"] == 2
    assert 0.7 < vectors["meat_5"]["grilled"]["fat_kept"] < 1.0
    assert "grain_0" not in vectors


def test_the_benchmark_scores_unseen_foods_and_other_tables(built):
    _, examples, _, report = built

    assert report["examples"] == len(examples) and report["foods"] == 22
    estimate_scores = report["unseen_food"]["estimate"]
    assert estimate_scores["yield"]["n"] == 22
    assert estimate_scores["energy_kcal"]["median_error"] < 0.1
    assert report["unseen_food"]["family_median"]["energy_kcal"]["n"] == 12
    # 12 meats × 2 tables, each set aside in turn.
    assert report["other_table"]["answer"]["energy_kcal"]["n"] == 24
    assert report["other_table"]["tables_alone"]["protein_g"]["within_15"] == 1.0


def test_family_retention_is_the_median_of_the_studied_foods_of_a_group():
    data = catalogue()
    retentions = {(f"meat_{i}", "grilled"): {"vitamin_c_mg": 0.5 + 0.01 * i} for i in range(9)}
    inherited = {("meat_10", "grilled"): {"vitamin_c_mg": 0.1}}
    data = data._replace(retentions={**retentions, **inherited}, studied_retentions=frozenset(retentions))

    assert family_retention(data) == {"meat": {"grilled": {"vitamin_c_mg": 0.54}}}


def test_family_retention_needs_enough_foods():
    data = catalogue()

    assert family_retention(data) == {}


def test_example_support_counts_the_studied_foods_of_each_group_and_method():
    support = example_support(examples_of(catalogue()))

    assert support == {"meat": {"grilled": 12}, "cereal": {"boiled": 10}}
    assert support_reference(support) == 11.0
    assert support_reference({}) == 0.0


def test_a_food_group_is_other_when_knowledge_gives_none():
    data = CookingData({"x": {}}, {"x": raw_meat(5.0)}, {}, {}, {("x", "grilled"): 0.7}, {}, frozenset())

    assert examples_of(data)[0].food_group == "other"


def test_cooked_vegetables_without_a_usual_method_take_their_boiled_yield():
    # "cooked" is never measured; the answer is the boiled one, the steamed one for want of it.
    ingredients = {
        "kale": {"food_group": "vegetable"}, "chard": {"food_group": "vegetable"}, "fennel": {"food_group": "vegetable"},
        "leek": {"food_group": "vegetable", "typical_state": "fried"}, "apple": {"food_group": "fruit"},
    }
    yields = {
        "kale": {"boiled": 0.9, "steamed": 0.95, "cooked": 1.5}, "chard": {"steamed": 0.8, "cooked": 1.3},
        "fennel": {"cooked": 1.3}, "leek": {"boiled": 0.9, "fried": 0.7, "cooked": 1.1},
        "apple": {"boiled": 0.9, "cooked": 0.8},
    }

    result = with_usual_method(yields, ingredients)

    assert {food: by_method["cooked"] for food, by_method in result.items()} == {
        "kale": 0.9, "chard": 0.8, "fennel": 1.3, "leek": 0.7, "apple": 0.8,
    }
    assert "boiled" not in result["chard"] and "boiled" not in result["fennel"]
