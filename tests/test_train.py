"""pipeline.train: the artifact ml loads and the table Community shows."""
from __future__ import annotations

import json

import pytest

from pipeline.cooking import COOKING_METHODS, cook
from pipeline.train import MODEL_VERSION, TARGET_COLUMNS, build_artifact, raw_index_of, training_pairs
from tests.synthetic import catalogue


@pytest.fixture(scope="module")
def artifact() -> dict:
    return build_artifact(catalogue())


def test_raw_index_keeps_the_measured_nutrients_of_each_food():
    index = raw_index_of({"cod": {"energy_kcal": 76.0, "protein_g": 17.5, "fiber_g": None, "unknown": 1.0}})

    assert index == {"cod": {"energy_kcal": 76.0, "protein_g": 17.5}}


def test_raw_index_leaves_out_a_food_without_energy():
    # A few measured nutrients and nothing to count calories with.
    assert raw_index_of({"sea_water": {"sodium_mg": 1000.0}}) == {}


def test_the_artifact_holds_what_ml_reads(artifact):
    assert artifact["model_version"] == MODEL_VERSION
    assert artifact["target_columns"] == TARGET_COLUMNS
    for key in ("feature_spec", "family_estimates", "yield_model", "fat_model", "study_noise",
                "cooking_vectors", "family_retention", "yield_factors", "raw_index",
                "usual_methods", "absorption_factors", "example_support", "published_yields", "example_support_reference",
                "benchmark", "self_check"):
        assert key in artifact, key


def test_the_artifact_serves_the_yields_of_knowledge_and_of_the_studies(artifact):
    assert artifact["yield_factors"]["grain_0"]["boiled"] == pytest.approx(2.8)
    assert "grilled" in artifact["yield_factors"]["meat_0"]


def test_published_yields_add_the_estimate_where_a_food_has_no_yield(artifact):
    published = artifact["published_yields"]

    # ostrich has a raw profile and no yield: it gets the estimate of meats, where meats are studied.
    assert "ostrich" not in artifact["yield_factors"]
    assert published["ostrich"]["grilled"] == pytest.approx(
        cook(artifact, "ostrich", "grilled", "meat", artifact["raw_index"]["ostrich"]).yield_factor, abs=1e-4,
    )
    assert "sugar" not in published  # nobody studied its group: nothing to publish
    assert published["grain_0"]["boiled"] == artifact["yield_factors"]["grain_0"]["boiled"]


def test_an_app_reading_the_published_yields_converts_like_the_model(artifact):
    from pipeline.cooking import COOKING_METHODS, resolve_yield

    data = catalogue()
    for ingredient_id, raw in artifact["raw_index"].items():
        group = (data.ingredients.get(ingredient_id) or {}).get("food_group") or "other"
        for method in COOKING_METHODS:
            resolved = resolve_yield(artifact["published_yields"].get(ingredient_id, {}), method)
            app_factor = resolved[0] if resolved else 1.0
            served = cook(artifact, ingredient_id, method, group, raw).yield_factor
            assert app_factor == pytest.approx(served, abs=1e-4), (ingredient_id, method)


def test_the_artifact_names_the_usual_cooking_method_of_a_food():
    data = catalogue()
    ingredients = {
        **data.ingredients,
        "meat_0": {"food_group": "meat", "typical_state": "grilled"},
        "sugar": {"food_group": "sweetener", "typical_state": "raw"},
    }

    built = build_artifact(data._replace(ingredients=ingredients))

    assert built["usual_methods"] == {"meat_0": "grilled"}
    assert cook(built, "meat_0", "cooked", "meat", data.profiles["meat_0"]).method == "grilled"


def test_a_vegetable_without_a_usual_method_is_answered_boiled():
    data = catalogue(meats=20)
    ingredients = {**data.ingredients, "meat_0": {"food_group": "vegetable"},
                   "meat_1": {"food_group": "vegetable", "typical_state": "raw"},
                   "meat_2": {"food_group": "vegetable", "typical_state": "fried"}}

    built = build_artifact(data._replace(ingredients=ingredients))

    assert built["usual_methods"] == {"meat_0": "boiled", "meat_1": "boiled", "meat_2": "fried"}


def test_absorption_factors_are_copied_from_the_catalogue():
    data = catalogue()
    ingredients = {**data.ingredients, "grain_0": {"food_group": "cereal", "absorption_factors": {"iron_mg": 0.1}}}

    built = build_artifact(data._replace(ingredients=ingredients))

    assert built["absorption_factors"] == {"grain_0": {"iron_mg": 0.1}}


def test_self_check_cases_replay_to_the_same_answer(artifact):
    cases = artifact["self_check"]

    assert {bool(artifact["cooking_vectors"].get(c["ingredient_id"], {}).get(c["method"], {}).get("studies"))
            for c in cases} == {True, False}
    for case in cases:
        cooked = cook(artifact, case["ingredient_id"], case["method"], case["food_group"], case["raw"])
        assert cooked.per_raw == case["per_raw"]
        assert cooked.yield_factor == case["yield_factor"]


def test_without_any_studied_pair_there_is_no_artifact():
    data = catalogue()

    with pytest.raises(RuntimeError, match="No studied"):
        build_artifact(data._replace(studies={}, studied_yields={}))


def test_training_pairs_say_what_the_model_answers_and_on_what_basis(artifact):
    rows = training_pairs(artifact, catalogue())

    assert len(rows) == len(artifact["raw_index"]) * len(COOKING_METHODS)
    by_key = {(row["food_name"], row["cooking_method"]): row for row in rows}

    studied = by_key[("meat_0", "grilled")]
    assert (studied["source"], studied["is_theoretical"], studied["food_group"]) == ("studied", False, "meat")
    assert studied["yield_f"] == pytest.approx(artifact["yield_factors"]["meat_0"]["grilled"])
    assert json.loads(studied["cooked_profile"])["protein_g"] == pytest.approx(21.0)

    estimated = by_key[("ostrich", "grilled")]
    assert (estimated["source"], estimated["is_theoretical"]) == ("estimated", True)
    assert 0.7 < estimated["yield_f"] < 0.85

    unknown = by_key[("sugar", "fried")]
    assert unknown["yield_f"] == 1.0 and unknown["is_theoretical"]
    assert json.loads(unknown["raw_profile"])["energy_kcal"] == 400.0
