"""pipeline.leaching: the weight of a vegetable cooked in water, and what it leaves there."""
from __future__ import annotations

import math

import pytest

from pipeline.cooking import cook
from pipeline.cooking_studies import Study
from pipeline.leaching import completed, is_fresh_vegetable, shares_kept, usual_shares
from pipeline.train import build_artifact, published_yields
from pipeline.transform import CookingData
from tests.synthetic import catalogue

RAW = {"energy_kcal": 40.0, "water_g": 88.0, "protein_g": 3.0, "fat_g": 0.4, "carbohydrates_g": 5.0, "fiber_g": 3.0}
USUAL_YIELD = 0.9


def _boiled(source: str, share: float, own_raw: bool = True) -> Study:
    """A table's boiled row that holds `share` of the dry matter in 90 g. Its dry matter says 1.2."""
    cooked = {
        "energy_kcal": 40.0 * share / USUAL_YIELD, "water_g": 91.0, "protein_g": 3.0 * share / USUAL_YIELD,
        "fat_g": 0.4, "carbohydrates_g": 5.0 * share / USUAL_YIELD, "fiber_g": 3.0 * share / USUAL_YIELD,
    }
    return Study(source, 1.2, 0.4, 0.4, cooked, RAW, own_raw)


def _with_vegetables() -> CookingData:
    """Ten vegetables somebody weighed boiled, and broccoli that only two tables describe."""
    data = catalogue()
    weighed = [f"vegetable_{i}" for i in range(10)]
    slugs = [*weighed, "broccoli", "unstudied"]
    return data._replace(
        ingredients={**data.ingredients, **{slug: {"food_group": "vegetable"} for slug in slugs}},
        profiles={**data.profiles, **{slug: RAW for slug in slugs}},
        studies={**data.studies, **{(slug, "boiled"): [_boiled("bls", 0.8)] for slug in weighed},
                 ("broccoli", "boiled"): [_boiled("bls", 0.6), _boiled("ciqual", 0.7)]},
        yields={**data.yields, **{slug: {"boiled": USUAL_YIELD} for slug in weighed}},
        studied_yields={**data.studied_yields, **{(slug, "boiled"): USUAL_YIELD for slug in weighed}},
        fresh_vegetables=frozenset(slugs),
    )


@pytest.fixture(scope="module")
def data() -> CookingData:
    return _with_vegetables()


@pytest.fixture(scope="module")
def artifact(data) -> dict:
    return build_artifact(data)


def test_only_a_vegetable_full_of_water_is_fresh():
    assert is_fresh_vegetable("vegetable", RAW)
    assert not is_fresh_vegetable("vegetable", {**RAW, "water_g": 10.0})
    assert not is_fresh_vegetable("legume", RAW)


def test_shares_kept_are_capped_per_table_then_averaged():
    kept = shares_kept([_boiled("bls", 0.6), _boiled("ciqual", 1.4)], USUAL_YIELD)

    assert kept["protein_g"] == pytest.approx(0.8)


def test_a_cooked_row_without_a_raw_row_of_its_table_says_nothing_of_the_losses():
    assert shares_kept([_boiled("ciqual", 0.6, own_raw=False)], USUAL_YIELD) == {}


def test_the_usual_share_needs_enough_foods_and_serves_the_nearest_method():
    usual = usual_shares([("boiled", {"protein_g": 0.8})] * 3, min_foods=3)

    assert usual_shares([("boiled", {"protein_g": 0.8})] * 2, min_foods=3) == {}
    assert completed({"fiber_g": 0.5}, usual, "steamed") == {"protein_g": 0.8, "fiber_g": 0.5}


def test_the_dry_matter_does_not_say_what_a_boiled_vegetable_weighs(artifact):
    cooked = cook(artifact, "broccoli", "boiled", "vegetable", RAW)

    assert cooked.yield_factor == pytest.approx(USUAL_YIELD, abs=0.05)
    assert cooked.per_raw["protein_g"] == pytest.approx(3.0 * 0.65, rel=0.06)
    assert cooked.per_raw["energy_kcal"] < 34.0


def test_an_unstudied_vegetable_loses_the_usual_share_of_its_group(artifact):
    assert artifact["cooking_vectors"]["unstudied"]["boiled"]["kept"]["protein_g"] == pytest.approx(0.8, abs=0.01)


def test_foods_that_are_not_fresh_vegetables_lose_nothing(artifact):
    vectors = artifact["cooking_vectors"]

    assert not any("kept" in vector for vector in vectors.get("grain_0", {}).values())
    assert "kept" not in vectors["broccoli"].get("roasted", {})


def test_the_apps_get_the_estimated_weight_too(artifact, data):
    assert published_yields(artifact, data)["broccoli"]["boiled"] == pytest.approx(USUAL_YIELD, abs=0.05)


def test_the_self_check_replays_a_vegetable_that_loses_dry_matter(artifact):
    vectors = artifact["cooking_vectors"]
    cases = [c for c in artifact["self_check"] if "kept" in vectors.get(c["ingredient_id"], {}).get(c["method"], {})]

    assert cases and all(math.isfinite(case["per_raw"]["energy_kcal"]) for case in cases)


@pytest.fixture(scope="module")
def with_a_shape(data) -> dict:
    """Broccoli florets are broccoli in another shape: nobody studied them on their own."""
    return build_artifact(data._replace(
        ingredients={**data.ingredients, "florets": {"food_group": "vegetable", "extends": "broccoli"}},
        profiles={**data.profiles, "florets": RAW},
        fresh_vegetables=data.fresh_vegetables | {"florets"},
        retentions={**data.retentions, ("broccoli", "boiled"): {"vitamin_c_mg": 0.5}},
    ))


def test_a_shape_of_a_vegetable_is_cooked_as_the_vegetable_itself(with_a_shape):
    vectors = with_a_shape["cooking_vectors"]

    assert vectors["florets"]["boiled"] == vectors["broccoli"]["boiled"]
    assert vectors["florets"]["boiled"]["retention"] == {"vitamin_c_mg": 0.5}
    assert vectors["florets"]["steamed"] == vectors["broccoli"]["steamed"]


def test_cooked_without_a_method_is_published_as_boiled(artifact, data):
    published = published_yields(artifact, data)

    assert published["broccoli"]["cooked"] == published["broccoli"]["boiled"]
    assert "cooked" not in published["grain_0"]
