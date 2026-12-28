"""Unit tests for the v2 pipeline helpers (no DB, no network)."""
import json
from unittest.mock import MagicMock, patch

import pytest

from pipeline.utils import (
    _missing,
    impute_water_g,
    normalize_to_raw_basis,
    slugify,
)


# ---------------------------------------------------------------------------
# utils
# ---------------------------------------------------------------------------

def test_slugify_basic():
    assert slugify("Poulet, filet") == "poulet_filet"


def test_slugify_accents():
    assert slugify("bœuf, haché") == "boeuf_hache"


def test_slugify_ligature():
    assert slugify("épinards") == "epinards"


@pytest.mark.parametrize("apostrophe", ["'", "\u2019", "\u2018", "\u201b", "\u02bc", "\u2032"])
def test_slugify_reads_every_apostrophe_the_same(apostrophe):
    assert slugify(f"farine de malt d{apostrophe}orge") == "farine_de_malt_d_orge"


def test_slugify_length_cap():
    long_name = "a" * 200
    assert len(slugify(long_name)) == 128


def test_impute_water_g_basic():
    result = impute_water_g(20.0, 5.0, 10.0, 2.0)
    assert result == pytest.approx(63.0)


def test_impute_water_g_clamped():
    result = impute_water_g(0.0, 0.0, 0.0, 0.0)
    assert result == pytest.approx(100.0)


def test_impute_water_g_none_input():
    assert impute_water_g(None, 5.0, 10.0) is None


def test_normalize_to_raw_basis():
    profile = {"energy_kcal": 200.0, "protein_g": 30.0, "fat_g": None}
    result = normalize_to_raw_basis(profile, 0.8)
    assert result["energy_kcal"] == pytest.approx(160.0)
    assert result["protein_g"] == pytest.approx(24.0)
    assert result["fat_g"] is None


# ---------------------------------------------------------------------------
# knowledge store
# ---------------------------------------------------------------------------

def test_fetch_relationships_returns_parsed_dicts():
    from pipeline.knowledge_store import fetch_relationships

    rel = {"raw_id": "chicken_breast", "cooking_method": "grilled", "yield_factor": 0.74}
    mock_r = MagicMock()
    mock_r.scan.side_effect = [(0, ["knowledge:relationship:chicken_breast:grilled"])]
    mock_r.mget.return_value = [json.dumps(rel)]

    with patch("pipeline.knowledge_store._r", return_value=mock_r):
        result = fetch_relationships()

    assert len(result) == 1
    assert result[0]["raw_id"] == "chicken_breast"
    assert result[0]["yield_factor"] == pytest.approx(0.74)


def test_fetch_relationships_empty_redis():
    from pipeline.knowledge_store import fetch_relationships

    mock_r = MagicMock()
    mock_r.scan.side_effect = [(0, [])]

    with patch("pipeline.knowledge_store._r", return_value=mock_r):
        result = fetch_relationships()

    assert result == []


def test_fetch_ingredients_returns_slug_dict():
    from pipeline.knowledge_store import fetch_ingredients

    ing = {"id": "chicken_breast", "food_group": "meat", "name_en": "Chicken breast"}
    mock_r = MagicMock()
    mock_r.scan.side_effect = [(0, ["knowledge:ingredient:chicken_breast"])]
    mock_r.mget.return_value = [json.dumps(ing)]

    with patch("pipeline.knowledge_store._r", return_value=mock_r):
        result = fetch_ingredients()

    assert "chicken_breast" in result
    assert result["chicken_breast"]["food_group"] == "meat"


def test_knowledge_yields_files_a_cooked_yield_under_the_typical_cooking_method():
    from pipeline.utils import knowledge_yields

    relationships = [
        {"raw_id": "rice", "cooking_method": "cooked", "yield_factor": 2.2286},
        {"raw_id": "carrot", "cooking_method": "cooked", "yield_factor": 0.85},
        {"raw_id": "cod", "cooking_method": "cooked", "yield_factor": 0.7},
        {"raw_id": "cod", "cooking_method": "steamed", "yield_factor": 0.77},
        {"raw_id": "beef", "cooking_method": "grilled", "yield_factor": None},
        {"raw_id": "lamb", "cooking_method": "roasted", "yield_factor": 0.7},
    ]
    ingredients = {
        "rice": {"typical_state": "boiled"},
        "carrot": {"typical_state": "raw"},
        "cod": {"typical_state": "steamed"},
        "lamb": {"typical_state": "roasted"},
    }

    assert knowledge_yields(relationships, ingredients) == {
        "rice": {"cooked": 2.2286, "boiled": 2.2286},  # Cooked = the default method
        "carrot": {"cooked": 0.85},  # raw by default: the cooked yield stays generic only
        # With a yield for its usual method, "cooked" is that yield
        "cod": {"cooked": 0.77, "steamed": 0.77},
        "lamb": {"roasted": 0.7},  # no "cooked" yield is made up
    }


def test_fetch_mappings_leaves_out_unlinked_and_ignored_rows_except_for_the_weight():
    from pipeline.knowledge_store import fetch_mappings

    mappings = [
        {"source": "bls", "source_id": "T204100", "canonical_ingredient_id": "cod"},
        {"source": "bls", "source_id": "T204152", "canonical_ingredient_id": "cod", "ignored": "weight gain"},
        {"source": "fineli", "source_id": "1", "canonical_ingredient_id": "leek", "ignored": "weight only: fried in oil."},
        {"source": "bls", "source_id": "X1", "canonical_ingredient_id": None},
    ]
    mock_r = MagicMock()
    mock_r.scan.side_effect = [(0, [f"knowledge:mapping:bls:{m['source_id']}" for m in mappings])]
    mock_r.mget.return_value = [json.dumps(m) for m in mappings]

    with patch("pipeline.knowledge_store._r", return_value=mock_r):
        result = fetch_mappings()

    assert [m["source_id"] for m in result] == ["T204100", "1"]
