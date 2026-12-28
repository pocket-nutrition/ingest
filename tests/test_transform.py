"""pipeline.transform: gathering what is known about cooking."""
from __future__ import annotations

import pytest

from pipeline.sync_variants import StateRow
from pipeline.transform import assemble

RAW = {"energy_kcal": 120.0, "water_g": 75.0, "protein_g": 20.0, "fat_g": 5.0}
COOKED = {"energy_kcal": 150.0, "water_g": 68.75, "protein_g": 25.0, "fat_g": 6.25}


def _rows(raw: dict = RAW) -> list[StateRow]:
    return [StateRow("raw", "ciqual", raw, 0.9), StateRow("grilled", "ciqual", COOKED, 0.9)]


def test_the_tables_rows_make_studies_and_a_yield_to_learn_from():
    data = assemble({"beef": {"food_group": "meat"}}, [], {"beef": _rows()})

    assert data.profiles["beef"]["energy_kcal"] == 120.0
    assert [study.source for study in data.studies[("beef", "grilled")]] == ["ciqual"]
    assert data.studied_yields == {("beef", "grilled"): pytest.approx(0.8)}
    assert data.yields == {}


def test_a_yield_of_knowledge_is_served_and_learned_from():
    relationship = {"raw_id": "beef", "cooking_method": "grilled", "yield_factor": 0.7, "source": "usda_ah102",
                    "nutrient_retention": {"vitamin_c_mg": 0.6}}

    data = assemble({"beef": {}}, [relationship], {"beef": _rows()})

    assert data.yields == {"beef": {"grilled": 0.7}}
    assert data.studied_yields[("beef", "grilled")] == 0.7
    assert data.retentions == {("beef", "grilled"): {"vitamin_c_mg": 0.6}}
    assert data.studied_retentions == {("beef", "grilled")}


def test_a_yield_a_variant_inherits_is_served_but_teaches_nothing():
    inherited = {"raw_id": "beef_cheek", "cooking_method": "boiled", "yield_factor": 0.6, "source": "variant",
                 "nutrient_retention": {"vitamin_c_mg": 0.6}}

    data = assemble({"beef_cheek": {}}, [inherited], {})

    assert data.yields == {"beef_cheek": {"boiled": 0.6}}
    assert data.studied_yields == {}
    assert ("beef_cheek", "boiled") in data.retentions
    assert data.studied_retentions == frozenset()


def test_a_food_without_energy_has_no_study():
    # The food is not answered, its cooked rows would teach nothing.
    data = assemble({"x": {}}, [], {"x": _rows({"water_g": 75.0, "protein_g": 20.0, "fat_g": 5.0})})

    assert data.studies == {}


def test_a_relationship_without_a_yield_gives_its_retention_only():
    # The file stays for its retentions, the yield comes from the table rows.
    relationship = {"raw_id": "beef", "cooking_method": "grilled", "source": "bls_pair",
                    "nutrient_retention": {"vitamin_c_mg": 0.6}}

    data = assemble({"beef": {}}, [relationship], {"beef": _rows()})

    assert data.yields == {}
    assert data.studied_yields == {("beef", "grilled"): pytest.approx(0.8)}
    assert data.retentions == {("beef", "grilled"): {"vitamin_c_mg": 0.6}}
    assert data.studied_retentions == {("beef", "grilled")}
