"""Alcohol from the source tables to the search index and the cooked answer."""
from __future__ import annotations

import pytest

from pipeline.cooking import cook
from pipeline.db import NUTRIENT_COLUMNS
from pipeline.index_search import _MAPPING, _build_off_document, _ingredient_alcohol_vol_pct
from pipeline.sync_variants import (
    _ALCOHOL_SOURCES,
    _SOURCE_FETCHERS,
    _state_rows,
    base_profile,
)
from pipeline.train import TARGET_COLUMNS, build_artifact
from tests.synthetic import catalogue


class _Tables:
    """A session whose every table answers with the row registered for the queried id."""

    def __init__(self, rows: dict[str, dict]) -> None:
        self._rows = rows

    def execute(self, _statement, params: dict) -> "_Tables":
        self._row = self._rows.get(str(list(params.values())[-1]))
        return self

    def mappings(self) -> "_Tables":
        return self

    def first(self) -> dict | None:
        return self._row


def _profile(*rows: tuple[str, dict, float]) -> dict:
    """The raw profile merged from (source, row, confidence) triples."""
    session = _Tables({str(i): row for i, (_, row, _) in enumerate(rows)})
    mappings = [
        {"source": source, "source_id": str(i), "confidence": confidence, "cooking_method": "raw"}
        for i, (source, _, confidence) in enumerate(rows)
    ]
    return base_profile(_state_rows(session, mappings)) or {}


# --- which sources count -----------------------------------------------------

def test_every_source_but_usda_foundation_publishes_alcohol():
    assert _ALCOHOL_SOURCES == set(_SOURCE_FETCHERS) - {"usda_foundation"}


@pytest.mark.parametrize("source", sorted(_ALCOHOL_SOURCES))
def test_alcohol_is_read_from_each_source_that_publishes_it(source):
    assert _profile((source, {"energy_kcal": 40.0, "alcohol_g": 3.9}, 1.0))["alcohol_g"] == 3.9


def test_a_source_without_alcohol_never_counts_as_zero():
    wine = ("ciqual", {"energy_kcal": 80.0, "alcohol_g": 9.9}, 0.5)
    silent = ("usda_foundation", {"energy_kcal": 80.0, "alcohol_g": 0.0}, 1.0)

    assert _profile(wine, silent)["alcohol_g"] == 9.9
    assert "alcohol_g" not in _profile(silent)


def test_alcohol_is_merged_like_the_other_nutrients():
    rows = [("ciqual", {"alcohol_g": 2.4}, 0.9), ("bls", {"alcohol_g": 4.0}, 0.9), ("crea", {"alcohol_g": 7.7}, 0.8)]

    assert _profile(*rows)["alcohol_g"] == 4.0


def test_a_published_zero_stays_zero_and_a_missing_value_stays_unknown():
    assert _profile(("ciqual", {"alcohol_g": 0.0}, 1.0))["alcohol_g"] == 0.0
    assert "alcohol_g" not in _profile(("ciqual", {"alcohol_g": None, "energy_kcal": 1.0}, 1.0))


# --- % vol of a Knowledge ingredient -----------------------------------------

def test_vol_pct_comes_from_the_grams_and_the_density():
    states = {"raw": {"density_g_ml": 1.017}}

    assert _ingredient_alcohol_vol_pct({"alcohol_g": 3.9}, states) == pytest.approx(3.9 * 1.017 / 0.789, abs=0.01)


def test_vol_pct_uses_the_density_of_the_uncooked_food_only():
    assert _ingredient_alcohol_vol_pct({"alcohol_g": 10.0}, {"processed": {"density_g_ml": 0.99}}) == pytest.approx(12.55)
    assert _ingredient_alcohol_vol_pct({"alcohol_g": 10.0}, {"cooked": {"density_g_ml": 0.99}}) is None


@pytest.mark.parametrize("profile, states", [
    ({"alcohol_g": 3.9}, {}),
    ({"alcohol_g": 3.9}, {"raw": {"portion_g": 100.0}}),
    ({"alcohol_g": None}, {"raw": {"density_g_ml": 1.0}}),
    ({}, {"raw": {"density_g_ml": 1.0}}),
])
def test_vol_pct_is_unknown_without_a_density_or_an_alcohol_value(profile, states):
    assert _ingredient_alcohol_vol_pct(profile, states) is None


def test_vol_pct_of_a_drink_published_without_alcohol_is_zero():
    assert _ingredient_alcohol_vol_pct({"alcohol_g": 0.0}, {"raw": {"density_g_ml": 1.03}}) == 0.0


# --- Open Food Facts ---------------------------------------------------------

def test_an_open_food_facts_percentage_is_served_as_published_and_converted_to_grams():
    doc = _build_off_document({"code": "5410693100553", "product_name": "Tripel", "alcohol_vol_pct": 8.4})

    assert doc["alcohol_vol_pct"] == 8.4
    assert doc["alcohol_g"] * 7.5 == pytest.approx(49.7, abs=0.05)  # a 750 ml bottle


def test_an_open_food_facts_product_without_alcohol_information_has_none():
    doc = _build_off_document({"code": "1", "product_name": "Bread", "alcohol_vol_pct": None})

    assert doc["alcohol_vol_pct"] is None
    assert doc["alcohol_g"] is None


def test_the_off_query_reads_the_percentage():
    from unittest.mock import MagicMock, patch

    from pipeline.index_search import _stream_off_products_from_db

    session = MagicMock()
    session.execute.return_value.mappings.return_value.all.return_value = []
    with patch("pipeline.index_search.SessionLocal", return_value=session):
        list(_stream_off_products_from_db())

    assert "alcohol_vol_pct" in str(session.execute.call_args.args[0])


def test_the_index_maps_both_fields_as_numbers():
    properties = _MAPPING["mappings"]["properties"]

    assert properties["alcohol_g"] == {"type": "float"}
    assert properties["alcohol_vol_pct"] == {"type": "float"}


# --- cooking -----------------------------------------------------------------

@pytest.fixture(scope="module")
def artifact() -> dict:
    return build_artifact(catalogue())


def test_alcohol_is_one_of_the_nutrients_the_model_answers():
    assert "alcohol_g" in NUTRIENT_COLUMNS
    assert "alcohol_g" in TARGET_COLUMNS


def test_cooking_leaves_alcohol_as_it_is_until_knowledge_says_otherwise(artifact):
    wine = {"energy_kcal": 80.0, "water_g": 87.0, "alcohol_g": 9.9}

    assert cook(artifact, "wine", "boiled", "alcohol", wine).per_raw["alcohol_g"] == 9.9


def test_an_alcohol_retention_in_knowledge_applies_without_a_code_change():
    data = catalogue()
    pair = ("meat_0", "grilled")
    built = build_artifact(data._replace(retentions={pair: {"alcohol_g": 0.4}}))
    raw = {**data.profiles["meat_0"], "alcohol_g": 10.0}

    assert cook(built, *pair, "meat", raw).per_raw["alcohol_g"] == pytest.approx(4.0)
