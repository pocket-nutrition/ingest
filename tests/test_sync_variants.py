"""Tests for pipeline.sync_variants — no DB, no network."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from pipeline.sync_variants import (
    _MCCANCE_REMAP,
    _USDA_COLS,
    _confidence_weighted_median,
    _row_to_nutrients,
    build_nutrient_lookup,
    sync_variants,
)
from pipeline.db import NUTRIENT_COLUMNS


class _AnyIngredient(dict):
    """A catalogue in which every id is an ingredient, without attributes."""

    def __contains__(self, key: object) -> bool:
        return True


@pytest.fixture(autouse=True)
def _no_ingredient_catalogue():
    """build_nutrient_lookup reads the catalogue from Redis; these tests have none unless they say so."""
    with patch("pipeline.sync_variants.fetch_ingredients", return_value=_AnyIngredient()):
        yield


# ---------------------------------------------------------------------------
# _row_to_nutrients
# ---------------------------------------------------------------------------

def test_row_to_nutrients_ciqual_renames_proteins_g():
    row = {
        "proteins_g": 23.1,
        "energy_kcal": 165.0,
        "fat_g": 3.6,
        "carbohydrates_g": 0.0,
    }
    result = _row_to_nutrients(row, {"proteins_g": "protein_g"})
    assert result["protein_g"] == pytest.approx(23.1)
    assert result["energy_kcal"] == pytest.approx(165.0)
    assert result.get("proteins_g") is None  # original key must not appear in output


def test_row_to_nutrients_mccance_renames_carbohydrate_and_fibre():
    row = {
        "carbohydrate_g": 12.5,
        "fibre_g": 2.1,
        "protein_g": 5.0,
        "energy_kcal": 80.0,
    }
    result = _row_to_nutrients(row, _MCCANCE_REMAP)
    assert result["carbohydrates_g"] == pytest.approx(12.5)
    assert result["fiber_g"] == pytest.approx(2.1)
    assert result["protein_g"] == pytest.approx(5.0)


def test_row_to_nutrients_usda_nulls_unavailable_cols():
    row = {"energy_kcal": 200.0, "protein_g": 10.0, "fat_g": 5.0,
           "carbohydrates_g": 20.0, "fiber_g": 1.0, "sodium_mg": 50.0}
    result = _row_to_nutrients(row, {}, available=_USDA_COLS)
    assert result["energy_kcal"] == pytest.approx(200.0)
    assert result["protein_g"] == pytest.approx(10.0)
    # Columns not in USDA_COLS must be None
    assert result["calcium_mg"] is None
    assert result["vitamin_c_mg"] is None
    assert result["sugars_g"] is None


def test_row_to_nutrients_returns_all_nutrient_columns():
    result = _row_to_nutrients({}, {})
    assert set(result.keys()) == set(NUTRIENT_COLUMNS)


# ---------------------------------------------------------------------------
# build_nutrient_lookup — happy paths
# ---------------------------------------------------------------------------

def _make_session(source_row: dict | None = None):
    """Return a mock SQLAlchemy Session whose execute().mappings().first() returns source_row."""
    mock_result = MagicMock()
    mock_result.mappings.return_value.first.return_value = source_row
    session = MagicMock()
    session.execute.return_value = mock_result
    return session


def test_build_nutrient_lookup_returns_nutrients_for_ciqual_mapping():
    mapping = {
        "source": "ciqual",
        "source_id": "20001",
        "canonical_ingredient_id": "chicken_breast",
        "label": None,
    }
    ciqual_row = {
        "alim_code": 20001,
        "proteins_g": 23.1,
        "energy_kcal": 165.0,
        "fat_g": 3.6,
        "carbohydrates_g": 0.0,
        **{col: None for col in NUTRIENT_COLUMNS if col not in ("energy_kcal", "fat_g", "carbohydrates_g")},
    }

    session = _make_session(ciqual_row)

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=[mapping]),
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
    ):
        result = build_nutrient_lookup()

    assert "chicken_breast" in result
    assert result["chicken_breast"]["energy_kcal"] == pytest.approx(165.0)
    assert result["chicken_breast"]["fat_g"] == pytest.approx(3.6)
    # Session used only for reading
    session.commit.assert_not_called()
    session.close.assert_called_once()


def test_build_nutrient_lookup_reads_bls_rows_with_mccance_column_names():
    mapping = {
        "source": "bls",
        "source_id": "G680100",
        "canonical_ingredient_id": "daikon",
        "label": "Radish raw",
    }
    bls_row = {
        "bls_code": "G680100",
        "energy_kcal": 18.0,
        "protein_g": 1.0,
        "carbohydrate_g": 2.4,
        "fibre_g": 2.5,
    }

    session = _make_session(bls_row)

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=[mapping]),
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
    ):
        result = build_nutrient_lookup()

    assert result["daikon"]["energy_kcal"] == pytest.approx(18.0)
    assert result["daikon"]["carbohydrates_g"] == pytest.approx(2.4)
    assert result["daikon"]["fiber_g"] == pytest.approx(2.5)


def test_build_nutrient_lookup_reads_a_national_table_of_the_efsa_snapshot():
    mapping = {
        "source": "nevo",
        "source_id": "71",
        "canonical_ingredient_id": "carrot",
        "label": "Carrot raw av",
    }
    efsa_row = {
        "dataset": "nevo",
        "food_code": "71",
        "energy_kcal": 32.0,
        "carbohydrate_g": 5.3,
        "fibre_g": 2.9,
        "sodium_mg": 28.0,
    }
    session = _make_session(efsa_row)

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=[mapping]),
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
    ):
        result = build_nutrient_lookup()

    assert result["carrot"]["energy_kcal"] == pytest.approx(32.0)
    assert result["carrot"]["carbohydrates_g"] == pytest.approx(5.3)
    assert result["carrot"]["fiber_g"] == pytest.approx(2.9)
    assert session.execute.call_args.args[1] == {"dataset": "nevo", "code": "71"}


def test_a_table_without_energy_still_gives_its_other_nutrients_to_the_median():
    # Frida publishes no energy: the energy comes from the other source, the protein from both
    # (weighted median: the heavier row wins a tie of two).
    with_energy = ({"energy_kcal": 30.0, "protein_g": 0.8}, 0.9)
    without_energy = ({"energy_kcal": None, "protein_g": 0.6}, 0.8)

    merged = _confidence_weighted_median([without_energy, with_energy])

    assert merged["energy_kcal"] == pytest.approx(30.0)
    assert merged["protein_g"] == pytest.approx(0.8)


def test_every_national_table_of_the_efsa_snapshot_has_a_fetcher():
    from pipeline.sync_variants import _EFSA_FCDB_SOURCES, _SOURCE_FETCHERS, _SOURCE_PRIORITY

    assert set(_EFSA_FCDB_SOURCES) <= set(_SOURCE_FETCHERS)
    assert set(_EFSA_FCDB_SOURCES) <= set(_SOURCE_PRIORITY)


def test_build_nutrient_lookup_skips_unknown_source():
    mapping = {
        "source": "unknown_db",
        "source_id": "99",
        "canonical_ingredient_id": "mystery_food",
    }
    session = _make_session(None)

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=[mapping]),
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
    ):
        result = build_nutrient_lookup()

    assert result == {}
    session.execute.assert_not_called()
    session.commit.assert_not_called()


def test_build_nutrient_lookup_skips_when_source_row_missing():
    mapping = {
        "source": "ciqual",
        "source_id": "99999",
        "canonical_ingredient_id": "ghost_food",
    }
    session = _make_session(None)  # source table returns nothing

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=[mapping]),
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
    ):
        result = build_nutrient_lookup()

    assert result == {}
    # One execute: SELECT from ciqual_foods (returns None → skip)
    assert session.execute.call_count == 1
    session.commit.assert_not_called()


def test_build_nutrient_lookup_returns_empty_when_no_mappings():
    session = _make_session(None)

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=[]),
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
    ):
        result = build_nutrient_lookup()

    assert result == {}
    session.execute.assert_not_called()


def test_build_nutrient_lookup_closes_session_on_db_error():
    mapping = {
        "source": "ciqual",
        "source_id": "20001",
        "canonical_ingredient_id": "chicken_breast",
    }
    session = MagicMock()
    session.execute.side_effect = RuntimeError("DB down")

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=[mapping]),
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
        pytest.raises(RuntimeError),
    ):
        build_nutrient_lookup()

    session.close.assert_called_once()
    session.commit.assert_not_called()


def test_sync_variants_is_noop():
    """sync_variants is a compatibility shim; it must not perform any DB or ES I/O."""
    session = MagicMock()
    with (
        patch("pipeline.sync_variants.fetch_mappings") as mock_fetch,
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
    ):
        sync_variants()

    mock_fetch.assert_not_called()
    session.execute.assert_not_called()


# ---------------------------------------------------------------------------
# fetch_mappings (knowledge_store integration)
# ---------------------------------------------------------------------------

def test_fetch_mappings_filters_unlinked():
    from pipeline.knowledge_store import fetch_mappings

    linked = {"source": "ciqual", "source_id": "1", "canonical_ingredient_id": "apple"}
    unlinked = {"source": "ciqual", "source_id": "2", "canonical_ingredient_id": None}

    mock_r = MagicMock()
    mock_r.scan.side_effect = [(0, ["knowledge:mapping:ciqual:1", "knowledge:mapping:ciqual:2"])]
    mock_r.mget.return_value = [json.dumps(linked), json.dumps(unlinked)]

    with patch("pipeline.knowledge_store._r", return_value=mock_r):
        result = fetch_mappings()

    assert len(result) == 1
    assert result[0]["canonical_ingredient_id"] == "apple"


# ---------------------------------------------------------------------------
# _confidence_weighted_median
# ---------------------------------------------------------------------------

def test_confidence_weighted_median_single_candidate():
    nutrients = {"energy_kcal": 89.0, "protein_g": 1.1, "fat_g": 0.3}
    result = _confidence_weighted_median([(nutrients, 1.0)])
    assert result["energy_kcal"] == pytest.approx(89.0)
    assert result["protein_g"] == pytest.approx(1.1)


def test_confidence_weighted_median_omits_none_columns():
    nutrients = {"energy_kcal": 89.0, "protein_g": None}
    result = _confidence_weighted_median([(nutrients, 1.0)])
    assert "energy_kcal" in result
    assert "protein_g" not in result


def test_confidence_weighted_median_equal_weights_picks_median():
    # Three values: 80, 90, 100 — equal weights → median is 90
    candidates = [
        ({"energy_kcal": 80.0}, 1.0),
        ({"energy_kcal": 100.0}, 1.0),
        ({"energy_kcal": 90.0}, 1.0),
    ]
    result = _confidence_weighted_median(candidates)
    assert result["energy_kcal"] == pytest.approx(90.0)


def test_confidence_weighted_median_high_confidence_pulls_toward_high_value():
    # 80 weight=1, 200 weight=9 → cumulative tips at 200
    candidates = [
        ({"energy_kcal": 80.0}, 1.0),
        ({"energy_kcal": 200.0}, 9.0),
    ]
    result = _confidence_weighted_median(candidates)
    assert result["energy_kcal"] == pytest.approx(200.0)


# ---------------------------------------------------------------------------
# build_nutrient_lookup — cooking_method filtering and median aggregation
# ---------------------------------------------------------------------------

def _lookup_with(mappings: list[dict]) -> dict:
    """Run build_nutrient_lookup with each source returning energy = its source_id."""
    def fetch(_session, source_id):
        return {"energy_kcal": float(source_id)}

    fetchers = {"ciqual": fetch}
    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=mappings),
        patch("pipeline.sync_variants.SessionLocal", return_value=MagicMock()),
        patch.dict("pipeline.sync_variants._SOURCE_FETCHERS", fetchers, clear=True),
    ):
        return build_nutrient_lookup()


def test_rows_mapped_to_something_that_is_not_an_ingredient_are_left_out():
    """Curators file the dishes of a table under "_composite": that is not a food to profile."""
    mappings = [
        {"source": "ciqual", "source_id": "89", "canonical_ingredient_id": "banana", "cooking_method": "raw"},
        {"source": "ciqual", "source_id": "25000", "canonical_ingredient_id": "_composite", "cooking_method": "raw"},
    ]
    with patch("pipeline.sync_variants.fetch_ingredients", return_value={"banana": {}}):
        result = _lookup_with(mappings)

    assert set(result) == {"banana"}


def test_build_nutrient_lookup_excludes_non_raw_mappings():
    """A mapping with cooking_method='dried' must not contribute to the raw profile."""
    result = _lookup_with([
        {"source": "ciqual", "source_id": "89", "canonical_ingredient_id": "banana", "cooking_method": "raw"},
        {"source": "ciqual", "source_id": "350", "canonical_ingredient_id": "banana", "cooking_method": "dried"},
    ])

    assert result["banana"]["energy_kcal"] == pytest.approx(89.0)


def test_build_nutrient_lookup_falls_back_to_dry_when_no_raw_mapping():
    """Shelf-stable foods (rolled oats, pasta, lentils) are only mapped as 'dry' — the uncooked,
    as-sold state. Without a raw mapping, the dry one is their starting profile."""
    dry_mapping = {
        "source": "ciqual", "source_id": "9311",
        "canonical_ingredient_id": "rolled_oat",
        "cooking_method": "dry", "confidence": 0.95,
    }
    session = _make_session({"proteins_g": 13.5, "energy_kcal": 371.0, "fat_g": 7.0,
                             "carbohydrates_g": 58.7})

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=[dry_mapping]),
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
    ):
        result = build_nutrient_lookup()

    assert result["rolled_oat"]["energy_kcal"] == pytest.approx(371.0)


def test_build_nutrient_lookup_ignores_dry_when_raw_mapping_exists():
    """A fresh ingredient with both raw and dry mappings keeps the raw profile only."""
    result = _lookup_with([
        {"source": "ciqual", "source_id": "89", "canonical_ingredient_id": "banana", "cooking_method": "raw"},
        {"source": "ciqual", "source_id": "350", "canonical_ingredient_id": "banana", "cooking_method": "dry"},
    ])

    assert result["banana"]["energy_kcal"] == pytest.approx(89.0)


def test_rows_by_ingredient_keep_the_cooked_rows_with_their_state():
    from pipeline.sync_variants import load_rows_by_ingredient, state_profile

    def fetch(_session, source_id):
        return {"energy_kcal": float(source_id)}

    mappings = [
        {"source": "ciqual", "source_id": "41", "canonical_ingredient_id": "carrot"},
        {"source": "ciqual", "source_id": "30", "canonical_ingredient_id": "carrot", "cooking_method": "boiled"},
        {"source": "bls", "source_id": "28", "canonical_ingredient_id": "carrot", "cooking_method": "boiled"},
    ]
    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=mappings),
        patch("pipeline.sync_variants.SessionLocal", return_value=MagicMock()),
        patch.dict("pipeline.sync_variants._SOURCE_FETCHERS", {"ciqual": fetch, "bls": fetch}, clear=True),
    ):
        rows = load_rows_by_ingredient()["carrot"]

    assert sorted((row.state, row.source) for row in rows) == [
        ("boiled", "bls"), ("boiled", "ciqual"), ("raw", "ciqual"),
    ]
    assert state_profile(rows, "boiled", "bls") == {"energy_kcal": 28.0}
    assert state_profile(rows, "steamed") is None


def test_build_nutrient_lookup_aggregates_multiple_raw_sources():
    """Two raw mappings → values are merged via confidence-weighted median."""
    mapping_a = {
        "source": "ciqual", "source_id": "1",
        "canonical_ingredient_id": "apple",
        "cooking_method": "raw", "confidence": 1.0,
    }
    mapping_b = {
        "source": "mccance", "source_id": "2",
        "canonical_ingredient_id": "apple",
        "cooking_method": "raw", "confidence": 1.0,
    }

    def _mock_execute(stmt, params=None):
        mock_result = MagicMock()
        if "ciqual" in str(stmt):
            mock_result.mappings.return_value.first.return_value = {
                "proteins_g": 0.3, "energy_kcal": 52.0, "fat_g": 0.2,
                "carbohydrates_g": 14.0,
            }
        else:
            mock_result.mappings.return_value.first.return_value = {
                "protein_g": 0.3, "energy_kcal": 56.0, "fat_g": 0.1,
                "carbohydrates_g": 15.0,
            }
        return mock_result

    session = MagicMock()
    session.execute.side_effect = _mock_execute

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=[mapping_a, mapping_b]),
        patch("pipeline.sync_variants.SessionLocal", return_value=session),
    ):
        result = build_nutrient_lookup()

    assert "apple" in result
    # Median of [52, 56] with equal weights → 52 (first value >= 50% cumulative)
    assert result["apple"]["energy_kcal"] == pytest.approx(52.0)


def test_fetch_mappings_empty_redis():
    from pipeline.knowledge_store import fetch_mappings

    mock_r = MagicMock()
    mock_r.scan.side_effect = [(0, [])]

    with patch("pipeline.knowledge_store._r", return_value=mock_r):
        result = fetch_mappings()

    assert result == []


# ---------------------------------------------------------------------------
# FNDDS is not a source
# ---------------------------------------------------------------------------

def test_fndds_rows_give_no_profile():
    """FNDDS foods are recipes computed from other tables: potato chips are not a raw potato."""
    from pipeline.sync_variants import _SOURCE_FETCHERS

    assert "usda" not in _SOURCE_FETCHERS
    assert {"usda_foundation", "usda_sr"} <= set(_SOURCE_FETCHERS)


def test_a_food_that_extends_another_has_its_profile():
    ingredients = {"pasta": {}, "spaghetti": {"extends": "pasta"}}
    with patch("pipeline.sync_variants.fetch_ingredients", return_value=ingredients):
        result = _lookup_with([{"source": "ciqual", "source_id": "346", "canonical_ingredient_id": "pasta"}])

    assert result["spaghetti"] == result["pasta"]


# ---------------------------------------------------------------------------
# One carbohydrate convention
# ---------------------------------------------------------------------------

def test_usda_total_carbohydrate_becomes_available_carbohydrate():
    from pipeline.sync_variants import _with_available_carbohydrate

    # Almonds, USDA: 21.6 g carbohydrate by difference, of which 12.5 g fibre.
    nutrients = _with_available_carbohydrate({"carbohydrates_g": 21.6, "fiber_g": 12.5}, fibre_free=False)

    assert nutrients["carbohydrates_g"] == pytest.approx(9.1)
    assert nutrients["fiber_g"] == 12.5


def test_usda_carbohydrate_without_a_fibre_value_is_left_out():
    from pipeline.sync_variants import _with_available_carbohydrate

    nutrients = _with_available_carbohydrate({"carbohydrates_g": 7.0, "fiber_g": None, "protein_g": 2.0}, fibre_free=False)

    assert nutrients["carbohydrates_g"] is None
    assert nutrients["protein_g"] == 2.0


def test_usda_carbohydrate_of_a_food_without_fibre_is_kept_as_it_is():
    from pipeline.sync_variants import _with_available_carbohydrate

    # Yogurt: lactose, and no fibre value in the row because milk has none.
    nutrients = _with_available_carbohydrate({"carbohydrates_g": 4.7, "fiber_g": float("nan")}, fibre_free=True)

    assert nutrients["carbohydrates_g"] == 4.7


def test_usda_zero_carbohydrate_stays_zero_without_a_fibre_value():
    from pipeline.sync_variants import _with_available_carbohydrate

    assert _with_available_carbohydrate({"carbohydrates_g": 0.0, "fiber_g": None}, fibre_free=False)["carbohydrates_g"] == 0.0


def test_available_carbohydrate_never_goes_below_zero():
    from pipeline.sync_variants import _with_available_carbohydrate

    assert _with_available_carbohydrate({"carbohydrates_g": 2.0, "fiber_g": 2.4}, fibre_free=False)["carbohydrates_g"] == 0.0


def _carbohydrate_lookup(mappings: list[dict], food_group: str) -> dict:
    def usda(_session, _source_id):
        return {"carbohydrates_g": 21.6, "fiber_g": 12.5}

    def ciqual(_session, _source_id):
        return {"carbohydrates_g": 8.0, "fiber_g": 9.9}

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=mappings),
        patch("pipeline.sync_variants.fetch_ingredients", return_value={"almond": {"food_group": food_group}}),
        patch("pipeline.sync_variants.SessionLocal", return_value=MagicMock()),
        patch.dict("pipeline.sync_variants._SOURCE_FETCHERS", {"usda_sr": usda, "ciqual": ciqual}, clear=True),
    ):
        return build_nutrient_lookup()


def test_profile_of_a_usda_only_ingredient_carries_available_carbohydrate():
    result = _carbohydrate_lookup(
        [{"source": "usda_sr", "source_id": "1", "canonical_ingredient_id": "almond"}], "nut_seed")

    assert result["almond"]["carbohydrates_g"] == pytest.approx(9.1)


def test_european_rows_are_not_converted():
    result = _carbohydrate_lookup(
        [{"source": "ciqual", "source_id": "1", "canonical_ingredient_id": "almond"}], "nut_seed")

    assert result["almond"]["carbohydrates_g"] == pytest.approx(8.0)


def _fibreless_usda_lookup(mappings: list[dict]) -> dict:
    def usda(_session, _source_id):
        return {"carbohydrates_g": 60.0, "fiber_g": None, "protein_g": 21.0}

    def ciqual(_session, _source_id):
        return {"carbohydrates_g": 41.0, "fiber_g": 15.0}

    with (
        patch("pipeline.sync_variants.fetch_mappings", return_value=mappings),
        patch("pipeline.sync_variants.fetch_ingredients", return_value={"black_eyed_pea": {"food_group": "legume"}}),
        patch("pipeline.sync_variants.SessionLocal", return_value=MagicMock()),
        patch.dict("pipeline.sync_variants._SOURCE_FETCHERS", {"usda_sr": usda, "ciqual": ciqual}, clear=True),
    ):
        return build_nutrient_lookup()


def test_total_carbohydrate_is_the_last_resort_when_no_row_gives_the_available_one():
    # Black-eyed peas: one USDA row, no fibre value. Without a fallback the profile had no
    # carbohydrate at all and the API answered 0 g for a food that holds 60.
    result = _fibreless_usda_lookup(
        [{"source": "usda_sr", "source_id": "1", "canonical_ingredient_id": "black_eyed_pea"}])

    assert result["black_eyed_pea"]["carbohydrates_g"] == 60.0
    assert result["black_eyed_pea"]["protein_g"] == 21.0


def test_total_carbohydrate_gives_way_to_a_row_with_the_available_one():
    result = _fibreless_usda_lookup([
        {"source": "usda_sr", "source_id": "1", "canonical_ingredient_id": "black_eyed_pea"},
        {"source": "ciqual", "source_id": "2", "canonical_ingredient_id": "black_eyed_pea"},
    ])

    assert result["black_eyed_pea"]["carbohydrates_g"] == 41.0


def test_the_fallback_value_never_shows_in_a_profile():
    result = _fibreless_usda_lookup(
        [{"source": "usda_sr", "source_id": "1", "canonical_ingredient_id": "black_eyed_pea"}])

    assert set(result["black_eyed_pea"]) == {"carbohydrates_g", "protein_g"}
