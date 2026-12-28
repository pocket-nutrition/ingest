"""pipeline.cooking_studies: what a table's raw and cooked rows of a food say."""
from __future__ import annotations

import pytest

from pipeline.cooking_studies import deduce_yield, deduced_yield, fat_kept, studies_of, study_of
from pipeline.sync_variants import StateRow

RAW = {"energy_kcal": 120.0, "water_g": 75.0, "protein_g": 20.0, "fat_g": 5.0}
# The same food having lost a fifth of its weight in water: 20 g of dry matter in 80 g.
COOKED = {"energy_kcal": 150.0, "water_g": 68.75, "protein_g": 25.0, "fat_g": 6.25}


def _row(state: str, source: str, nutrients: dict) -> StateRow:
    return StateRow(state, source, nutrients, 0.9)


def test_yield_is_read_from_the_dry_matter_without_its_fat():
    assert deduce_yield(RAW, COOKED) == pytest.approx(0.8)


def test_yield_falls_back_on_protein_when_a_table_gives_no_water():
    raw = {"protein_g": 20.0, "fat_g": 5.0}
    cooked = {"protein_g": 25.0, "fat_g": 6.0}

    assert deduce_yield(raw, cooked) == pytest.approx(0.8)
    assert deduce_yield({"protein_g": 2.0}, {"protein_g": 2.5}) is None


def test_a_study_keeps_the_yield_and_the_fat_of_both_rows():
    study = study_of("ciqual", RAW, COOKED)

    assert study.yield_factor == pytest.approx(0.8)
    assert (study.fat_raw, study.fat_cooked) == (5.0, 6.25)
    assert study.cooked is COOKED


def test_rows_whose_weight_change_is_not_a_cooking_yield_make_no_study():
    dried = {**COOKED, "water_g": 2.0, "protein_g": 80.0, "fat_g": 8.0}

    assert study_of("ciqual", RAW, dried) is None


def test_rows_that_do_not_hold_the_same_protein_make_no_study():
    lean_cut = {**COOKED, "protein_g": 35.0}

    assert study_of("ciqual", RAW, lean_cut) is None


def test_a_cooked_row_with_added_fat_makes_no_study():
    # 80 g of cooked food holding 12 g of fat for 5 g in the raw food: fat was added.
    fried_in_oil = {"water_g": 60.0, "protein_g": 25.0, "fat_g": 15.0}

    assert study_of("mccance", RAW, fried_in_oil) is None


def test_a_gain_of_fat_under_a_gram_is_measurement_noise_not_added_fat():
    lean_raw = {"water_g": 80.0, "protein_g": 18.0, "fat_g": 0.5}
    lean_cooked = {"water_g": 75.0, "protein_g": 22.5, "fat_g": 1.2}

    assert study_of("bls", lean_raw, lean_cooked) is not None


def test_each_table_is_compared_with_its_own_raw_rows():
    rows = [
        _row("raw", "ciqual", RAW),
        _row("grilled", "ciqual", COOKED),
        _row("raw", "bls", {**RAW, "water_g": 70.0, "protein_g": 24.0, "fat_g": 6.0}),
        _row("grilled", "bls", {**COOKED, "water_g": 62.5, "protein_g": 30.0, "fat_g": 7.5}),
    ]

    studies = studies_of(rows, "grilled")

    assert [study.source for study in studies] == ["bls", "ciqual"]
    assert [study.yield_factor for study in studies] == pytest.approx([0.8, 0.8])


def test_a_table_without_raw_rows_is_compared_with_the_overall_raw_profile():
    rows = [_row("raw", "ciqual", RAW), _row("grilled", "mccance", COOKED)]

    assert [study.source for study in studies_of(rows, "grilled")] == ["mccance"]



def test_a_food_without_a_raw_profile_has_no_study():
    assert studies_of([_row("grilled", "ciqual", COOKED)], "grilled") == []


def test_the_yield_of_several_studies_is_their_mean():
    studies = [study_of("a", RAW, COOKED), study_of("b", RAW, {**COOKED, "water_g": 75.0, "protein_g": 20.0, "fat_g": 5.0})]

    assert deduced_yield(studies) == pytest.approx(0.9)


def test_fat_kept_is_the_fat_of_the_cooked_rows_at_the_served_yield():
    study = study_of("ciqual", RAW, {**COOKED, "fat_g": 5.0, "water_g": 70.0})

    assert fat_kept([study], 0.8) == pytest.approx(0.8)


def test_fat_kept_says_nothing_of_a_food_with_hardly_any_fat():
    lean = study_of("bls", {"water_g": 80.0, "protein_g": 18.0, "fat_g": 0.5},
                    {"water_g": 75.0, "protein_g": 22.5, "fat_g": 0.6})

    assert fat_kept([lean], 0.8) is None


LEEK = {"energy_kcal": 30.0, "water_g": 90.0, "protein_g": 2.0, "fat_g": 0.5, "carbohydrates_g": 5.0}
# 80 g of leek and 5 g of oil: the food alone weighs 80 g.
FRIED_IN_OIL = {"energy_kcal": 88.0, "water_g": 82.353, "protein_g": 2.353, "fat_g": 6.4706}


def _fried_leek(weight_only: bool) -> list[StateRow]:
    return [_row("raw", "fineli", LEEK), StateRow("fried", "fineli", FRIED_IN_OIL, 0.9, weight_only)]


def test_a_vegetable_fried_in_oil_only_says_what_it_weighs_without_the_oil():
    [study] = studies_of(_fried_leek(True), "fried")

    assert study.yield_factor == pytest.approx(0.80, abs=0.005)
    assert (study.fat_raw, study.fat_cooked, study.cooked) == (None, None, {})
    assert fat_kept([study], study.yield_factor) is None


def test_a_vegetable_fried_in_oil_and_not_marked_is_refused():
    assert studies_of(_fried_leek(False), "fried") == []


def test_a_table_with_an_ordinary_row_does_not_need_the_one_fried_in_oil():
    plain = {"energy_kcal": 40.0, "water_g": 85.7, "protein_g": 2.86, "fat_g": 0.7}

    [study] = studies_of([*_fried_leek(True), _row("fried", "fineli", plain)], "fried")

    assert study.cooked["water_g"] == 85.7


def test_a_study_says_whether_the_raw_row_is_of_the_same_table():
    rows = [_row("raw", "bls", RAW), _row("grilled", "bls", COOKED), _row("grilled", "ciqual", COOKED)]

    assert {study.source: study.own_raw for study in studies_of(rows, "grilled")} == {"bls": True, "ciqual": False}


def test_a_vegetable_fried_in_oil_that_lost_its_protein_is_not_the_same_food():
    raw = {"water_g": 90.0, "fat_g": 0.0, "protein_g": 6.0}
    fried = {"water_g": 75.0, "fat_g": 10.0, "protein_g": 2.0}

    assert studies_of([_row("raw", "bls", raw), StateRow("fried", "bls", fried, 0.9, True)], "fried") == []
