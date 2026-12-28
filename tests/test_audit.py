"""pipeline.audit: what the offline run says of the studies the model rests on."""
from __future__ import annotations

import logging

import pytest

from pipeline.audit import borrowed_raw, copied_rows, log_audit, lone_table_cells, read_conclusions, weight_gains
from pipeline.cooking_studies import Study
from pipeline.train import build_artifact
from tests.synthetic import catalogue

ROW = {"energy_kcal": 100.0, "water_g": 70.0, "protein_g": 20.0, "fat_g": 5.0, "carbohydrates_g": 3.0}
OTHER = {"energy_kcal": 140.0, "water_g": 60.0, "protein_g": 27.0, "fat_g": 7.0, "carbohydrates_g": 4.0}


def _data(*studies: Study):
    return catalogue()._replace(studies={("meat_0", "fried"): list(studies)})


def test_a_study_whose_raw_row_is_of_another_table_is_listed():
    data = _data(Study("bls", 0.7, 5, 7, OTHER, ROW, True), Study("ciqual", 0.8, 5, 7, OTHER, ROW, False))

    assert borrowed_raw(data) == [(("meat_0", "fried"), "ciqual", 0.8)]


def test_a_cooked_row_that_repeats_a_row_is_listed():
    of_raw = copied_rows(_data(Study("bls", 1.0, 5, 5, ROW, ROW, True)))
    of_table = copied_rows(_data(Study("bls", 0.7, 5, 7, OTHER, ROW, True), Study("nevo", 0.7, 5, 7, OTHER, ROW, True)))

    assert [copy.of for copy in of_raw] == ["its raw row"]
    assert [(copy.source, copy.of) for copy in of_table] == [("nevo", "bls")]


@pytest.mark.parametrize("source, cells", [("bls", {("meat", "fried"): 1}), ("ciqual", {})])
def test_a_cell_rests_on_the_computed_table_alone(source, cells):
    assert lone_table_cells(_data(Study(source, 0.7, 5, 7, OTHER, ROW, True))) == cells


def test_a_measured_yield_is_a_second_opinion():
    data = _data(Study("bls", 0.7, 5, 7, OTHER, ROW, True))
    data = data._replace(yields={"meat_1": {"fried": 0.8}}, studied_yields={("meat_1", "fried"): 0.8})

    assert lone_table_cells(data) == {}


def test_a_list_without_a_conclusion_says_so(tmp_path, caplog):
    pytest.importorskip("yaml")  # not shipped in the ingest image
    data = catalogue()
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "studies.yaml").write_text(
        "bls_only_cells:\n- {food_group: meat, method: fried, conclusion: Kept.}\n")
    data = data._replace(studies={**data.studies, ("meat_0", "fried"): [Study("bls", 0.7, 5, 7, OTHER, ROW, False)]},
                         ingredients={**data.ingredients, "nut": {"food_group": "nut_seed"}},
                         profiles={**data.profiles, "nut": ROW}, yields={**data.yields, "nut": {"boiled": 1.3}})
    artifact = build_artifact(data)

    with caplog.at_level(logging.INFO, logger="pipeline.audit"):
        log_audit(artifact, data, read_conclusions(tmp_path))

    assert "meat fried, 1 foods: Kept." in caplog.text
    assert "meat_0 fried, bls: 0.70. NO CONCLUSION WRITTEN" in caplog.text
    assert "nut boiled: 1.30, measured" in caplog.text
    assert (("nut", "boiled"), 1.3, "studied") in weight_gains(artifact, data)
    assert read_conclusions(tmp_path / "nowhere").cells == {}
