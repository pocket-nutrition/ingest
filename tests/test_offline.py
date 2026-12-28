"""pipeline.offline: the model built from a Knowledge clone and CSV exports of the tables."""
from __future__ import annotations

import pytest

yaml = pytest.importorskip("yaml")  # not shipped in the ingest image

from pipeline.offline import (  # noqa: E402
    _TABLE_KEYS, CsvSession, _aggregate_relationships, load_cooking_data, load_knowledge,
)


def _write(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def workspace(tmp_path):
    knowledge, tables = tmp_path / "knowledge", tmp_path / "tables"
    _write(knowledge / "ingredients/cod.yaml", "id: cod\nfood_group: fish\n")
    _write(knowledge / "source_mappings/bls/T1.yaml",
           "source: bls\nsource_id: T1\ncanonical_ingredient_id: cod\ncooking_method: raw\n")
    _write(knowledge / "source_mappings/bls/T2.yaml",
           "source: bls\nsource_id: T2\ncanonical_ingredient_id: cod\ncooking_method: grilled\n")
    _write(knowledge / "source_mappings/bls/T3.yaml",
           "source: bls\nsource_id: T3\ncanonical_ingredient_id: cod\ncooking_method: steamed\nignored: weight gain\n")
    _write(knowledge / "source_mappings/bls/T4.yaml", "source: bls\nsource_id: T4\n")
    _write(knowledge / "cooking_relationships/cod__roasted.yaml",
           "raw_id: cod\ncooking_method: roasted\nyield_factor: 0.8\nsource: usda_ah102\n")
    _write(knowledge / "cooking_relationships/cod__roasted__bls_pair.yaml",
           "raw_id: cod\ncooking_method: roasted\nyield_factor: 0.9\nsource: bls_pair\n")
    for table, keys in _TABLE_KEYS.items():
        _write(tables / f"{table}.csv", ",".join(keys) + "\n")
    _write(tables / "bls_foods.csv",
           "bls_code,name_en,energy_kcal,water_g,protein_g,fat_g\n"
           "T1,Cod raw,79,80,18,1\nT2,Cod grilled,105,73.33,24,1.33\nT3,Cod stewed,74,82,16,1\n")
    return knowledge, tables


def test_csv_session_answers_the_fetchers_queries(workspace):
    from sqlalchemy import text

    session = CsvSession(workspace[1])

    row = session.execute(text("SELECT * FROM bls_foods WHERE bls_code = :code"), {"code": "T1"}).mappings().first()
    missing = session.execute(text("SELECT * FROM bls_foods WHERE bls_code = :code"), {"code": "nope"}).mappings().first()

    assert (row["name_en"], row["energy_kcal"]) == ("Cod raw", 79.0)
    assert missing is None


def test_knowledge_is_read_as_community_loads_it(workspace):
    ingredients, relationships, mappings = load_knowledge(workspace[0])

    assert set(ingredients) == {"cod"}
    # The measured study alone makes the yield; unlinked and ignored mappings are left out.
    assert [(r["cooking_method"], r["yield_factor"]) for r in relationships] == [("roasted", 0.8)]
    assert sorted(m["source_id"] for m in mappings) == ["T1", "T2"]


def test_cooking_data_is_assembled_from_the_files(workspace):
    data = load_cooking_data(*workspace)

    assert data.profiles["cod"]["energy_kcal"] == 79.0
    assert data.studies[("cod", "grilled")][0].yield_factor == pytest.approx(0.75, abs=0.01)
    assert ("cod", "steamed") not in data.studies
    assert data.yields == {"cod": {"roasted": 0.8}}


def test_studies_without_a_yield_only_bring_their_retention():
    retention = {"vitamin_c_mg": 0.6}
    kept_for_retention = {"raw_id": "cod", "cooking_method": "roasted", "source": "bls_pair", "confidence": 0.9,
                          "nutrient_retention": retention}
    deduced = {"raw_id": "cod", "cooking_method": "roasted", "source": "manual", "yield_factor": 0.8}

    merged = _aggregate_relationships([kept_for_retention, deduced])
    alone = _aggregate_relationships([kept_for_retention, {**kept_for_retention, "source": "ciqual_pair"}])

    assert (merged["yield_factor"], merged["source"], merged["nutrient_retention"]) == (0.8, "manual", retention)
    assert "yield_factor" not in alone and alone["nutrient_retention"] == retention
