"""Tests for the search index written to files, for servers that do not train — no DB, no network."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pipeline import index_search, main
from pipeline.index_export import DOCUMENTS_FILE, EXPORT_FILES, MAPPING_FILE, SOURCES_FILE, clear_export, write_export
from pipeline.index_search import _build_off_document, _index_body
from pipeline.sync_variants import _SOURCE_FETCHERS

_INGREDIENT = {
    "id": "rice", "food_group": "cereal",
    "names": {"en": {"name": "rice"}, "de": {"name": "Reis", "aliases": ["weißer Reis"]}},
}
_RECIPE = {
    "id": "rice_bowl", "names": {"en": {"name": "rice bowl"}},
    "components": [{"ingredient_id": "rice", "weight_g": 80, "cooking_method": "boiled"}],
}
_DOCUMENT = {"_id": "rice", "product_type": "ingredient"}


def _read_bulk(path: Path) -> list[tuple[dict, dict]]:
    lines = gzip.decompress(path.read_bytes()).decode().split("\n")
    assert lines.pop() == ""  # the bulk API refuses a body without a final newline
    assert len(lines) % 2 == 0
    return [(json.loads(action), json.loads(source)) for action, source in zip(lines[::2], lines[1::2])]


# --- write_export -------------------------------------------------------------------------------

def test_the_documents_are_in_bulk_format_with_an_id_and_no_index(tmp_path):
    write_export(tmp_path, {}, [{**_DOCUMENT, "energy_kcal": 350.0}])

    assert _read_bulk(tmp_path / DOCUMENTS_FILE) == [
        ({"index": {"_id": "rice"}}, {"product_type": "ingredient", "energy_kcal": 350.0}),
    ]


def test_the_mapping_is_the_body_that_creates_the_index(tmp_path):
    body = _index_body({"en", "fr", "de"})

    write_export(tmp_path, body, [_DOCUMENT])

    assert json.loads((tmp_path / MAPPING_FILE).read_text()) == body


def test_an_open_food_facts_product_is_refused_and_no_file_is_left(tmp_path):
    product = _build_off_document({"code": "1", "product_name": "Soda"})

    with pytest.raises(ValueError, match="off:1"):
        write_export(tmp_path, {}, [_DOCUMENT, product])

    assert list(tmp_path.iterdir()) == []


def test_an_empty_index_is_refused(tmp_path):
    with pytest.raises(ValueError, match="No document"):
        write_export(tmp_path, {}, [])

    assert list(tmp_path.iterdir()) == []


def test_the_same_documents_give_the_same_file(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    for directory in (first, second):
        directory.mkdir()
        write_export(directory, {}, [_DOCUMENT])

    assert (first / DOCUMENTS_FILE).read_bytes() == (second / DOCUMENTS_FILE).read_bytes()


def test_clear_export_removes_the_files_of_the_last_run_and_nothing_else(tmp_path):
    write_export(tmp_path, {}, [_DOCUMENT])
    (tmp_path / "model.joblib").write_text("model")

    clear_export(tmp_path)
    clear_export(tmp_path)  # nothing left: not an error

    assert [path.name for path in tmp_path.iterdir()] == ["model.joblib"]


# --- the credits travel with the files ----------------------------------------------------------

# What SOURCES.md calls each table the pipeline reads.
_CREDITS = {
    "ciqual": "Ciqual", "mccance": "McCance and Widdowson", "usda_foundation": "Foundation Foods",
    "usda_sr": "SR Legacy", "bls": "10.25826/Data20251217-134202-0", "nevo": "NEVO",
    "matvaretabellen": "Norwegian Food Composition Database", "livsmedelsverket": "Swedish Food Agency",
    "frida": "Frida", "fineli": "Fineli", "isgem": "ÍSGEM", "crea": "CREA",
}


def test_every_table_the_pipeline_reads_is_credited_in_the_exported_sources(tmp_path):
    write_export(tmp_path, {}, [_DOCUMENT])
    sources = (tmp_path / SOURCES_FILE).read_text()

    assert _CREDITS.keys() == _SOURCE_FETCHERS.keys(), "credit the new table in pipeline/SOURCES.md"
    assert [name for name in _CREDITS.values() if name not in sources] == []
    # The energy of the Danish foods comes from a later version than the rest of the table.
    assert "10.11583/DTU.32312844" in sources
    assert "European Food Safety Authority" in sources


# --- the ingest run -----------------------------------------------------------------------------

@pytest.fixture
def catalogue(monkeypatch):
    es = MagicMock()
    es.indices.exists.return_value = False
    es.indices.exists_alias.return_value = False
    monkeypatch.setattr(index_search, "Elasticsearch", lambda *args, **kwargs: es)
    monkeypatch.setattr(index_search, "fetch_ingredients", lambda: {"rice": _INGREDIENT})
    monkeypatch.setattr(index_search, "fetch_recipes", lambda: {"rice_bowl": _RECIPE})
    monkeypatch.setattr(index_search, "fetch_mappings", lambda: [{"canonical_ingredient_id": "rice"}])
    monkeypatch.setattr(index_search, "fetch_relationships", lambda: [])
    monkeypatch.setattr(index_search, "fetch_unit_volumes", lambda: {"cup": 240.0})
    monkeypatch.setattr(
        index_search, "_stream_off_products_from_db",
        lambda: iter([_build_off_document({"code": "1", "product_name": "Soda"})]),
    )
    indexed: list[dict] = []
    monkeypatch.setattr(
        index_search.helpers, "parallel_bulk",
        lambda client, documents, **kwargs: ((True, indexed.append(doc)) for doc in documents),
    )
    return es, indexed


_PROFILES = {"rice": {"energy_kcal": 350.0, "protein_g": 7.0}}


def test_the_export_holds_what_the_index_holds_without_open_food_facts(catalogue, tmp_path):
    es, indexed = catalogue

    index_search.run(profiles=_PROFILES, yields={"rice": {"boiled": 2.5}}, export_dir=tmp_path)

    exported = {action["index"]["_id"]: doc for action, doc in _read_bulk(tmp_path / DOCUMENTS_FILE)}
    live = {doc["_id"]: {k: v for k, v in doc.items() if k not in ("_id", "_index")} for doc in indexed}
    assert live.keys() - exported.keys() == {"off:1"}
    assert exported == {key: live[key] for key in ("rice", "recipe:rice_bowl")}
    # Searched by the API, and absent from what Elasticsearch gives back.
    assert exported["rice"]["labels"][0]["analyzed"] == {"en": "rice"}
    created_with = es.indices.create.call_args.kwargs["body"]
    assert json.loads((tmp_path / MAPPING_FILE).read_text()) == created_with


def test_a_run_of_the_index_alone_writes_no_file(catalogue, tmp_path, monkeypatch):
    # Its profiles may be newer than the model next to it.
    monkeypatch.chdir(tmp_path)

    index_search.run(profiles=_PROFILES, yields={})

    assert list(tmp_path.iterdir()) == []


def test_a_run_whose_index_fails_leaves_the_new_model_without_an_older_index(tmp_path, monkeypatch):
    write_export(tmp_path, {}, [_DOCUMENT])
    model = tmp_path / "model.joblib"
    monkeypatch.setattr(main, "MODEL_OUTPUT_PATH", model)
    monkeypatch.setattr(main, "build_cooking_data", lambda: MagicMock(profiles={}))

    def train(data):
        model.write_text("new model")
        return {"published_yields": {}}

    monkeypatch.setattr(main, "train_and_export", train)
    monkeypatch.setattr(main, "index_search", MagicMock(side_effect=RuntimeError("disk full")))

    with pytest.raises(RuntimeError, match="disk full"):
        main.run()

    assert model.read_text() == "new model"
    assert not any((tmp_path / name).exists() for name in EXPORT_FILES)


def test_the_whole_run_exports_next_to_the_model(tmp_path, monkeypatch):
    index = MagicMock()
    monkeypatch.setattr(main, "MODEL_OUTPUT_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(main, "build_cooking_data", lambda: MagicMock(profiles=_PROFILES))
    monkeypatch.setattr(main, "train_and_export", lambda data: {"published_yields": {}})
    monkeypatch.setattr(main, "index_search", index)

    main.run()

    index.assert_called_once_with(profiles=_PROFILES, yields={}, export_dir=tmp_path)
