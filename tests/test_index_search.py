"""Tests for OFF product indexing helpers in pipeline.index_search — no DB, no network."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from pipeline.index_search import (
    _answerable_profile,
    _build_document,
    _build_off_document,
    _build_recipe_document,
    _build_unit_labels,
    _first_brand,
    _index_body,
    _label_languages,
    _select_curated,
    _stream_off_products_from_db,
)


# ---------------------------------------------------------------------------
# _select_curated
# ---------------------------------------------------------------------------

def test_select_curated_drops_unmapped_ingredient():
    ingredients = {
        "chicken_breast": {"id": "chicken_breast"},
        "lasagna_noodle": {"id": "lasagna_noodle"},  # no source mapping
    }
    mapped = {"chicken_breast"}
    result = _select_curated(ingredients, mapped)
    assert "chicken_breast" in result
    assert "lasagna_noodle" not in result


def test_select_curated_empty_mapped_drops_everything():
    ingredients = {"chicken_breast": {"id": "chicken_breast"}}
    assert _select_curated(ingredients, set()) == {}


def test_select_curated_keeps_foods_that_extend_another_and_unavailable_ones():
    ingredients = {
        "spaghetti": {"id": "spaghetti", "extends": "pasta"},
        "limeade_concentrate": {"id": "limeade_concentrate", "unavailable": "no table describes it"},
        "draft": {"id": "draft"},
    }
    assert set(_select_curated(ingredients, set())) == {"spaghetti", "limeade_concentrate"}


def test_select_curated_preserves_ingredient_dict():
    ingredients = {"rice": {"id": "rice", "food_group": "cereal"}}
    result = _select_curated(ingredients, {"rice"})
    assert result["rice"] == {"id": "rice", "food_group": "cereal"}


# ---------------------------------------------------------------------------
# _build_unit_labels
# ---------------------------------------------------------------------------

def _names(**units):
    return {"names": {lang: {"name": "x", "unit_label": unit} for lang, unit in units.items()}}


def test_build_unit_labels_both_languages():
    labels = _build_unit_labels(_names(fr="c.à.c.", en="tsp"))
    by_lang = {lbl["lang"]: lbl["text"] for lbl in labels}
    assert by_lang == {"fr": "c.à.c.", "en": "tsp"}


def test_build_unit_labels_new_language_needs_no_code_change():
    # Any language of the names block is taken, not an fr/en allowlist: a third language is a
    # knowledge-base data change, never a change here.
    labels = _build_unit_labels(_names(fr="c.à.c.", es="cdta."))
    by_lang = {lbl["lang"]: lbl["text"] for lbl in labels}
    assert by_lang == {"fr": "c.à.c.", "es": "cdta."}


def test_build_unit_labels_skips_absent_or_blank():
    assert _build_unit_labels(_names(fr=None, en="")) == []
    assert _build_unit_labels({"names": {"en": {"name": "rice"}}}) == []
    assert _build_unit_labels({}) == []


def test_build_document_embeds_unit_labels():
    ingredient = {"id": "egg", **_names(fr="oeuf", en="egg")}
    doc = _build_document("egg", ingredient, trained_set=set())
    by_lang = {lbl["lang"]: lbl["text"] for lbl in doc["unit_labels"]}
    assert by_lang == {"fr": "oeuf", "en": "egg"}
    assert "names" not in doc


# ---------------------------------------------------------------------------
# labels, one analysed field per language
# ---------------------------------------------------------------------------

_APPLE = {
    "id": "apple",
    "names": {
        "en": {"name": "apple", "plural": "apples", "aliases": ["eating apple"]},
        "fr": {"name": "pomme", "plural": "pommes"},
        "de": {"name": "Apfel"},
    },
}


def test_labels_carry_names_plurals_and_aliases_under_their_real_language():
    labels = _build_document("apple", _APPLE, trained_set=set())["labels"]

    assert [(lbl["lang"], lbl["kind"], lbl["text"]) for lbl in labels] == [
        ("en", "name", "apple"), ("en", "plural", "apples"), ("en", "alias", "eating apple"),
        ("fr", "name", "pomme"), ("fr", "plural", "pommes"),
        ("de", "name", "Apfel"),
    ]


def test_a_label_is_analysed_in_its_own_language_only():
    labels = _build_document("apple", _APPLE, trained_set=set())["labels"]

    assert all(lbl["analyzed"] == {lbl["lang"]: lbl["text"]} for lbl in labels)


def test_the_index_has_one_analysed_field_per_language_found_in_the_data():
    label_fields = _index_body({"fr", "en", "de", "eo"})["mappings"]["properties"]["labels"]["properties"]

    analyzers = {lang: field["analyzer"] for lang, field in label_fields["analyzed"]["properties"].items()}
    # Elasticsearch has no analyzer for Esperanto: the neutral one is used.
    assert analyzers == {"fr": "french", "en": "english", "de": "german", "eo": "standard"}


def test_the_languages_of_the_index_come_from_ingredients_recipes_and_products():
    recipes = {"r": {"names": {"it": {"name": "risotto"}}}}

    assert _label_languages({"apple": _APPLE}, recipes) == {"en", "fr", "de", "it"}
    assert _label_languages({}, {}) == {"en", "fr"}  # Open Food Facts names


def test_product_labels_are_analysed_in_their_language_too():
    doc = _build_off_document({"code": "1", "product_name": "Beer", "product_name_fr": "Bière"})

    assert [lbl["analyzed"] for lbl in doc["labels"]] == [{"fr": "Bière"}, {"en": "Beer"}]


def test_a_redis_still_in_the_old_layout_keeps_the_live_index(monkeypatch):
    # Community not reloaded yet: every label would fall back to the ingredient id.
    from pipeline import index_search

    es = MagicMock()
    es.indices.exists.return_value = False
    monkeypatch.setattr(index_search, "Elasticsearch", lambda *args, **kwargs: es)
    monkeypatch.setattr(index_search, "fetch_ingredients", lambda: {"apple": _APPLE, "fig": {"id": "fig", "name_en": "fig"}})
    monkeypatch.setattr(index_search, "fetch_recipes", lambda: {})

    with pytest.raises(RuntimeError, match="names"):
        index_search.run(profiles={}, yields={})

    es.indices.create.assert_not_called()
    es.indices.update_aliases.assert_not_called()


# ---------------------------------------------------------------------------
# _build_off_document
# ---------------------------------------------------------------------------

def test_build_off_document_fr_only():
    row = {"code": "3033490004896", "product_name": None, "product_name_fr": "Heineken 25cl"}
    doc = _build_off_document(row)
    assert doc["product_id"] == "off:3033490004896"
    assert doc["product_type"] == "off_product"
    assert doc["boost"] == pytest.approx(0.5)
    assert doc["has_training_data"] is False
    labels = doc["labels"]
    assert len(labels) == 1
    assert labels[0]["lang"] == "fr"
    assert labels[0]["text"] == "Heineken 25cl"


def test_build_off_document_both_names():
    row = {"code": "123", "product_name": "Heineken Beer", "product_name_fr": "Heineken Bière"}
    doc = _build_off_document(row)
    langs = [lbl["lang"] for lbl in doc["labels"]]
    assert "fr" in langs
    assert "en" in langs
    assert len(doc["labels"]) == 2


def test_build_off_document_null_names_fallback():
    row = {"code": "9999", "product_name": None, "product_name_fr": None}
    doc = _build_off_document(row)
    assert len(doc["labels"]) == 1
    assert doc["labels"][0]["text"] == "9999"


def test_build_off_document_id_prefixed():
    row = {"code": "42", "product_name": "Test", "product_name_fr": None}
    doc = _build_off_document(row)
    assert doc["_id"] == "off:42"
    assert doc["product_id"] == "off:42"


def test_build_off_document_normalized_label():
    row = {"code": "1", "product_name": None, "product_name_fr": "Eau minérale Évian"}
    doc = _build_off_document(row)
    assert doc["labels"][0]["normalized"] == "eau minerale evian"


def test_build_off_document_embeds_nutrients():
    row = {
        "code": "123",
        "product_name": "Nutella",
        "product_name_fr": "Nutella",
        "energy_kcal_100g": 539.0,
        "proteins_100g": 6.3,
        "fat_100g": 30.9,
        "carbohydrates_100g": 57.5,
        "sugars_100g": 56.3,
        "fiber_100g": 3.0,
        "sodium_100g": 0.107,  # grams in PG
    }
    doc = _build_off_document(row)
    assert doc["energy_kcal"] == pytest.approx(539.0)
    assert doc["protein_g"] == pytest.approx(6.3)
    assert doc["fat_g"] == pytest.approx(30.9)
    assert doc["carbohydrates_g"] == pytest.approx(57.5)
    assert doc["sugars_g"] == pytest.approx(56.3)
    assert doc["fiber_g"] == pytest.approx(3.0)
    # sodium in PG is grams; doc should have mg
    assert doc["sodium_mg"] == pytest.approx(107.0)


def test_build_off_document_null_nutrients_when_missing():
    row = {"code": "42", "product_name": "Test", "product_name_fr": None}
    doc = _build_off_document(row)
    assert doc["energy_kcal"] is None
    assert doc["protein_g"] is None
    assert doc["sodium_mg"] is None


def test_build_off_document_package_size_g_for_solid_product():
    """A gram-quantified product (the common case) must populate package_size_g, not just
    package_size_ml. Regression test for a copy-paste bug where both fields checked
    `_display_unit == 'ml'`, leaving package_size_g permanently null for solid foods."""
    row = {"code": "1", "product_name": "Yaourt nature", "product_name_fr": None, "quantity": "125 g"}
    doc = _build_off_document(row)
    assert doc["package_size_g"] == pytest.approx(125.0)
    assert doc["package_size_ml"] is None


def test_build_off_document_package_size_ml_for_liquid_product():
    row = {"code": "2", "product_name": "Lait", "product_name_fr": None, "quantity": "1 L"}
    doc = _build_off_document(row)
    assert doc["package_size_ml"] == pytest.approx(1000.0)
    assert doc["package_size_g"] is None


def test_build_off_document_package_size_null_for_unparseable_quantity():
    row = {"code": "3", "product_name": "Mystère", "product_name_fr": None, "quantity": "lot de 3"}
    doc = _build_off_document(row)
    assert doc["package_size_g"] is None
    assert doc["package_size_ml"] is None


def test_build_off_document_serving_size_g_from_serving_quantity():
    """The manufacturer's declared per-serving weight — what gives a pizza or tart a real
    "1 part" shortcut instead of only a whole-package one."""
    row = {"code": "4", "product_name": "Pizza 4 fromages", "product_name_fr": None, "serving_quantity": 100.0}
    doc = _build_off_document(row)
    assert doc["serving_size_g"] == pytest.approx(100.0)


def test_build_off_document_serving_size_g_null_when_missing():
    row = {"code": "5", "product_name": "Test", "product_name_fr": None}
    doc = _build_off_document(row)
    assert doc["serving_size_g"] is None


def test_build_off_document_serving_size_g_rejects_non_positive():
    row = {"code": "6", "product_name": "Test", "product_name_fr": None, "serving_quantity": 0.0}
    doc = _build_off_document(row)
    assert doc["serving_size_g"] is None


def _off_doc(quantity, serving=None):
    return _build_off_document({
        "code": "7", "product_name": "Test", "product_name_fr": None,
        "quantity": quantity, "serving_quantity": serving,
    })


@pytest.mark.parametrize("quantity", ["0 g", "0g/0ml", "0 ml", "0l", "0 kg", "6 x 0 g"])
def test_a_pack_of_zero_is_unknown(quantity):
    """OFF writes 0 when the pack size is not known."""
    doc = _off_doc(quantity, serving=30.0)
    assert doc["portion_g"] is None
    assert doc["package_size_g"] is None
    assert doc["package_size_ml"] is None
    assert doc["serving_size_g"] == pytest.approx(30.0)


def test_a_pack_under_half_a_gram_keeps_its_weight_as_portion():
    """Saffron is sold by 0.4 g: rounding to the gram must not make its portion 0."""
    doc = _off_doc("0.4 g")
    assert doc["portion_g"] == pytest.approx(0.4)
    assert doc["package_size_g"] == pytest.approx(0.4)


@pytest.mark.parametrize("quantity, serving", [
    ("55 g", 113.0),
    ("200 ml", 240.0),
    ("4 x 30 ml", 330.0),
    ("40g x 3", 130.0),
    ("36 g (3 x 12 g)", 175.0),
    ("100 g x 3 g", 250.0),      # 3 g is a quantity, not a count
])
def test_a_serving_larger_than_the_whole_pack_is_ignored(quantity, serving):
    doc = _off_doc(quantity, serving)
    assert doc["serving_size_g"] is None
    assert doc["portion_g"] > 0


@pytest.mark.parametrize("quantity, serving", [
    ("355 g", 355.0),            # the whole pack is one serving
    ("4 x 125 g", 250.0),        # two units of a multipack
    ("40g x 3", 80.0),           # the same, written the other way round
    ("52 g × 5", 85.0),
    ("125g*6", 750.0),
    ("450g + 50g", 500.0),       # only the first part of a sum is read
    ("0 x 25 g", 100.0),         # an unreadable count: nothing to compare
    ("lot de 3", 5000.0),        # an unreadable pack: nothing to compare
    (None, 5000.0),
])
def test_a_serving_the_pack_can_hold_or_cannot_be_compared_to_is_kept(quantity, serving):
    assert _off_doc(quantity, serving)["serving_size_g"] == pytest.approx(serving)


def test_float_noise_in_a_serving_is_not_a_contradiction():
    assert _off_doc("465 g", 465.00000000000006)["serving_size_g"] == 465.0
    assert _off_doc("2,01 Kg", 2010.0)["serving_size_g"] == 2010.0


@pytest.mark.parametrize("quantity, serving, size", [
    ("1.000 g", 33.0, 1000.0),
    ("1,200 g", None, 1200.0),
    ("1.170 g (3 x 390 g)", 40.0, 1170.0),
    ("340.194 g", 15.0, 340.194),       # two digits or more before the mark: a decimal
    ("200,000 g", None, 200.0),
    ("2.686 g", 2.686, 2.686),          # the serving confirms the decimal
    ("0.856 g", 0.856, 0.856),
    ("0,230g", 10.0, None),             # 0.230 kg with the wrong unit, or saffron: nobody knows
    ("0.125 g", None, None),
    ("1.5 g", None, 1.5),
    ("1.000 kg", None, 1000.0),         # a decimal: nobody sells a tonne
    ("100 x 0.085g", 0.085, 0.085),     # one unit of a multipack: always a decimal
])
def test_a_mark_before_three_digits_is_a_thousands_separator_or_a_decimal(quantity, serving, size):
    """OFF contributors write 1000 g as "1.000 g" or "1,000 g"."""
    doc = _off_doc(quantity, serving)
    assert doc["package_size_g"] == (None if size is None else pytest.approx(size))
    assert doc["serving_size_g"] == (None if serving is None else pytest.approx(serving))


def test_a_volume_with_a_thousands_separator():
    doc = _off_doc("1.200 ml (6 x 200 ml)", 200.0)
    assert doc["package_size_ml"] == pytest.approx(1200.0)
    assert doc["serving_size_g"] == pytest.approx(200.0)


def test_a_serving_that_rounds_to_zero_is_absent():
    assert _off_doc("100 g", 4e-7)["serving_size_g"] is None


# ---------------------------------------------------------------------------
# _build_recipe_document
# ---------------------------------------------------------------------------

_RACLETTE = {
    "id": "raclette",
    "names": {
        "en": {"name": "traditional raclette"},
        "fr": {"name": "raclette traditionnelle", "aliases": ["raclette savoyarde"]},
    },
    "components": [
        {"ingredient_id": "potato", "weight_g": 200, "cooking_method": "boiled"},
        {"ingredient_id": "raclette_cheese", "weight_g": 100, "cooking_method": "grilled"},
    ],
}


def test_build_recipe_document_basic():
    doc = _build_recipe_document("raclette", _RACLETTE, {"potato", "raclette_cheese"})
    assert doc["_id"] == "recipe:raclette"
    assert doc["product_id"] == "recipe:raclette"
    assert doc["product_type"] == "recipe"
    assert doc["boost"] == pytest.approx(1.5)
    assert doc["components"] == [
        {"ingredient_id": "potato", "weight_g": 200.0, "cooking_method": "boiled"},
        {"ingredient_id": "raclette_cheese", "weight_g": 100.0, "cooking_method": "grilled"},
    ]
    texts = {(lbl["lang"], lbl["text"]) for lbl in doc["labels"]}
    assert ("fr", "raclette traditionnelle") in texts
    assert ("en", "traditional raclette") in texts
    assert ("fr", "raclette savoyarde") in texts


def test_build_recipe_document_skips_non_curated_component():
    doc = _build_recipe_document("raclette", _RACLETTE, {"potato"})  # cheese not curated
    assert doc is None


def test_build_recipe_document_skips_empty_components():
    recipe = {**_RACLETTE, "components": []}
    assert _build_recipe_document("raclette", recipe, {"potato"}) is None


# ---------------------------------------------------------------------------
# _stream_off_products_from_db
# ---------------------------------------------------------------------------

def test_stream_off_products_empty_result():
    mock_result = MagicMock()
    mock_result.mappings.return_value.all.return_value = []
    session = MagicMock()
    session.execute.return_value = mock_result

    with patch("pipeline.index_search.SessionLocal", return_value=session):
        result = list(_stream_off_products_from_db())

    assert result == []
    session.close.assert_called_once()


def test_stream_off_products_respects_limit():
    # 10 rows available, but limit is 3 — stream must stop after 3 yielded docs
    rows = [
        {"code": str(i), "product_name": f"Product {i}", "product_name_fr": None}
        for i in range(10)
    ]
    call_count = [0]

    def all_side_effect():
        call_count[0] += 1
        return rows if call_count[0] == 1 else []

    mock_result = MagicMock()
    mock_result.mappings.return_value.all.side_effect = all_side_effect
    session = MagicMock()
    session.execute.return_value = mock_result

    with (
        patch("pipeline.index_search.SessionLocal", return_value=session),
        patch("pipeline.index_search._OFF_MAX_PRODUCTS", 3),
        patch("pipeline.index_search._OFF_CHUNK_SIZE", 3),
    ):
        result = list(_stream_off_products_from_db())

    assert len(result) == 3
    session.close.assert_called_once()


def test_stream_off_products_closes_session_on_error():
    session = MagicMock()
    session.execute.side_effect = RuntimeError("DB error")

    with (
        patch("pipeline.index_search.SessionLocal", return_value=session),
        pytest.raises(RuntimeError),
    ):
        list(_stream_off_products_from_db())

    session.close.assert_called_once()


# ---------------------------------------------------------------------------
# _first_brand and the brand field on OFF documents
#
# Brand exists on the document for one reason: thousands of OFF products carry a product_name that
# is the bare food word, so a client that renders label alone shows several identical rows. Measured
# against the live index, `?q=poulet` returned 29 products all labelled "Poulet".
# ---------------------------------------------------------------------------

def test_first_brand_takes_the_leading_entry():
    # OFF stores brands comma-separated; only the first fits a suggestion row.
    assert _first_brand("Coca-Cola,Coca Cola,The Coca-Cola Company") == "Coca-Cola"


def test_first_brand_strips_surrounding_whitespace():
    assert _first_brand("  Le Gaulois , Loue ") == "Le Gaulois"


def test_first_brand_treats_blank_as_absent():
    # An empty string would force every client to guard against it; None is the honest answer.
    for blank in (None, "", "   ", ",", " , "):
        assert _first_brand(blank) is None, f"{blank!r} should yield None"


def test_build_off_document_carries_the_brand():
    row = {"code": "123", "product_name": "Poulet", "brand": "Le Gaulois"}
    assert _build_off_document(row)["brand"] == "Le Gaulois"


def test_build_off_document_brand_is_null_when_off_has_none():
    row = {"code": "123", "product_name": "Poulet"}
    assert _build_off_document(row)["brand"] is None


def test_curated_and_recipe_documents_carry_no_brand():
    """
    Only products have a brand. A curated ingredient or a recipe must leave the field absent rather
    than empty, so the API maps it to null and the client falls back to the food-group icon.
    """
    recipe = _build_recipe_document("raclette", _RACLETTE, {"potato", "raclette_cheese"})
    assert recipe.get("brand") is None


# ---------------------------------------------------------------------------
# _answerable_profile
# ---------------------------------------------------------------------------

def test_a_profile_without_energy_is_not_served():
    # Chlorella: one Ciqual row with protein, fat and carbohydrate, no energy.
    assert _answerable_profile({"protein_g": 48.5, "fat_g": 11.4}) == {}


def test_an_ingredient_without_any_profile_carries_none():
    # Mapped to cooked rows only: no raw profile to answer with.
    assert _answerable_profile(None) == {}
    assert _answerable_profile({}) == {}


def test_an_energy_that_is_not_a_number_does_not_count():
    assert _answerable_profile({"energy_kcal": float("nan"), "protein_g": 6.3}) == {}
    assert _answerable_profile({"energy_kcal": None, "protein_g": 6.3}) == {}


def test_a_profile_with_energy_is_served_whole():
    profile = _answerable_profile({"energy_kcal": 620.0, "protein_g": 21.2, "fiber_g": None})

    assert profile == {"energy_kcal": 620.0, "protein_g": 21.2, "fiber_g": None}


def test_a_food_with_zero_energy_is_served():
    assert _answerable_profile({"energy_kcal": 0.0}) == {"energy_kcal": 0.0}


# --- a failed build leaves no index behind ------------------------------------------------------

def test_a_build_that_fails_deletes_its_unfinished_index(monkeypatch):
    from unittest.mock import MagicMock

    import pytest

    from pipeline import index_search

    es = MagicMock()
    es.indices.exists.return_value = False
    # A full disk: the index is created but its shard never starts, so the wait times out.
    es.cluster.health.side_effect = RuntimeError("408 timed out, status red")
    monkeypatch.setattr(index_search, "Elasticsearch", lambda *args, **kwargs: es)
    monkeypatch.setattr(index_search, "fetch_ingredients", lambda: {"apple": _APPLE})
    monkeypatch.setattr(index_search, "fetch_recipes", lambda: {})

    with pytest.raises(RuntimeError, match="status red"):
        index_search.run(profiles={}, yields={})

    created = es.indices.create.call_args.kwargs["index"]
    es.indices.delete.assert_called_once_with(index=created, ignore_unavailable=True)
    es.indices.update_aliases.assert_not_called()


def test_the_failure_is_still_raised_when_the_cleanup_fails_too():
    from unittest.mock import MagicMock

    import pytest

    from pipeline.index_search import _dropped_on_failure

    es = MagicMock()
    es.indices.delete.side_effect = ConnectionError("gone")

    with pytest.raises(ValueError, match="first"):
        with _dropped_on_failure(es, "product_search_1"):
            raise ValueError("first")


def test_a_build_that_succeeds_keeps_its_index():
    from unittest.mock import MagicMock

    from pipeline.index_search import _dropped_on_failure

    es = MagicMock()

    with _dropped_on_failure(es, "product_search_1"):
        pass

    es.indices.delete.assert_not_called()


# --- the volumes of the serving units come from Knowledge --------------------------

_UNIT_VOLUMES = {"cup": 240.0, "tablespoon": 15.0, "pinch": 0.3}


def test_an_ingredient_carries_the_volume_of_each_of_its_serving_units():
    ingredient = {"id": "rice", "serving_unit_types": ["tablespoon", "cup"]}

    doc = _build_document("rice", ingredient, trained_set=set(), unit_volumes=_UNIT_VOLUMES)

    assert doc["serving_unit_types"] == ["tablespoon", "cup"]
    assert doc["serving_unit_volumes_ml"] == {"tablespoon": 15.0, "cup": 240.0}


def test_an_ingredient_without_serving_units_carries_no_volume():
    doc = _build_document("rice", {"id": "rice"}, trained_set=set(), unit_volumes=_UNIT_VOLUMES)

    assert doc["serving_unit_volumes_ml"] == {}


def test_a_serving_unit_knowledge_gives_no_volume_for_is_left_out_and_logged(caplog):
    ingredient = {"id": "rice", "serving_unit_types": ["cup", "bucket"]}

    doc = _build_document("rice", ingredient, trained_set=set(), unit_volumes=_UNIT_VOLUMES)

    assert doc["serving_unit_volumes_ml"] == {"cup": 240.0}
    assert "bucket" in caplog.text


def test_a_build_without_unit_volumes_in_redis_keeps_the_live_index(monkeypatch):
    # Without them every cup and spoon would silently disappear from the answers of the API.
    from pipeline import index_search

    es = MagicMock()
    es.indices.exists.return_value = False
    monkeypatch.setattr(index_search, "Elasticsearch", lambda *args, **kwargs: es)
    monkeypatch.setattr(index_search, "fetch_ingredients", lambda: {"rice": {"id": "rice", "names": {"en": {"name": "rice"}}}})
    monkeypatch.setattr(index_search, "fetch_recipes", lambda: {})
    monkeypatch.setattr(index_search, "fetch_unit_volumes", lambda: {})

    with pytest.raises(RuntimeError, match="unit volumes"):
        index_search.run(profiles={}, yields={})

    es.indices.update_aliases.assert_not_called()


def test_fetch_unit_volumes_reads_the_key_community_writes(monkeypatch):
    from pipeline import knowledge_store

    redis = MagicMock()
    redis.get.side_effect = {"knowledge:unit_types": '{"cup": 240.0, "pinch": 0.3}'}.get
    monkeypatch.setattr(knowledge_store, "_r", lambda: redis)
    assert knowledge_store.fetch_unit_volumes() == {"cup": 240.0, "pinch": 0.3}

    redis.get.side_effect = {}.get
    assert knowledge_store.fetch_unit_volumes() == {}


def test_the_shown_text_of_a_label_is_stored_but_not_searched():
    # Searching goes through analyzed.<lang> and normalized.
    label = _index_body({"en"})["mappings"]["properties"]["labels"]["properties"]
    assert label["text"] == {"type": "keyword", "index": False, "doc_values": False}


# ---------------------------------------------------------------------------
# Numbers the index cannot hold
# ---------------------------------------------------------------------------

_TOO_LARGE = 8.56e47  # finite in Python, infinite in a 32-bit float field


def _numbers(doc: dict) -> list[float]:
    return [v for v in doc.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]


def test_a_number_too_large_for_the_index_is_unknown_and_the_others_are_kept():
    doc = _build_off_document({
        "code": "4009900415934", "product_name": "Orbit", "energy_kcal_100g": 55.0, "fat_100g": _TOO_LARGE,
    })
    assert doc["fat_g"] is None
    assert doc["energy_kcal"] == pytest.approx(55.0)


@pytest.mark.parametrize("row", [
    {"sodium_100g": 1e37},  # fits in grams, not in milligrams
    {"serving_quantity": _TOO_LARGE},
    {"quantity": "9" * 48 + " g"},
    {"quantity": "9" * 37 + " kg"},  # fits in kilograms, not in grams
    {"quantity": "9" * 250 + " ml", "serving_quantity": 30.0},
])
def test_no_number_of_a_product_exceeds_what_the_index_holds(row):
    doc = _build_off_document({"code": "1", "product_name": "Test", **row})
    assert all(abs(n) <= 3.4028234663852886e38 for n in _numbers(doc))


def test_a_pack_too_large_for_the_index_is_unknown_and_the_serving_is_kept():
    doc = _off_doc("9" * 48 + " g", serving=30.0)
    assert doc["package_size_g"] is None
    assert doc["portion_g"] is None
    assert doc["serving_size_g"] == pytest.approx(30.0)


def test_an_ingredient_value_too_large_for_the_index_is_unknown():
    assert _answerable_profile({"energy_kcal": 55.0, "fat_g": _TOO_LARGE}) == {"energy_kcal": 55.0, "fat_g": None}
