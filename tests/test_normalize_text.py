"""Тесты нормализации текста."""

from __future__ import annotations

from refnorm.normalize.text import blocking_key, normalize_text


def test_lowercase_and_spaces():
    assert normalize_text("  Ромашка   ООО  ") == \
        "ромашка общество с ограниченной ответственностью"


def test_none_and_number():
    assert normalize_text(None) == ""
    assert normalize_text(123) == "123"


def test_punctuation_removed():
    assert normalize_text('"Завод-Прогресс".') == "завод прогресс"


def test_yo_unified():
    assert normalize_text("твёрдый") == normalize_text("твердый")


def test_abbreviation_expansion():
    out = normalize_text("ОАО Прогресс")
    assert "открытое акционерное общество" in out


def test_abbreviation_can_be_disabled():
    out = normalize_text("ОАО Прогресс", expand_abbreviations=False)
    assert out == "оао прогресс"


def test_homoglyph_transliteration():
    # латинские p, o, m, a, k заменяются на кириллические эквиваленты
    assert normalize_text("pomaшka") == "ромашка"


def test_homoglyph_can_be_disabled():
    assert normalize_text("pomaшka", transliterate=False) == "pomaшka"


def test_blocking_key_order_independent():
    a = normalize_text("Завод Прогресс")
    b = normalize_text("Прогресс Завод")
    assert blocking_key(a, 4) == blocking_key(b, 4)
