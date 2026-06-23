"""Нормализация текста записей справочника."""

from refnorm.normalize.text import (
    ABBREVIATIONS,
    blocking_key,
    normalize_text,
)

__all__ = ["normalize_text", "blocking_key", "ABBREVIATIONS"]
