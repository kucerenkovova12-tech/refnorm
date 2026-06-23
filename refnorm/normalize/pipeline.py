"""Применение текстовой нормализации к набору записей."""

from __future__ import annotations

from collections.abc import Iterable

from refnorm.core.config import NormalizeConfig
from refnorm.core.models import Record
from refnorm.normalize.text import normalize_text


class Normalizer:
    """Заполняет поле ``normalized`` у записей согласно конфигурации."""

    def __init__(self, config: NormalizeConfig) -> None:
        self._config = config

    def apply(self, records: Iterable[Record]) -> list[Record]:
        """Проставить нормализованное значение каждой записи."""
        result: list[Record] = []
        for record in records:
            record.normalized = normalize_text(
                record.value,
                expand_abbreviations=self._config.expand_abbreviations,
                transliterate=self._config.transliterate,
            )
            result.append(record)
        return result
