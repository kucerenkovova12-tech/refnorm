"""Конфигурация конвейера нормализации.

Параметры задаются программно, через CLI или YAML. Значения по умолчанию
подобраны для справочников наименований среднего размера.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Именованные константы вместо «магических чисел».
DEFAULT_DUP_THRESHOLD = 0.75     # порог вероятности модели для пары-дубликата
DEFAULT_BLOCK_PREFIX = 4         # длина префикса ключа блокировки
DEFAULT_MIN_BLOCK_SIM = 70.0     # отсечка кандидатов по быстрому сходству, %


@dataclass
class NormalizeConfig:
    """Настройки одного запуска нормализации.

    Attributes:
        column: имя нормализуемого поля во входных данных.
        dup_threshold: порог вероятности модели для признания пары дубликатом.
        block_prefix: длина префикса нормализованного значения для блокировки.
        min_block_similarity: минимальное быстрое сходство (%) для кандидата.
        expand_abbreviations: раскрывать ли известные сокращения.
        transliterate: приводить ли латиницу-«обманку» к кириллице.
        random_seed: фиксированное зерно ГПСЧ (воспроизводимость).
    """

    column: str = "value"
    dup_threshold: float = DEFAULT_DUP_THRESHOLD
    block_prefix: int = DEFAULT_BLOCK_PREFIX
    min_block_similarity: float = DEFAULT_MIN_BLOCK_SIM
    expand_abbreviations: bool = True
    transliterate: bool = True
    random_seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.dup_threshold <= 1.0:
            raise ValueError("dup_threshold должен быть в диапазоне [0, 1]")
        if self.block_prefix < 1:
            raise ValueError("block_prefix должен быть >= 1")
        if not 0.0 <= self.min_block_similarity <= 100.0:
            raise ValueError("min_block_similarity должен быть в [0, 100]")

    @classmethod
    def from_yaml(cls, path: str | Path) -> NormalizeConfig:
        """Загрузить конфигурацию из YAML-файла."""
        data: dict[str, Any] = yaml.safe_load(Path(path).read_text("utf-8")) or {}
        return cls(**data)
