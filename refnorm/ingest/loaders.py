"""Загрузка справочников из файлов и выгрузка результата.

Поддерживаются форматы CSV и JSON (список объектов). Для разбора используется
pandas. Загрузчик формирует список :class:`Record`, сохраняя прочие поля строки
в ``fields`` для последующего отображения в отчёте.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from refnorm.core.models import NormalizationResult, Record


def load_records(
    path: str | Path, column: str, gold_column: str | None = None
) -> list[Record]:
    """Загрузить записи справочника из CSV или JSON.

    Args:
        path: путь к файлу (.csv или .json).
        column: имя колонки с нормализуемым значением.
        gold_column: имя колонки с эталонным кластером (опционально).

    Returns:
        Список записей с заполненными id, value, fields и (опц.) gold_cluster.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    if path.suffix.lower() == ".json":
        # orient="records" — ожидается список объектов; иначе ключи стали бы
        # колонками и нормализуемое поле «потерялось» бы.
        frame = pd.read_json(path, orient="records")
    else:
        frame = pd.read_csv(path)

    if column not in frame.columns:
        raise ValueError(
            f"Колонка '{column}' не найдена. Доступны: {list(frame.columns)}"
        )

    # Служебные колонки исключаем из произвольных полей записи.
    field_cols = [c for c in frame.columns if c not in (column, gold_column)]

    records: list[Record] = []
    # id назначаем по позиции (0..n-1) — гарантированно уникален независимо от
    # индекса исходного файла; это важно для последующей кластеризации.
    for position, (_, row) in enumerate(frame.iterrows()):
        gold = None
        if gold_column and gold_column in frame.columns and pd.notna(row[gold_column]):
            gold = int(row[gold_column])
        records.append(Record(
            id=position,
            value="" if pd.isna(row[column]) else str(row[column]),
            fields={k: row[k] for k in field_cols},
            gold_cluster=gold,
        ))
    return records


def save_result_csv(result: NormalizationResult, path: str | Path) -> Path:
    """Сохранить результат нормализации в CSV.

    Каждая запись дополняется нормализованным значением, идентификатором
    кластера и канонической формой её кластера.
    """
    canonical_by_cluster = {c.id: c.canonical_value for c in result.clusters}
    rows = [
        {
            "id": r.id,
            "value": r.value,
            "normalized": r.normalized,
            "cluster_id": r.cluster_id,
            "canonical": canonical_by_cluster.get(r.cluster_id, ""),
        }
        for r in result.records
    ]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    return out
