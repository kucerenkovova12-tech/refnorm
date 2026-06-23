"""Тесты загрузки/выгрузки справочников."""

from __future__ import annotations

import pandas as pd
import pytest

from refnorm.core.models import Cluster, NormalizationResult, Record
from refnorm.ingest import load_records, save_result_csv


def test_load_csv(tmp_path):
    path = tmp_path / "ref.csv"
    pd.DataFrame({"name": ["ООО Ромашка", "ОАО Прогресс"], "code": [1, 2]}).to_csv(
        path, index=False, encoding="utf-8"
    )
    records = load_records(path, column="name")
    assert len(records) == 2
    assert records[0].value == "ООО Ромашка"
    assert records[0].fields["code"] == 1


def test_load_json_with_gold(tmp_path):
    path = tmp_path / "ref.json"
    pd.DataFrame({"value": ["a", "b"], "gold_cluster": [0, 0]}).to_json(
        path, orient="records", force_ascii=False
    )
    records = load_records(path, column="value", gold_column="gold_cluster")
    assert all(r.gold_cluster == 0 for r in records)


def test_missing_column_raises(tmp_path):
    path = tmp_path / "ref.csv"
    pd.DataFrame({"x": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_records(path, column="name")


def test_save_result_csv(tmp_path):
    records = [Record(id=0, value="ООО Ромашка"), Record(id=1, value="Ромашка")]
    for r in records:
        r.normalized = "ромашка"
        r.cluster_id = 0
    result = NormalizationResult(
        records=records,
        clusters=[Cluster(id=0, member_ids=[0, 1], canonical_id=0,
                          canonical_value="ООО Ромашка")],
    )
    out = save_result_csv(result, tmp_path / "out.csv")
    frame = pd.read_csv(out)
    assert list(frame.columns) == ["id", "value", "normalized", "cluster_id", "canonical"]
    assert (frame["canonical"] == "ООО Ромашка").all()
