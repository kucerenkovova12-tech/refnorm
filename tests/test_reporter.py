"""Тесты подсистемы отчётности и метрик пар."""

from __future__ import annotations

import json

from refnorm.core.models import Cluster, NormalizationResult, Record
from refnorm.evaluation.metrics import pair_metrics
from refnorm.reporting import Reporter


def _result():
    records = [
        Record(id=0, value="ООО Ромашка", normalized="ромашка ...", cluster_id=0),
        Record(id=1, value="Ромашка", normalized="ромашка", cluster_id=0),
        Record(id=2, value="Прогресс", normalized="прогресс", cluster_id=1),
    ]
    clusters = [
        Cluster(id=0, member_ids=[0, 1], canonical_id=0, canonical_value="ООО Ромашка"),
        Cluster(id=1, member_ids=[2], canonical_id=2, canonical_value="Прогресс"),
    ]
    return NormalizationResult(records=records, clusters=clusters)


def test_pair_metrics_perfect():
    records = [
        Record(id=0, value="a", cluster_id=0, gold_cluster=0),
        Record(id=1, value="b", cluster_id=0, gold_cluster=0),
        Record(id=2, value="c", cluster_id=1, gold_cluster=1),
    ]
    m = pair_metrics(records)
    assert m.tp == 1 and m.fp == 0 and m.fn == 0
    assert m.precision == 1.0 and m.recall == 1.0


def test_pair_metrics_counts_fp_fn():
    records = [
        Record(id=0, value="a", cluster_id=0, gold_cluster=0),
        Record(id=1, value="b", cluster_id=0, gold_cluster=1),  # ошибочно слиты
        Record(id=2, value="c", cluster_id=1, gold_cluster=1),  # ошибочно разделены
    ]
    m = pair_metrics(records)
    assert m.fp == 1  # (0,1) предсказаны вместе, эталон разный
    assert m.fn == 1  # (1,2) эталон вместе, предсказаны раздельно


def test_html_report_contains_canonical(tmp_path):
    html = Reporter(_result()).to_html()
    assert "ООО Ромашка" in html
    assert "<!DOCTYPE html>" in html


def test_html_escapes_values():
    records = [
        Record(id=0, value="<script>x</script>", normalized="x", cluster_id=0),
        Record(id=1, value="dup", normalized="x", cluster_id=0),
    ]
    clusters = [Cluster(id=0, member_ids=[0, 1], canonical_id=0,
                        canonical_value="<script>x</script>")]
    html = Reporter(NormalizationResult(records=records, clusters=clusters)).to_html()
    assert "<script>x</script>" not in html
    assert "&lt;script&gt;" in html


def test_json_report_structure(tmp_path):
    path = Reporter(_result()).write_json(tmp_path / "r.json")
    data = json.loads(path.read_text("utf-8"))
    assert data["stats"]["total_records"] == 3
    assert len(data["clusters"]) == 1  # только группа дубликатов
