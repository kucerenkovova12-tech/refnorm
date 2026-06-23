"""Тесты моделей данных."""

from __future__ import annotations

from refnorm.core.models import Cluster, DedupMetrics, NormalizationResult, Record


def test_cluster_size_and_flag():
    c = Cluster(id=0, member_ids=[1, 2, 3])
    assert c.size == 3
    assert c.is_duplicate_group is True
    assert Cluster(id=1, member_ids=[5]).is_duplicate_group is False


def test_metrics_precision_recall_f1():
    m = DedupMetrics(tp=8, fp=2, fn=2, tn=10)
    assert m.precision == 0.8
    assert m.recall == 0.8
    assert round(m.f1, 3) == 0.8


def test_metrics_zero_safe():
    m = DedupMetrics()
    assert m.precision == 0.0 and m.recall == 0.0 and m.f1 == 0.0


def test_result_stats():
    recs = [Record(id=i, value=f"v{i}") for i in range(5)]
    clusters = [
        Cluster(id=0, member_ids=[0, 1, 2]),
        Cluster(id=1, member_ids=[3]),
        Cluster(id=2, member_ids=[4]),
    ]
    res = NormalizationResult(records=recs, clusters=clusters)
    stats = res.stats()
    assert stats["total_records"] == 5
    assert stats["clusters"] == 3
    assert stats["duplicate_clusters"] == 1
    assert stats["duplicates_removed"] == 2
    assert stats["reduction_pct"] == 40.0
