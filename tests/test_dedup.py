"""Тесты подсистемы дедупликации: признаки, блокировка, кластеры, канон."""

from __future__ import annotations

from refnorm.core.models import Cluster, Record
from refnorm.dedup.blocking import candidate_pairs
from refnorm.dedup.canonical import assign_canonical
from refnorm.dedup.cluster import build_clusters
from refnorm.dedup.features import FEATURE_NAMES, pair_features


def _rec(i, value, normalized):
    r = Record(id=i, value=value)
    r.normalized = normalized
    return r


def test_features_length_and_range():
    feats = pair_features("завод прогресс", "прогресс завод")
    assert len(feats) == len(FEATURE_NAMES)
    assert all(0.0 <= f <= 100.0 for f in feats)


def test_features_identical_max():
    feats = pair_features("ромашка", "ромашка")
    assert feats[0] == 100.0  # ratio


def test_features_token_sort_order_invariant():
    a = pair_features("завод прогресс", "прогресс завод")
    # token_sort_ratio (индекс 2) для перестановки = 100
    assert a[2] == 100.0


def test_candidate_pairs_groups_reorder():
    records = [
        _rec(0, "Завод Прогресс", "завод прогресс"),
        _rec(1, "Прогресс Завод", "прогресс завод"),
        _rec(2, "Ромашка", "ромашка"),
    ]
    pairs = candidate_pairs(records, block_prefix=4, min_similarity=70)
    assert (0, 1) in pairs
    assert (0, 2) not in pairs


def test_candidate_pairs_catch_corrupted_first_token():
    # искажён первый по алфавиту токен, но общий второй токен ловит пару
    records = [
        _rec(0, "Завод Прогресс", "завод прогресс"),
        _rec(1, "Зовад Прогресс", "зовад прогресс"),
    ]
    pairs = candidate_pairs(records, block_prefix=4, min_similarity=70)
    assert (0, 1) in pairs  # мульти-ключевая блокировка по токену «прогресс»


def test_blocking_recall_metric():
    from refnorm.evaluation import blocking_recall
    records = [
        _rec(0, "a", "завод прогресс"),
        _rec(1, "b", "прогресс завод"),
        _rec(2, "c", "ромашка"),
    ]
    records[0].gold_cluster = 0
    records[1].gold_cluster = 0
    records[2].gold_cluster = 1
    pairs = candidate_pairs(records, block_prefix=4, min_similarity=70)
    # единственная gold-пара (0,1) поймана блокировкой -> recall = 1.0
    assert blocking_recall(records, pairs) == 1.0


def test_build_clusters_connected_components():
    records = [_rec(i, f"v{i}", f"v{i}") for i in range(4)]
    clusters = build_clusters(records, [(0, 1), (1, 2)])
    # 0-1-2 в один кластер, 3 отдельно
    assert records[0].cluster_id == records[1].cluster_id == records[2].cluster_id
    assert records[3].cluster_id != records[0].cluster_id
    assert len(clusters) == 2


def test_assign_canonical_prefers_clean():
    records = [
        _rec(0, "ЗАВОД  ПРОГРЕСС.", "завод прогресс"),
        _rec(1, "Завод Прогресс", "завод прогресс"),
    ]
    clusters = [Cluster(id=0, member_ids=[0, 1])]
    assign_canonical(clusters, records)
    # каноническим должен стать «чистый» вариант без верхнего регистра/точки
    assert clusters[0].canonical_value == "Завод Прогресс"


def test_assign_canonical_singleton():
    records = [_rec(0, "Ромашка", "ромашка")]
    clusters = [Cluster(id=0, member_ids=[0])]
    assign_canonical(clusters, records)
    assert clusters[0].canonical_id == 0
    assert clusters[0].canonical_value == "Ромашка"
