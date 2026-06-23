"""Поиск и устранение дубликатов: признаки, блокировка, модель, кластеризация."""

from refnorm.dedup.blocking import candidate_pairs
from refnorm.dedup.canonical import assign_canonical
from refnorm.dedup.cluster import build_clusters
from refnorm.dedup.features import FEATURE_NAMES, pair_features
from refnorm.dedup.model import DuplicateClassifier

__all__ = [
    "candidate_pairs",
    "pair_features",
    "FEATURE_NAMES",
    "DuplicateClassifier",
    "build_clusters",
    "assign_canonical",
]
