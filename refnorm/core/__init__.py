"""Ядро: модели данных и конфигурация."""

from refnorm.core.config import NormalizeConfig
from refnorm.core.models import (
    Cluster,
    DedupMetrics,
    NormalizationResult,
    Record,
)

__all__ = [
    "NormalizeConfig",
    "Record",
    "Cluster",
    "DedupMetrics",
    "NormalizationResult",
]
