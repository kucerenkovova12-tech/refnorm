"""Общие фикстуры pytest для refnorm."""

from __future__ import annotations

import pytest

from refnorm.core.config import NormalizeConfig
from refnorm.datagen import SyntheticConfig, generate_dataset
from refnorm.dedup.model import DuplicateClassifier
from refnorm.normalize.pipeline import Normalizer


@pytest.fixture
def config() -> NormalizeConfig:
    return NormalizeConfig()


@pytest.fixture
def dataset():
    """Небольшой детерминированный синтетический набор с разметкой."""
    return generate_dataset(SyntheticConfig(n_entities=15, seed=7))


@pytest.fixture
def trained_classifier(dataset, config) -> DuplicateClassifier:
    """Классификатор, обученный на синтетическом наборе."""
    Normalizer(config).apply(dataset)
    x, y, _ = DuplicateClassifier.build_training_data(
        dataset, config.block_prefix, config.min_block_similarity
    )
    return DuplicateClassifier(config.random_seed).fit(x, y)
