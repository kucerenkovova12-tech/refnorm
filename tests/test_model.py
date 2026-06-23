"""Тесты модели классификации дубликатов."""

from __future__ import annotations

import numpy as np
import pytest

from refnorm.dedup.features import FEATURE_NAMES
from refnorm.dedup.model import DuplicateClassifier


def test_build_training_data_has_both_classes(dataset, config):
    from refnorm.normalize.pipeline import Normalizer
    Normalizer(config).apply(dataset)
    x, y, pairs = DuplicateClassifier.build_training_data(
        dataset, config.block_prefix, config.min_block_similarity
    )
    assert x.shape[0] == len(y) == len(pairs)
    assert x.shape[1] == len(FEATURE_NAMES)
    assert set(y.tolist()) == {0, 1}  # есть и дубликаты, и неповторы


def test_predict_requires_fit():
    clf = DuplicateClassifier()
    with pytest.raises(RuntimeError):
        clf.predict_proba(np.zeros((1, len(FEATURE_NAMES))))


def test_fit_predict_range(trained_classifier):
    probs = trained_classifier.predict_proba(
        np.full((3, len(FEATURE_NAMES)), 100.0)
    )
    assert probs.shape == (3,)
    assert np.all((probs >= 0) & (probs <= 1))


def test_high_similarity_predicts_duplicate(trained_classifier):
    # вектор полного сходства должен давать высокую вероятность дубликата
    full = np.full((1, len(FEATURE_NAMES)), 100.0)
    assert trained_classifier.predict_proba(full)[0] > 0.5


def test_coefficients_named(trained_classifier):
    coeffs = trained_classifier.coefficients()
    assert set(coeffs) == set(FEATURE_NAMES)


def test_save_load_roundtrip(trained_classifier, tmp_path):
    path = tmp_path / "model.joblib"
    trained_classifier.save(path)
    loaded = DuplicateClassifier.load(path)
    assert loaded.is_fitted
    x = np.full((1, len(FEATURE_NAMES)), 100.0)
    assert np.allclose(
        loaded.predict_proba(x), trained_classifier.predict_proba(x)
    )
