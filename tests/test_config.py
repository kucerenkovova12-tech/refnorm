"""Тесты конфигурации."""

from __future__ import annotations

import pytest

from refnorm.core.config import NormalizeConfig


def test_defaults():
    cfg = NormalizeConfig()
    assert cfg.dup_threshold == 0.75
    assert cfg.expand_abbreviations is True


def test_validation():
    with pytest.raises(ValueError):
        NormalizeConfig(dup_threshold=1.5)
    with pytest.raises(ValueError):
        NormalizeConfig(block_prefix=0)
    with pytest.raises(ValueError):
        NormalizeConfig(min_block_similarity=200)


def test_from_yaml(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("column: name\ndup_threshold: 0.6\n", encoding="utf-8")
    cfg = NormalizeConfig.from_yaml(path)
    assert cfg.column == "name"
    assert cfg.dup_threshold == 0.6
