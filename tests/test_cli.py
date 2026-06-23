"""Smoke-тесты интерфейса командной строки."""

from __future__ import annotations

import pandas as pd
from click.testing import CliRunner

from refnorm.cli import cli


def test_version():
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "1.0.0" in result.output


def test_demo_runs(tmp_path):
    html = tmp_path / "demo.html"
    result = CliRunner().invoke(
        cli, ["demo", "--entities", "15", "--html", str(html)]
    )
    assert result.exit_code == 0, result.output
    assert html.exists()
    assert "F1" in result.output


def test_train_then_normalize(tmp_path):
    # размеченный набор -> обучение -> модель
    data = tmp_path / "ref.csv"
    pd.DataFrame({
        "value": ["ООО Ромашка", "ромашка ооо", "ОАО Прогресс", "прогресс оао"],
        "gold_cluster": [0, 0, 1, 1],
    }).to_csv(data, index=False, encoding="utf-8")
    model = tmp_path / "m.joblib"
    r1 = CliRunner().invoke(
        cli, ["train", str(data), "--gold-column", "gold_cluster",
              "--out", str(model)]
    )
    assert r1.exit_code == 0, r1.output
    assert model.exists()

    out_csv = tmp_path / "out.csv"
    r2 = CliRunner().invoke(
        cli, ["normalize", str(data), "--model", str(model), "--csv", str(out_csv)]
    )
    assert r2.exit_code == 0, r2.output
    assert out_csv.exists()


def test_benchmark_runs():
    result = CliRunner().invoke(cli, ["benchmark", "--seeds", "3"])
    assert result.exit_code == 0, result.output
    assert "F1" in result.output
    assert "блокировки" in result.output


def test_train_missing_file_clean_error(tmp_path):
    result = CliRunner().invoke(cli, ["train", str(tmp_path / "нет.csv")])
    assert result.exit_code != 0
    # внятное сообщение, а не сырой traceback
    assert "Traceback" not in result.output


def test_normalize_without_model_trains_synthetic(tmp_path):
    data = tmp_path / "ref.csv"
    pd.DataFrame({"value": ["ООО Ромашка", "ромашка ооо"]}).to_csv(
        data, index=False, encoding="utf-8"
    )
    result = CliRunner().invoke(cli, ["normalize", str(data)])
    assert result.exit_code == 0, result.output
    assert "синтетических" in result.output
