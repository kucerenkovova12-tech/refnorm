"""Графики для пояснительной записки (matplotlib → PNG).

Создаёт: веса признаков модели, метрики по нескольким сидам (с разбросом),
распределение предсказанных вероятностей и матрицу ошибок классификации пар.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SHOTS = ROOT / "docs" / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)

from refnorm.core.config import NormalizeConfig  # noqa: E402
from refnorm.datagen import SyntheticConfig, generate_dataset  # noqa: E402
from refnorm.dedup.blocking import candidate_pairs  # noqa: E402
from refnorm.dedup.features import FEATURE_NAMES, pair_features  # noqa: E402
from refnorm.dedup.model import DuplicateClassifier  # noqa: E402
from refnorm.evaluation import blocking_recall  # noqa: E402
from refnorm.normalize.pipeline import Normalizer  # noqa: E402
from refnorm.service import NormalizationService  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.titlesize"] = 13
ACCENT = "#2e5266"
PURPLE = "#5b3a8a"
GREEN = "#4a7a3a"
RED = "#b5333a"


def _split(records, seed):
    rnd = random.Random(seed)  # nosec B311
    gold = sorted({r.gold_cluster for r in records})
    rnd.shuffle(gold)
    tr = set(gold[: int(len(gold) * 0.6)])
    return ([r for r in records if r.gold_cluster in tr],
            [r for r in records if r.gold_cluster not in tr])


def _fit(train, config):
    Normalizer(config).apply(train)
    x, y, _ = DuplicateClassifier.build_training_data(
        train, config.block_prefix, config.min_block_similarity, seed=config.random_seed
    )
    return DuplicateClassifier(config.random_seed).fit(x, y)


def chart_coefficients(clf):
    coeffs = clf.coefficients()
    names = list(coeffs)
    vals = [coeffs[n] for n in names]
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([names[i] for i in order], [vals[i] for i in order], color=PURPLE)
    ax.set_title("Веса признаков логистической регрессии")
    ax.set_xlabel("Коэффициент")
    ax.axvline(0, color="#888", lw=0.8)
    fig.tight_layout()
    fig.savefig(SHOTS / "chart_coefficients.png", dpi=150)
    plt.close(fig)
    print("  [ok] chart_coefficients.png")


def chart_probs_and_confusion(clf, config, seed=42):
    records = generate_dataset(SyntheticConfig(seed=seed))
    train, test = _split(records, seed)
    clf = _fit(train, config)
    Normalizer(config).apply(test)
    pairs = candidate_pairs(test, config.block_prefix, config.min_block_similarity)
    feats = np.array([pair_features(test[i].normalized, test[j].normalized)
                      for i, j in pairs])
    probs = clf.predict_proba(feats)
    gold = np.array([1 if test[i].gold_cluster == test[j].gold_cluster else 0
                     for i, j in pairs])

    # Распределение вероятностей.
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(probs[gold == 1], bins=20, range=(0, 1), color=GREEN, alpha=0.8,
            label="дубликаты (эталон)")
    ax.hist(probs[gold == 0], bins=20, range=(0, 1), color=RED, alpha=0.6,
            label="не дубликаты")
    ax.axvline(config.dup_threshold, color=ACCENT, ls="--", label="порог 0.75")
    ax.set_title("Распределение предсказанной вероятности дубликата")
    ax.set_xlabel("P(дубликат)")
    ax.set_ylabel("Число пар")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SHOTS / "chart_prob_dist.png", dpi=150)
    plt.close(fig)
    print("  [ok] chart_prob_dist.png")

    # Матрица ошибок (пары).
    pred = (probs >= config.dup_threshold).astype(int)
    cm = np.zeros((2, 2), dtype=int)
    for g, p in zip(gold, pred, strict=True):
        cm[1 - g, 1 - p] += 1  # порядок: дубликат, не дубликат
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(cm, cmap="Blues")
    labels = ["дубликат", "не дубликат"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Эталон")
    ax.set_title("Матрица ошибок (пары записей)")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                    color="black", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(SHOTS / "chart_confusion.png", dpi=150)
    plt.close(fig)
    print("  [ok] chart_confusion.png")


def chart_benchmark(seeds=12):
    rows = {"Precision": [], "Recall": [], "F1": [], "Recall\nблокировки": []}
    for seed in range(seeds):
        config = NormalizeConfig(random_seed=seed)
        records = generate_dataset(SyntheticConfig(seed=seed))
        train, test = _split(records, seed)
        clf = _fit(train, config)
        result = NormalizationService(config, clf).run(test)
        pairs = candidate_pairs(test, config.block_prefix, config.min_block_similarity)
        m = result.metrics.to_dict()
        rows["Precision"].append(m["precision"])
        rows["Recall"].append(m["recall"])
        rows["F1"].append(m["f1"])
        rows["Recall\nблокировки"].append(blocking_recall(test, pairs))

    names = list(rows)
    means = [float(np.mean(rows[n])) for n in names]
    stds = [float(np.std(rows[n])) for n in names]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(names, means, yerr=stds, capsize=6,
                  color=[ACCENT, GREEN, PURPLE, "#b5762a"])
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Качество по {seeds} прогонам (среднее ± σ)")
    ax.set_ylabel("Значение метрики")
    for bar, mean in zip(bars, means, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.02, f"{mean:.2f}",
                ha="center", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(SHOTS / "chart_benchmark.png", dpi=150)
    plt.close(fig)
    print("  [ok] chart_benchmark.png")


def main() -> None:
    config = NormalizeConfig()
    records = generate_dataset(SyntheticConfig(seed=42))
    train, _ = _split(records, 42)
    clf = _fit(train, config)
    chart_coefficients(clf)
    chart_probs_and_confusion(clf, config)
    chart_benchmark()


if __name__ == "__main__":
    main()
