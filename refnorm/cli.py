"""Интерфейс командной строки модуля нормализации (Click + Rich).

Команды:
    demo       — демонстрация на синтетических данных с оценкой качества;
    train      — обучение модели на размеченном справочнике;
    normalize  — нормализация и дедупликация справочника обученной моделью.
"""

from __future__ import annotations

import logging
import random
import sys

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from refnorm import __version__
from refnorm.core.config import NormalizeConfig
from refnorm.core.models import Record
from refnorm.datagen import SyntheticConfig, generate_dataset
from refnorm.dedup.model import DuplicateClassifier
from refnorm.ingest import load_records, save_result_csv
from refnorm.normalize.pipeline import Normalizer
from refnorm.reporting import Reporter
from refnorm.service import NormalizationService

console = Console()


def _logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
    )


def train_classifier(
    records: list[Record], config: NormalizeConfig
) -> DuplicateClassifier:
    """Обучить классификатор дубликатов на размеченных записях."""
    Normalizer(config).apply(records)
    x, y, _ = DuplicateClassifier.build_training_data(
        records, config.block_prefix, config.min_block_similarity,
        seed=config.random_seed,
    )
    if len(set(y.tolist())) < 2:
        raise click.ClickException(
            "Недостаточно размеченных данных: нужны и дубликаты, и неповторы."
        )
    return DuplicateClassifier(config.random_seed).fit(x, y)


def _print_clusters(result, limit: int = 12) -> None:
    table = Table(title="Группы дубликатов (топ по размеру)")
    table.add_column("№", justify="right")
    table.add_column("Каноническая запись")
    table.add_column("Размер", justify="right")
    clusters = sorted(result.duplicate_clusters, key=lambda c: c.size, reverse=True)
    for n, c in enumerate(clusters[:limit], 1):
        table.add_row(str(n), c.canonical_value, str(c.size))
    console.print(table)


def _print_metrics(result) -> None:
    if not result.metrics:
        return
    m = result.metrics.to_dict()
    console.print(
        f"Качество дедупликации: precision=[bold]{m['precision']}[/] "
        f"recall=[bold]{m['recall']}[/] F1=[bold green]{m['f1']}[/] "
        f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']})"
    )


@click.group()
@click.version_option(__version__, prog_name="refnorm")
def cli() -> None:
    """refnorm — модуль автоматической нормализации справочников (НСИ)."""


@cli.command()
@click.option("--entities", default=33, help="Число эталонных сущностей.")
@click.option("--html", "html_path", default=None, help="Путь для HTML-отчёта.")
@click.option("--json", "json_path", default=None, help="Путь для JSON-отчёта.")
@click.option("--seed", default=42, help="Зерно ГПСЧ.")
@click.option("-v", "--verbose", is_flag=True)
def demo(entities, html_path, json_path, seed, verbose) -> None:
    """Демонстрация на синтетических данных с оценкой качества.

    Данные делятся на обучающую и тестовую части по сущностям; модель обучается
    на обучающей части и оценивается на ранее не виденных записях тестовой.
    """
    _logging(verbose)
    config = NormalizeConfig(random_seed=seed)

    console.rule("[bold]refnorm — демонстрация нормализации[/]")
    records = generate_dataset(SyntheticConfig(n_entities=entities, seed=seed))
    console.print(f"Сгенерировано записей: [cyan]{len(records)}[/]")

    # Разбиение по эталонным кластерам: 60% на обучение, 40% на тест.
    rnd = random.Random(seed)  # nosec B311 — не криптография, воспроизводимое разбиение
    gold_ids = sorted({r.gold_cluster for r in records})
    rnd.shuffle(gold_ids)
    split = int(len(gold_ids) * 0.6)
    train_ids = set(gold_ids[:split])
    train = [r for r in records if r.gold_cluster in train_ids]
    test = [r for r in records if r.gold_cluster not in train_ids]
    console.print(
        f"Обучающая выборка: {len(train)} записей, тестовая: {len(test)}."
    )

    classifier = train_classifier(train, config)
    result = NormalizationService(config, classifier).run(test)

    _print_metrics(result)
    _print_clusters(result)
    stats = result.stats()
    console.print(
        f"Итог: {stats['total_records']} записей -> {stats['clusters']} сущностей "
        f"(устранено дубликатов: {stats['duplicates_removed']}, "
        f"сокращение {stats['reduction_pct']}%)."
    )

    reporter = Reporter(result, classifier.coefficients())
    if html_path:
        console.print(f"HTML-отчёт: [green]{reporter.write_html(html_path)}[/]")
    if json_path:
        console.print(f"JSON-отчёт: [green]{reporter.write_json(json_path)}[/]")


@cli.command()
@click.option("--seeds", default=10, help="Число прогонов с разными зёрнами.")
@click.option("--entities", default=33, help="Число эталонных сущностей.")
@click.option("-v", "--verbose", is_flag=True)
def benchmark(seeds, entities, verbose) -> None:
    """Оценка качества по нескольким зёрнам: среднее и разброс метрик.

    Один прогон даёт нестабильную оценку (малый тест). Команда усредняет
    precision/recall/F1 и recall блокировки по нескольким случайным разбиениям
    и сообщает разброс — это честная агрегированная оценка метода.
    """
    from statistics import mean, pstdev

    from refnorm.dedup.blocking import candidate_pairs
    from refnorm.evaluation import blocking_recall

    _logging(verbose)
    console.rule("[bold]refnorm — оценка качества по сидам[/]")
    rows: dict[str, list[float]] = {"precision": [], "recall": [], "f1": [],
                                    "blocking_recall": []}

    for seed in range(seeds):
        config = NormalizeConfig(random_seed=seed)
        records = generate_dataset(SyntheticConfig(n_entities=entities, seed=seed))
        rnd = random.Random(seed)  # nosec B311 — воспроизводимое разбиение
        gold_ids = sorted({r.gold_cluster for r in records})
        rnd.shuffle(gold_ids)
        train_ids = set(gold_ids[: int(len(gold_ids) * 0.6)])
        train = [r for r in records if r.gold_cluster in train_ids]
        test = [r for r in records if r.gold_cluster not in train_ids]

        classifier = train_classifier(train, config)
        result = NormalizationService(config, classifier).run(test)
        pairs = candidate_pairs(
            test, config.block_prefix, config.min_block_similarity
        )
        m = result.metrics.to_dict()
        rows["precision"].append(m["precision"])
        rows["recall"].append(m["recall"])
        rows["f1"].append(m["f1"])
        rows["blocking_recall"].append(round(blocking_recall(test, pairs), 4))

    table = Table(title=f"Метрики по {seeds} прогонам (среднее ± σ)")
    table.add_column("Метрика")
    table.add_column("Среднее", justify="right")
    table.add_column("σ", justify="right")
    table.add_column("min", justify="right")
    table.add_column("max", justify="right")
    labels = {"precision": "Precision", "recall": "Recall", "f1": "F1",
              "blocking_recall": "Recall блокировки"}
    for key, vals in rows.items():
        table.add_row(
            labels[key], f"{mean(vals):.3f}", f"{pstdev(vals):.3f}",
            f"{min(vals):.3f}", f"{max(vals):.3f}",
        )
    console.print(table)


@cli.command()
@click.argument("data")
@click.option("--column", default="value", help="Колонка с наименованием.")
@click.option("--gold-column", default="gold_cluster", help="Колонка эталона.")
@click.option("--out", "out_path", default="model.joblib", help="Путь модели.")
@click.option("-v", "--verbose", is_flag=True)
def train(data, column, gold_column, out_path, verbose) -> None:
    """Обучить модель на размеченном справочнике DATA (CSV/JSON)."""
    _logging(verbose)
    config = NormalizeConfig(column=column)
    try:
        records = load_records(data, column, gold_column)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    classifier = train_classifier(records, config)
    classifier.save(out_path)
    console.print(f"Модель обучена и сохранена: [green]{out_path}[/]")


@cli.command()
@click.argument("data")
@click.option("--column", default="value", help="Колонка с наименованием.")
@click.option("--model", "model_path", default=None, help="Файл обученной модели.")
@click.option("--html", "html_path", default=None, help="Путь для HTML-отчёта.")
@click.option("--json", "json_path", default=None, help="Путь для JSON-отчёта.")
@click.option("--csv", "csv_path", default=None, help="Путь для CSV-результата.")
@click.option("-v", "--verbose", is_flag=True)
def normalize(data, column, model_path, html_path, json_path, csv_path, verbose) -> None:
    """Нормализовать и дедуплицировать справочник DATA (CSV/JSON)."""
    _logging(verbose)
    config = NormalizeConfig(column=column)
    try:
        records = load_records(data, column)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if model_path:
        try:
            classifier = DuplicateClassifier.load(model_path)
        except (FileNotFoundError, OSError, KeyError) as exc:
            raise click.ClickException(
                f"Не удалось загрузить модель '{model_path}': {exc}"
            ) from exc
    else:
        # Модель не задана — обучаем на синтетических данных «из коробки».
        console.print(
            "[yellow]Модель не указана: обучаю на синтетических данных.[/]"
        )
        synth = generate_dataset(SyntheticConfig(seed=config.random_seed))
        classifier = train_classifier(synth, config)

    result = NormalizationService(config, classifier).run(records)
    _print_clusters(result)
    stats = result.stats()
    console.print(
        f"Итог: {stats['total_records']} записей -> {stats['clusters']} сущностей "
        f"(сокращение {stats['reduction_pct']}%)."
    )

    reporter = Reporter(result)
    if html_path:
        console.print(f"HTML-отчёт: [green]{reporter.write_html(html_path)}[/]")
    if json_path:
        console.print(f"JSON-отчёт: [green]{reporter.write_json(json_path)}[/]")
    if csv_path:
        console.print(f"CSV-результат: [green]{save_result_csv(result, csv_path)}[/]")


def main() -> None:
    """Точка входа для console_scripts."""
    # На Windows консоль по умолчанию в cp1251 — принудительно переводим
    # вывод в UTF-8, чтобы кириллица и спецсимволы не вызывали UnicodeError.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass
    cli()


if __name__ == "__main__":
    main()
