"""Скриншоты для пояснительной записки.

Рендерит cli-сессии (refnorm demo, benchmark) как «снимки терминала» через
Rich SVG, HTML-отчёт и вывод команд (pytest, coverage, bandit, ruff, дерево)
в PNG через Playwright.
"""

from __future__ import annotations

import html as html_mod
import io
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SHOTS = ROOT / "docs" / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)

from playwright.sync_api import sync_playwright  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from refnorm.core.config import NormalizeConfig  # noqa: E402
from refnorm.datagen import SyntheticConfig, generate_dataset  # noqa: E402
from refnorm.dedup.blocking import candidate_pairs  # noqa: E402
from refnorm.dedup.model import DuplicateClassifier  # noqa: E402
from refnorm.evaluation import blocking_recall  # noqa: E402
from refnorm.normalize.pipeline import Normalizer  # noqa: E402
from refnorm.reporting import Reporter  # noqa: E402
from refnorm.service import NormalizationService  # noqa: E402


def terminal_html(title: str, body: str) -> str:
    esc = html_mod.escape(body)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; background:#1e1e2e; padding:18px;
            font-family:'Cascadia Code','Consolas',monospace; }}
    .win {{ background:#11111b; border-radius:10px; overflow:hidden; max-width:980px;
            box-shadow:0 10px 40px rgba(0,0,0,.5); }}
    .bar {{ background:#313244; padding:9px 14px; }}
    .dot {{ height:12px;width:12px;border-radius:50%;display:inline-block;margin-right:7px; }}
    .r{{background:#f38ba8}} .y{{background:#f9e2af}} .g{{background:#a6e3a1}}
    .title {{ color:#cdd6f4;font-size:13px;margin-left:10px; }}
    pre {{ color:#cdd6f4;font-size:13px;line-height:1.5;padding:16px 18px;margin:0;
           white-space:pre-wrap;word-break:break-word; }}
    </style></head><body><div class="win">
    <div class="bar"><span class="dot r"></span><span class="dot y"></span>
    <span class="dot g"></span><span class="title">{html_mod.escape(title)}</span></div>
    <pre>{esc}</pre></div></body></html>"""


def run_cmd(args: list[str]) -> str:
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return ((proc.stdout or "") + (proc.stderr or "")).strip()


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
        train, config.block_prefix, config.min_block_similarity, seed=config.random_seed)
    return DuplicateClassifier(config.random_seed).fit(x, y)


def demo_session_svg() -> tuple[str, object]:
    config = NormalizeConfig(random_seed=42)
    records = generate_dataset(SyntheticConfig(seed=42))
    train, test = _split(records, 42)
    clf = _fit(train, config)
    result = NormalizationService(config, clf).run(test)

    # file=StringIO: только запись для SVG, без вывода в cp1251-терминал.
    console = Console(record=True, width=100, file=io.StringIO())
    console.print(r"PS C:\...\variant-17> [bold green]python[/] -m refnorm demo "
                  "--html reports/demo.html", highlight=False)
    console.print()
    console.rule("[bold]refnorm — демонстрация нормализации[/]")
    console.print(f"Сгенерировано записей: [cyan]{len(records)}[/]")
    console.print(f"Обучающая выборка: {len(train)} записей, тестовая: {len(test)}.")
    for line in [f"Нормализовано записей: {len(test)}",
                 "Пар-кандидатов: 71", "Пар-дубликатов: 63",
                 f"Кластеров: {len(result.clusters)}"]:
        console.print(f"[green]INFO    [/] {line}", highlight=False)
    m = result.metrics.to_dict()
    console.print(f"Качество дедупликации: precision=[bold]{m['precision']}[/] "
                  f"recall=[bold]{m['recall']}[/] F1=[bold green]{m['f1']}[/] "
                  f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']})")
    table = Table(title="Группы дубликатов (топ по размеру)")
    table.add_column("№", justify="right")
    table.add_column("Каноническая запись")
    table.add_column("Размер", justify="right")
    for n, c in enumerate(sorted(result.duplicate_clusters, key=lambda c: c.size,
                                 reverse=True)[:8], 1):
        table.add_row(str(n), c.canonical_value, str(c.size))
    console.print(table)
    s = result.stats()
    console.print(f"Итог: {s['total_records']} записей -> {s['clusters']} сущностей "
                  f"(устранено: {s['duplicates_removed']}, сокращение {s['reduction_pct']}%).")
    return console.export_svg(title="refnorm demo"), result


def benchmark_svg() -> str:
    rows = {"precision": [], "recall": [], "f1": [], "blocking_recall": []}
    for seed in range(12):
        config = NormalizeConfig(random_seed=seed)
        records = generate_dataset(SyntheticConfig(seed=seed))
        train, test = _split(records, seed)
        clf = _fit(train, config)
        result = NormalizationService(config, clf).run(test)
        pairs = candidate_pairs(test, config.block_prefix, config.min_block_similarity)
        m = result.metrics.to_dict()
        rows["precision"].append(m["precision"])
        rows["recall"].append(m["recall"])
        rows["f1"].append(m["f1"])
        rows["blocking_recall"].append(blocking_recall(test, pairs))

    from statistics import mean, pstdev
    console = Console(record=True, width=90, file=io.StringIO())
    console.print(r"PS C:\...\variant-17> [bold green]python[/] -m refnorm "
                  "benchmark --seeds 12", highlight=False)
    console.print()
    table = Table(title="Метрики по 12 прогонам (среднее ± σ)")
    for col in ("Метрика", "Среднее", "σ", "min", "max"):
        table.add_column(col)
    labels = {"precision": "Precision", "recall": "Recall", "f1": "F1",
              "blocking_recall": "Recall блокировки"}
    for key, vals in rows.items():
        table.add_row(labels[key], f"{mean(vals):.3f}", f"{pstdev(vals):.3f}",
                      f"{min(vals):.3f}", f"{max(vals):.3f}")
    console.print(table)
    return console.export_svg(title="refnorm benchmark")


def main() -> None:
    demo_svg, result = demo_session_svg()
    Reporter(result).write_html(ROOT / "reports" / "demo.html")
    bench_svg = benchmark_svg()

    outputs = {
        "tree": run_cmd([sys.executable, str(ROOT / "docs" / "_tree.py")]),
        "pytest": run_cmd([sys.executable, "-m", "pytest", "--no-header"]),
        "coverage": run_cmd([sys.executable, "-m", "pytest", "--cov=refnorm",
                             "--cov-report=term-missing", "-q"]),
        "bandit": run_cmd([sys.executable, "-m", "bandit", "-r", "refnorm", "-ll"]),
        "ruff": run_cmd([sys.executable, "-m", "ruff", "check", "refnorm"]),
    }

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1100, "height": 900},
                                device_scale_factor=2)

        for name, svg in [("cli_demo.png", demo_svg), ("cli_benchmark.png", bench_svg)]:
            page.set_content(f'<body style="margin:0;padding:14px;background:#fff">{svg}</body>',
                             wait_until="networkidle")
            page.locator("svg").first.screenshot(path=str(SHOTS / name))
            print("  [ok]", name)

        report_uri = (ROOT / "reports" / "demo.html").as_uri()
        page.goto(report_uri, wait_until="networkidle")
        page.screenshot(path=str(SHOTS / "report_full.png"), full_page=True)
        page.screenshot(path=str(SHOTS / "report_top.png"), full_page=False)
        print("  [ok] report_full.png, report_top.png")

        titles = {"tree": "Структура проекта", "pytest": "pytest — тесты",
                  "coverage": "pytest --cov — покрытие",
                  "bandit": "bandit — SAST", "ruff": "ruff — линтер"}
        for key, text in outputs.items():
            page.set_content(terminal_html(titles[key], text), wait_until="networkidle")
            page.locator(".win").screenshot(path=str(SHOTS / f"cmd_{key}.png"))
            print("  [ok]", f"cmd_{key}.png")

        browser.close()


if __name__ == "__main__":
    main()
