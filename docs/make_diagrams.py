"""Диаграммы для пояснительной записки (HTML+CSS → PNG через Playwright)."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "docs" / "screenshots"
SHOTS.mkdir(parents=True, exist_ok=True)

CSS = """
<style>
* { box-sizing:border-box; font-family:'Segoe UI',Arial,sans-serif; }
body { margin:0; padding:26px; background:#fff; }
.diagram { display:inline-block; }
.title { font-size:18px; font-weight:700; color:#2e5266; margin-bottom:18px;
         text-align:center; }
.col { display:flex; flex-direction:column; align-items:center; gap:12px; }
.row { display:flex; align-items:center; justify-content:center; gap:14px; }
.box { border:2px solid #2e5266; border-radius:8px; padding:9px 13px;
       background:#eef4f7; color:#1f2933; text-align:center; min-width:120px; }
.box b { font-size:14px; } .box small { color:#51606b; font-size:11.5px; }
.accent { background:#dcebd6; border-color:#4a7a3a; }
.ml { background:#e7e0f3; border-color:#5b3a8a; }
.warn { background:#f7e6cf; border-color:#b5762a; }
.arrow-down { color:#2e5266; font-size:22px; }
.arrow { color:#2e5266; font-size:24px; font-weight:bold; }
.card { border:2px solid #2e5266; border-radius:8px; overflow:hidden; min-width:210px; }
.card .h { background:#2e5266; color:#fff; padding:6px 11px; font-weight:700;
           font-size:13.5px; }
.card .b { padding:7px 11px; font-size:12px; line-height:1.5;
           font-family:'Consolas',monospace; }
.step { display:flex; align-items:flex-start; gap:11px; padding:7px 0; }
.num { flex:none; width:26px; height:26px; border-radius:50%; background:#5b3a8a;
       color:#fff; display:flex; align-items:center; justify-content:center;
       font-weight:700; font-size:13px; }
.step .t { padding-top:2px; font-size:13px; } .step .t b { color:#2e5266; }
</style>
"""

ARCH = CSS + """
<div class="diagram"><div class="title">Рисунок 1 — Архитектура и поток данных модуля refnorm</div>
<div class="col">
  <div class="box warn"><b>Справочник</b><br><small>CSV / JSON</small></div>
  <div class="arrow-down">▼</div>
  <div class="box"><b>Loader (ingest)</b><br><small>pandas → список Record</small></div>
  <div class="arrow-down">▼</div>
  <div class="box accent"><b>Normalizer</b><br><small>регистр, омоглифы, сокращения</small></div>
  <div class="arrow-down">▼</div>
  <div class="row">
    <div class="box"><b>Blocking</b><br><small>мульти-ключ,<br>пары-кандидаты</small></div>
    <div class="arrow">→</div>
    <div class="box ml"><b>Features</b><br><small>RapidFuzz<br>7 метрик</small></div>
    <div class="arrow">→</div>
    <div class="box ml"><b>ML-классификатор</b><br><small>LogisticRegression</small></div>
  </div>
  <div class="arrow-down">▼ пары-дубликаты (порог 0.75) ▼</div>
  <div class="row">
    <div class="box accent"><b>Clustering</b><br><small>DSU / связные компоненты</small></div>
    <div class="arrow">→</div>
    <div class="box accent"><b>Canonical</b><br><small>медоид + чистота</small></div>
  </div>
  <div class="arrow-down">▼ Service (оркестратор) → NormalizationResult ▼</div>
  <div class="row">
    <div class="box"><b>HTML-отчёт</b></div>
    <div class="box"><b>JSON</b></div>
    <div class="box"><b>CSV</b></div>
    <div class="box"><b>Метрики</b></div>
  </div>
</div></div>
"""

CLASSES = CSS + """
<div class="diagram"><div class="title">Рисунок 2 — Диаграмма классов</div>
<div class="col">
  <div class="row" style="align-items:flex-start">
    <div class="card"><div class="h">Record</div><div class="b">+ id: int<br>+ value: str<br>+ normalized: str<br>+ cluster_id: int?<br>+ gold_cluster: int?</div></div>
    <div class="card"><div class="h">Cluster</div><div class="b">+ id: int<br>+ member_ids: list<br>+ canonical_id: int?<br>+ canonical_value<br>+ size</div></div>
    <div class="card"><div class="h">DedupMetrics</div><div class="b">+ tp/fp/fn/tn<br>+ precision<br>+ recall<br>+ f1</div></div>
    <div class="card"><div class="h">NormalizationResult</div><div class="b">+ records[]<br>+ clusters[]<br>+ metrics<br>+ stats()</div></div>
  </div>
  <div class="row" style="align-items:flex-start">
    <div class="card ml" style="border-color:#5b3a8a"><div class="h" style="background:#5b3a8a">DuplicateClassifier</div><div class="b">Pipeline(Scaler+LogReg)<br>+ fit / predict_proba<br>+ build_training_data<br>+ save / load</div></div>
    <div class="card"><div class="h">NormalizationService</div><div class="b">+ run(records)<br>  → NormalizationResult<br>(фасад конвейера)</div></div>
  </div>
</div></div>
"""

PIPE = CSS + """
<div class="diagram" style="max-width:760px"><div class="title">Рисунок 3 — Конвейер обработки справочника</div>
<div>
  <div class="step"><div class="num">1</div><div class="t"><b>Loader</b> читает CSV/JSON в список <b>Record</b> (id по позиции).</div></div>
  <div class="step"><div class="num">2</div><div class="t"><b>Normalizer</b>: нижний регистр, омоглифы (смешанные токены), раскрытие ОПФ-сокращений.</div></div>
  <div class="step"><div class="num">3</div><div class="t"><b>Blocking</b> (мульти-ключ) формирует пары-кандидаты, отсекая непохожие быстрым сходством.</div></div>
  <div class="step"><div class="num">4</div><div class="t"><b>Features</b>: 7 метрик RapidFuzz на пару нормализованных строк.</div></div>
  <div class="step"><div class="num">5</div><div class="t"><b>ML-классификатор</b> предсказывает вероятность «дубликат»; порог 0.75.</div></div>
  <div class="step"><div class="num">6</div><div class="t"><b>Clustering</b> (DSU): связные компоненты пар-дубликатов → кластеры.</div></div>
  <div class="step"><div class="num">7</div><div class="t"><b>Canonical</b>: для каждого кластера выбирается «чистый» медоид.</div></div>
  <div class="step"><div class="num">8</div><div class="t"><b>Reporter</b> формирует HTML/JSON/CSV; при наличии эталона считаются метрики.</div></div>
</div></div>
"""

DIAGRAMS = {"diag_architecture.png": ARCH, "diag_classes.png": CLASSES,
            "diag_pipeline.png": PIPE}


def main() -> None:
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1000, "height": 800},
                                device_scale_factor=2)
        for name, html in DIAGRAMS.items():
            page.set_content(html, wait_until="networkidle")
            page.locator(".diagram").screenshot(path=str(SHOTS / name))
            print("  [ok]", name)
        browser.close()


if __name__ == "__main__":
    main()
