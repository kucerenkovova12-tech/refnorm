"""Построение отчётов о нормализации справочника (HTML и JSON).

HTML формируется шаблонизатором Jinja2 с принудительным автоэкранированием
(в отчёт попадают произвольные значения из справочника). JSON предназначен для
интеграций и автоматической проверки.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from refnorm.core.models import NormalizationResult

TEMPLATE_DIR = Path(__file__).parent / "templates"


class Reporter:
    """Генератор отчётов по результату нормализации."""

    def __init__(
        self, result: NormalizationResult, model_coeffs: dict[str, float] | None = None
    ) -> None:
        self._result = result
        self._model_coeffs = model_coeffs or {}
        # autoescape=True обязателен: значения берутся из внешнего справочника.
        self._env = Environment(
            loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=True
        )

    def _context(self) -> dict:
        by_id = {r.id: r for r in self._result.records}
        clusters = sorted(
            self._result.duplicate_clusters, key=lambda c: c.size, reverse=True
        )
        cluster_view = [
            {
                "id": c.id,
                "size": c.size,
                "canonical": c.canonical_value,
                "members": [by_id[m].value for m in c.member_ids
                            if m != c.canonical_id and m in by_id],
            }
            for c in clusters
        ]
        return {
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "stats": self._result.stats(),
            "metrics": self._result.metrics.to_dict() if self._result.metrics else None,
            "clusters": cluster_view,
            "coeffs": sorted(
                self._model_coeffs.items(), key=lambda kv: abs(kv[1]), reverse=True
            ),
        }

    def to_html(self) -> str:
        """Отрендерить HTML-отчёт в строку."""
        return self._env.get_template("report.html.j2").render(**self._context())

    def write_html(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_html(), encoding="utf-8")
        return out

    def write_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stats": self._result.stats(),
            "metrics": self._result.metrics.to_dict() if self._result.metrics else None,
            "clusters": [
                {"id": c.id, "size": c.size, "canonical": c.canonical_value,
                 "members": c.member_ids}
                for c in self._result.duplicate_clusters
            ],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
        return out
