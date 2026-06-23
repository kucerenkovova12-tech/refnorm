"""Печать дерева исходников проекта (для скриншота структуры)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", "reports",
        "screenshots", "htmlcov", ".venv", "venv"}


def walk(directory: Path, prefix: str = "") -> None:
    entries = [e for e in sorted(directory.iterdir(), key=lambda p: (p.is_file(), p.name))
               if e.name not in SKIP and not e.name.endswith(".egg-info")
               and not e.name.endswith(".joblib")]
    for i, entry in enumerate(entries):
        last = i == len(entries) - 1
        print(prefix + ("└── " if last else "├── ") + entry.name
              + ("/" if entry.is_dir() else ""))
        if entry.is_dir():
            walk(entry, prefix + ("    " if last else "│   "))


if __name__ == "__main__":
    print(ROOT.name + "/")
    walk(ROOT)
