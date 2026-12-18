"""Загрузка единого конфигурационного файла (FR-13)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Читает config.yaml. Пути в конфиге считаются от папки, где лежит сам файл."""
    candidates = []
    if path:
        candidates.append(Path(path))
    else:
        candidates += [Path.cwd() / "config.yaml", PROJECT_ROOT / "config.yaml"]
    for p in candidates:
        if p.exists():
            with open(p, encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            cfg["_root"] = p.resolve().parent
            cfg["_path"] = str(p.resolve())
            return cfg
    raise FileNotFoundError(
        "Не найден config.yaml. Запускайте команды из корня проекта или укажите --config <путь>."
    )


def path_of(cfg: dict, key: str) -> Path:
    """Абсолютный путь из секции paths."""
    return (cfg["_root"] / cfg["paths"][key]).resolve()


def rel_path(cfg: dict, value: str | Path) -> Path:
    """Абсолютный путь от корня проекта для произвольного значения из конфига."""
    p = Path(value)
    return p if p.is_absolute() else (cfg["_root"] / p).resolve()


def work_path(cfg: dict, *parts: str) -> Path:
    p = path_of(cfg, "work_dir").joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True) if p.suffix else p.mkdir(parents=True, exist_ok=True)
    return p


def out_path(cfg: dict, *parts: str) -> Path:
    p = path_of(cfg, "outputs_dir").joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True) if p.suffix else p.mkdir(parents=True, exist_ok=True)
    return p
