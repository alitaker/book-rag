"""Configurazione tipizzata con override da variabili d'ambiente.

Uso:
    cfg = load_config("config.yaml")
    cfg.llm.model
    cfg.get("retrieval.final_k", 8)
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict

import yaml

_ENV_PREFIX = "RAG__"
_MISSING = object()


class Config(dict):
    """Dizionario con accesso a attributi ricorsivo."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover
            raise AttributeError(item) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[item] = value
        return value

    def get_path(self, dotted: str, default: Any = _MISSING) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                if default is _MISSING:
                    raise KeyError(dotted)
                return default
        return node

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(dict(self))


def _coerce(raw: str) -> Any:
    low = raw.strip().lower()
    if low in {"true", "yes", "on"}:
        return True
    if low in {"false", "no", "off"}:
        return False
    if low in {"null", "none", "~"}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _apply_env_overrides(cfg: Dict[str, Any]) -> None:
    for key, raw in os.environ.items():
        if not key.startswith(_ENV_PREFIX):
            continue
        path = key[len(_ENV_PREFIX):].lower().split("__")
        node = cfg
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                break
        else:
            node[path[-1]] = _coerce(raw)


def _resolve_paths(cfg: Dict[str, Any], base_dir: Path) -> None:
    """Rende assoluti i path relativi alla directory del config."""
    paths = cfg.setdefault("paths", {})
    for key, value in list(paths.items()):
        if value is None:
            continue
        p = Path(str(value)).expanduser()
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        paths[key] = str(p)


def load_config(path: str | os.PathLike | None = None) -> Config:
    cfg: Dict[str, Any] = {}
    if path:
        cfg_path = Path(path).expanduser().resolve()
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        base_dir = cfg_path.parent
    else:
        base_dir = Path.cwd()

    _apply_env_overrides(cfg)
    _resolve_paths(cfg, base_dir)

    paths = cfg.setdefault("paths", {})
    data_dir = Path(paths.get("data_dir", base_dir / "data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    paths.setdefault("data_dir", str(data_dir))
    for key, sub in (
        ("qdrant_path", "qdrant"),
        ("models_dir", "models"),
        ("knowledge_dir", "knowledge"),
        ("cache_dir", "cache"),
    ):
        paths.setdefault(key, str(data_dir / sub))
        Path(paths[key]).mkdir(parents=True, exist_ok=True)
    paths.setdefault("catalog", str(data_dir / "catalog.json"))

    return Config(cfg)


def setup_logging(cfg: Config) -> None:
    import logging

    level = str(cfg.get_path("logging.level", "INFO")).upper()
    log_file = cfg.get_path("logging.file", None)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )
