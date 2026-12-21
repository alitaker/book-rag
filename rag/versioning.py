"""Versioning del progetto.

Il progetto usa un versioning semantico "a tre livelli", pensato per un
singolo sviluppatore che modifica spesso il codice:

* ``patch`` (1.1.1 -> 1.1.2): correzioni e ritocchi che non cambiano le
  funzionalita' ne' l'interfaccia.
* ``minor`` (1.1.0 -> 1.2.0): una modifica reale ma non distruttiva
  (nuovo comando, nuovo parametro, miglioramento del comportamento).
  E' il caso piu' frequente: "1.1, 1.2, 1.3, ...".
* ``major`` (1.x -> 2.0.0): cambia una funzionalita' importante o
  l'architettura, oppure rompe la compatibilita' con indici/config
  esistenti.

La fonte di verita' e' il file ``VERSION`` nella radice del progetto.
``bump()`` aggiorna in un colpo solo:

1. ``VERSION``
2. ``rag/__init__.py`` (``__version__``)
3. ``pyproject.toml`` (``version = "..."``)
4. ``CHANGELOG.md`` (nuova voce in cima, con data e messaggio)

Uso da Python::

    from rag.versioning import bump, read_version, check_consistency

    info = bump("minor", "nuovo comando rag version")
    print(info["new"])          # 1.5.0

Uso da CLI::

    python -m rag version
    python -m rag version bump --minor -m "nuovo comando rag version"
    python -m rag version log -n 10
    python -m rag version check
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE = PROJECT_ROOT / "VERSION"
CHANGELOG_FILE = PROJECT_ROOT / "CHANGELOG.md"
PYPROJECT_FILE = PROJECT_ROOT / "pyproject.toml"
INIT_FILE = PROJECT_ROOT / "rag" / "__init__.py"

KINDS = ("major", "minor", "patch")
DEFAULT_KIND = "minor"

KIND_LABELS = {
    "major": "funzionalita' importante (major)",
    "minor": "modifica (minor)",
    "patch": "correzione (patch)",
}

CHANGELOG_HEADER = """# Changelog

Tutte le modifiche rilevanti del progetto, in ordine dalla piu' recente.

Convenzione delle versioni (semver adattato a un progetto locale):

- **major** (`2.0.0`, `3.0.0`): cambia una funzionalita' importante o
  l'architettura, oppure rompe la compatibilita' con indici e configurazioni
  esistenti.
- **minor** (`1.1.0`, `1.2.0`, `1.3.0`): modifica reale ma non distruttiva:
  nuovo comando, nuovo parametro, comportamento migliorato.
- **patch** (`1.1.1`): correzione di bug o ritocco senza cambi funzionali.

Ogni voce e' generata da `python -m rag version bump ...`.
"""

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_ENTRY_RE = re.compile(r"^##\s+\[([^\]]+)\]\s*(?:-\s*(.+))?$")
_UNRELEASED = {"non rilasciato", "unreleased", "non-rilasciato"}


class VersionError(RuntimeError):
    """Errore di lettura/scrittura della versione."""


# ------------------------------------------------------------------ lettura
def parse_version(text: str) -> Tuple[int, int, int]:
    """Converte ``"1.2.3"`` in ``(1, 2, 3)``."""
    m = _SEMVER_RE.match((text or "").strip())
    if not m:
        raise VersionError(
            f"Versione non valida: {text!r}. Atteso il formato MAJOR.MINOR.PATCH (es. 1.4.0)."
        )
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def format_version(parts: Tuple[int, int, int]) -> str:
    return f"{parts[0]}.{parts[1]}.{parts[2]}"


def read_version(root: Optional[Path] = None) -> str:
    """Legge la versione corrente da ``VERSION``.

    Se il file manca prova a dedurla da ``rag.__version__`` e infine dai
    metadati del pacchetto installato. Non solleva eccezioni se il file
    esiste ma e' invalido: in quel caso solleva ``VersionError`` perche'
    una versione malformata e' un errore da correggere subito.
    """
    path = (root / "VERSION") if root else VERSION_FILE
    if path.exists():
        raw = path.read_text(encoding="utf-8").strip()
        if raw:
            parse_version(raw)  # validazione
            return raw
    # fallback 1: __init__.py
    init = (root / "rag" / "__init__.py") if root else INIT_FILE
    if init.exists():
        m = re.search(r'__version__\s*=\s*"([^"]+)"', init.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    # fallback 2: pacchetto installato
    try:
        from importlib.metadata import version as _pkg_version

        return _pkg_version("qdrant-lda-rag")
    except Exception:  # noqa: BLE001
        return "0.0.0"


def bump_version(current: str, kind: str) -> str:
    """Restituisce la versione successiva secondo ``kind``."""
    kind = (kind or "").lower()
    if kind not in KINDS:
        raise VersionError(f"Tipo di bump sconosciuto: {kind!r}. Usa uno tra {', '.join(KINDS)}.")
    major, minor, patch = parse_version(current)
    if kind == "major":
        return format_version((major + 1, 0, 0))
    if kind == "minor":
        return format_version((major, minor + 1, 0))
    return format_version((major, minor, patch + 1))


# ------------------------------------------------------------------ scrittura
def _write_if_changed(path: Path, content: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return False
    path.write_text(content, encoding="utf-8")
    return True


def write_version(version: str, root: Optional[Path] = None) -> Dict[str, bool]:
    """Scrive ``version`` in VERSION, ``__init__.py`` e ``pyproject.toml``.

    Ritorna un dizionario ``{file: modificato?}``.
    """
    parse_version(version)  # validazione
    root = root or PROJECT_ROOT
    changed: Dict[str, bool] = {}

    version_file = root / "VERSION"
    changed["VERSION"] = _write_if_changed(version_file, version + "\n")

    init = root / "rag" / "__init__.py"
    if init.exists():
        text = init.read_text(encoding="utf-8")
        new_text, n = re.subn(
            r'(__version__\s*=\s*)"[^"]*"', rf'\1"{version}"', text, count=1
        )
        changed["rag/__init__.py"] = _write_if_changed(init, new_text) if n else False

    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        text = pyproject.read_text(encoding="utf-8")
        new_text, n = re.subn(
            r'(?m)^(version\s*=\s*)"[^"]*"', rf'\1"{version}"', text, count=1
        )
        changed["pyproject.toml"] = _write_if_changed(pyproject, new_text) if n else False

    return changed


# ----------------------------------------------------------------- changelog
def _ensure_changelog(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    path.write_text(CHANGELOG_HEADER + "\n", encoding="utf-8")
    return path.read_text(encoding="utf-8")


def _insert_entry(text: str, entry: str) -> str:
    """Inserisce la voce prima della prima release esistente."""
    lines = text.splitlines()
    idx: Optional[int] = None
    for i, line in enumerate(lines):
        m = _ENTRY_RE.match(line.strip())
        if m and m.group(1).strip().lower() not in _UNRELEASED:
            idx = i
            break
    if idx is None:
        return text.rstrip() + "\n\n" + entry.rstrip() + "\n"
    head = "\n".join(lines[:idx]).rstrip()
    tail = "\n".join(lines[idx:]).rstrip()
    return f"{head}\n\n{entry.rstrip()}\n\n{tail}\n"


def add_changelog_entry(
    version: str,
    kind: str,
    message: str,
    date: Optional[str] = None,
    root: Optional[Path] = None,
) -> Path:
    """Aggiunge una voce al ``CHANGELOG.md`` e restituisce il percorso."""
    root = root or PROJECT_ROOT
    path = root / "CHANGELOG.md"
    text = _ensure_changelog(path)
    date = date or _dt.date.today().isoformat()
    kind = (kind or DEFAULT_KIND).lower()
    label = KIND_LABELS.get(kind, kind)
    body = (message or "").strip() or "Modifica senza descrizione."
    bullets = "\n".join(f"- {line.strip()}" for line in body.splitlines() if line.strip())
    entry = f"## [{version}] - {date}\n### {label}\n{bullets}\n"
    _write_if_changed(path, _insert_entry(text, entry))
    return path


def bump(
    kind: str = DEFAULT_KIND,
    message: str = "",
    date: Optional[str] = None,
    root: Optional[Path] = None,
) -> Dict[str, object]:
    """Incrementa la versione, sincronizza i metadati e scrive il changelog."""
    root = root or PROJECT_ROOT
    old = read_version(root)
    new = bump_version(old, kind)
    changed = write_version(new, root)
    changelog = add_changelog_entry(new, kind, message, date=date, root=root)
    return {
        "old": old,
        "new": new,
        "kind": kind,
        "message": (message or "").strip(),
        "changed": changed,
        "changelog": str(changelog),
    }


# ------------------------------------------------------------------ parsing
def changelog_entries(limit: Optional[int] = None, root: Optional[Path] = None) -> List[dict]:
    """Legge le voci del changelog, dalla piu' recente."""
    root = root or PROJECT_ROOT
    path = root / "CHANGELOG.md"
    if not path.exists():
        return []
    entries: List[dict] = []
    current: Optional[dict] = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _ENTRY_RE.match(line.strip())
        if m:
            if current:
                entries.append(current)
            name = m.group(1).strip()
            current = {
                "version": name,
                "date": (m.group(2) or "").strip(),
                "kind": "",
                "changes": [],
                "unreleased": name.lower() in _UNRELEASED,
            }
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped.startswith("###"):
            current["kind"] = stripped.lstrip("#").strip()
        elif stripped.startswith("- "):
            current["changes"].append(stripped[2:].strip())
    if current:
        entries.append(current)
    if limit is not None and limit >= 0:
        entries = entries[:limit]
    return entries


def current_entry(root: Optional[Path] = None) -> Optional[dict]:
    """Voce di changelog che corrisponde alla versione corrente."""
    version = read_version(root)
    for entry in changelog_entries(root=root):
        if entry["version"] == version:
            return entry
    return None


# ------------------------------------------------------------------- check
def check_consistency(root: Optional[Path] = None) -> List[str]:
    """Verifica che VERSION, __init__.py, pyproject e changelog combacino.

    Restituisce una lista di problemi (vuota = tutto a posto).
    """
    root = root or PROJECT_ROOT
    problems: List[str] = []

    version_file = root / "VERSION"
    if not version_file.exists():
        problems.append("File VERSION mancante.")
        return problems

    raw = version_file.read_text(encoding="utf-8").strip()
    try:
        parse_version(raw)
    except VersionError as exc:
        problems.append(str(exc))
        return problems

    init = root / "rag" / "__init__.py"
    if init.exists():
        m = re.search(r'__version__\s*=\s*"([^"]+)"', init.read_text(encoding="utf-8"))
        if not m:
            problems.append("rag/__init__.py non contiene __version__.")
        elif m.group(1) != raw:
            problems.append(f"rag/__init__.py ha __version__ = {m.group(1)}, atteso {raw}.")

    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"))
        if not m:
            problems.append("pyproject.toml non contiene version.")
        elif m.group(1) != raw:
            problems.append(f"pyproject.toml ha version = {m.group(1)}, atteso {raw}.")

    if not (root / "CHANGELOG.md").exists():
        problems.append("CHANGELOG.md mancante.")
    elif current_entry(root) is None:
        problems.append(f"Nessuna voce nel CHANGELOG per la versione {raw}.")

    return problems


def summary(root: Optional[Path] = None) -> dict:
    """Riepilogo compatto per CLI e doctor."""
    root = root or PROJECT_ROOT
    entry = current_entry(root)
    return {
        "version": read_version(root),
        "date": (entry or {}).get("date", ""),
        "kind": (entry or {}).get("kind", ""),
        "changes": (entry or {}).get("changes", []),
        "problems": check_consistency(root),
    }
