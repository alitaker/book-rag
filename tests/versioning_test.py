"""Test del sistema di versioning (VERSION + CHANGELOG + sincronizzazione).

Esegui con:  python tests/versioning_test.py
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import versioning as v  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


def make_root(tmp: Path) -> Path:
    (tmp / "rag").mkdir(parents=True)
    (tmp / "rag" / "__init__.py").write_text(
        '"""finto."""\n__version__ = "1.0.0"\n', encoding="utf-8"
    )
    (tmp / "pyproject.toml").write_text(
        '[project]\nname = "finto"\nversion = "1.0.0"\n', encoding="utf-8"
    )
    (tmp / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    (tmp / "CHANGELOG.md").write_text(v.CHANGELOG_HEADER + "\n", encoding="utf-8")
    return tmp


def main() -> int:
    print("== versioning ==")
    tmp = Path(tempfile.mkdtemp(prefix="ragver_"))
    try:
        root = make_root(tmp)

        # 1. lettura
        check("read_version legge VERSION", v.read_version(root) == "1.0.0")

        # 2. parse / format
        check("parse_version", v.parse_version("2.3.4") == (2, 3, 4))
        try:
            v.parse_version("1.2")
            check("parse_version rifiuta 1.2", False)
        except v.VersionError:
            check("parse_version rifiuta 1.2", True)

        # 3. bump aritmetico
        check("bump major", v.bump_version("1.4.2", "major") == "2.0.0")
        check("bump minor", v.bump_version("1.4.2", "minor") == "1.5.0")
        check("bump patch", v.bump_version("1.4.2", "patch") == "1.4.3")
        try:
            v.bump_version("1.4.2", "huge")
            check("bump rifiuta tipo ignoto", False)
        except v.VersionError:
            check("bump rifiuta tipo ignoto", True)

        # 4. bump reale: 1.0.0 -> 1.1.0
        info = v.bump("minor", "prima modifica", date="2026-01-01", root=root)
        check("bump restituisce old/new", info["old"] == "1.0.0" and info["new"] == "1.1.0")
        check("VERSION aggiornato", (root / "VERSION").read_text().strip() == "1.1.0")
        check(
            "__init__.py sincronizzato",
            '__version__ = "1.1.0"' in (root / "rag" / "__init__.py").read_text(),
        )
        check(
            "pyproject.toml sincronizzato",
            'version = "1.1.0"' in (root / "pyproject.toml").read_text(),
        )
        check("check_consistency pulito", v.check_consistency(root) == [], str(v.check_consistency(root)))

        # 5. changelog: voce in cima e messaggio presente
        entries = v.changelog_entries(root=root)
        check("una voce in changelog", len(entries) == 1, str(entries))
        check("voce piu' recente in cima", entries[0]["version"] == "1.1.0")
        check("data registrata", entries[0]["date"] == "2026-01-01")
        check("messaggio registrato", entries[0]["changes"] == ["prima modifica"])
        check("header conservato", "Convenzione delle versioni" in (root / "CHANGELOG.md").read_text())

        # 6. secondo e terzo bump mantengono l'ordine
        v.bump("patch", "correzione", date="2026-01-02", root=root)
        v.bump("major", "riscrittura", date="2026-01-03", root=root)
        entries = v.changelog_entries(root=root)
        check("tre voci", [e["version"] for e in entries] == ["2.0.0", "1.1.1", "1.1.0"], str(entries))
        check("versione finale 2.0.0", v.read_version(root) == "2.0.0")
        check("check finale pulito", v.check_consistency(root) == [], str(v.check_consistency(root)))

        # 7. messaggio multi-riga -> piu' bullet
        v.bump("minor", "riga uno\nriga due", date="2026-01-04", root=root)
        top = v.changelog_entries(root=root)[0]
        check("multi-riga in bullet", top["changes"] == ["riga uno", "riga due"], str(top))

        # 8. drift detection
        (root / "rag" / "__init__.py").write_text('__version__ = "9.9.9"\n', encoding="utf-8")
        problems = v.check_consistency(root)
        check("drift rilevato", any("__init__.py" in p for p in problems), str(problems))
        (root / "rag" / "__init__.py").write_text('__version__ = "2.1.0"\n', encoding="utf-8")

        # 9. versione mancante dal changelog
        (root / "VERSION").write_text("7.7.7\n", encoding="utf-8")
        (root / "rag" / "__init__.py").write_text('__version__ = "7.7.7"\n', encoding="utf-8")
        (root / "pyproject.toml").write_text('[project]\nversion = "7.7.7"\n', encoding="utf-8")
        problems = v.check_consistency(root)
        check("versione senza changelog segnalata", any("CHANGELOG" in p for p in problems), str(problems))

        # 10. summary
        s = v.summary(root)
        check("summary contiene versione", s["version"] == "7.7.7")
        check("summary elenca i problemi", bool(s["problems"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{PASS} passati, {FAIL} falliti")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
