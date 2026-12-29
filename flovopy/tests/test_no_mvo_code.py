"""flovopy stays generic: MVO (Montserrat) specific code lives in the MontserratSDS
repository (package ``mvo``), moved there 2026-12-29.

Fails if a module outside ``flovopy/research/`` imports MVO code or defines or calls
the old MVO id helpers. ``research/`` still holds Montserrat tutorials that import the
``mvo`` package; ``research/mvo/detectors`` waits for the feature/detectors branch.
"""
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(
    r"^\s*(from|import)\s+(flovopy\.research\.mvo|mvo)\b"
    r"|\b(fix_trace_mvo|correct_nslc_mvo|mvo_dsn_seed_id|MVO_Y2K_YEARS|MVO_DSN_CHANNELS)\s*[(=]"
    r"|^\s*def\s+\w*mvo\w*\s*\(",
    re.MULTILINE,
)


def test_no_mvo_code_outside_research():
    hits = []
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG)
        if rel.parts[0] == "research" or path == Path(__file__).resolve():
            continue
        for m in FORBIDDEN.finditer(path.read_text(errors="replace")):
            line = path.read_text(errors="replace").count("\n", 0, m.start()) + 1
            hits.append(f"{rel}:{line}: {m.group(0).strip()}")
    assert not hits, "MVO-specific code belongs in MontserratSDS (package mvo):\n" + "\n".join(hits)
