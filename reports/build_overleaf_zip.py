"""Empaqueta el informe de la Actividad 1 para subirlo a Overleaf.

    python examples/activity1_diffusion.py      # (re)genera figuras y tablas
    python reports/build_overleaf_zip.py        # crea reports/actividad1_overleaf.zip

En Overleaf: New Project -> Upload Project -> elegir el .zip.
Compilador: pdfLaTeX (Menu -> Compiler); la bibliografía usa Biber, que
Overleaf ejecuta automáticamente.

Estructura del .zip:
    main.tex, refs.bib
    figures/*.png   (copiadas de figures/)
    tables/*.tex    (copiadas de results/)
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "actividad1"
OUT = ROOT / "reports" / "actividad1_overleaf.zip"


def main() -> None:
    tex = (REPORT / "main.tex").read_text(encoding="utf-8")
    figures = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)))
    tables = sorted(set(re.findall(r"\\tabla\{([^}]+)\}", tex)))

    missing = [f for f in figures if not (ROOT / "figures" / f"{f}.png").exists()]
    missing += [t for t in tables if not (ROOT / "results" / f"{t}.tex").exists()]
    if missing:
        raise SystemExit(
            f"Faltan salidas: {missing}. Ejecuta antes: python examples/activity1_diffusion.py"
        )

    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(REPORT / "main.tex", "main.tex")
        zf.write(REPORT / "refs.bib", "refs.bib")
        for f in figures:
            zf.write(ROOT / "figures" / f"{f}.png", f"figures/{f}.png")
        for t in tables:
            zf.write(ROOT / "results" / f"{t}.tex", f"tables/{t}.tex")

    print(f"{OUT.relative_to(ROOT)}: main.tex, refs.bib, "
          f"{len(figures)} figuras, {len(tables)} tablas")


if __name__ == "__main__":
    main()
