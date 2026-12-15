"""Keep papers/manuscript_figures/ equal to the images the manuscript actually loads.

The figure set drifted once already: papers/latex/ held 29 PNGs from an October
draft, four of them plotting results the erratum withdraws, and two of the live
figures were still drawn from the defective conformal run. This script removes the
guesswork -- it reads \\includegraphics from the .tex rather than trusting a
hand-kept list, so a figure added, renamed or dropped in the manuscript shows up
here instead of going unnoticed.

  python sync_manuscript_figures.py          # report drift, change nothing
  python sync_manuscript_figures.py --write  # make the folder match

Exit status is 0 only when the folder already matches, so it can gate a release.
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / 'Manuscript_IEEE_Conference.tex'
SRC = ROOT / 'figures'
DST = ROOT.parent / 'manuscript_figures'
INCLUDE = re.compile(r'\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}')


def main(write):
    tex = TEX.read_text()
    graphicspath = re.search(r'\\graphicspath\{\{([^}]*)\}\}', tex)
    if graphicspath and graphicspath.group(1).strip('/') != SRC.name:
        sys.exit(f'\\graphicspath is {graphicspath.group(1)!r}, not {SRC.name}/')

    wanted = sorted(set(INCLUDE.findall(tex)))
    if not wanted:
        sys.exit(f'no \\includegraphics found in {TEX} -- has it moved?')
    missing = [f for f in wanted if not (SRC / f).is_file()]
    if missing:
        sys.exit(f'the manuscript loads files that are not in {SRC}: {missing}')

    DST.mkdir(exist_ok=True)
    present = sorted(p.name for p in DST.iterdir() if p.is_file() and p.name != 'README.md')
    stale = [f for f in present if f not in wanted]
    outdated = [f for f in wanted
                if f not in present
                or (SRC / f).read_bytes() != (DST / f).read_bytes()]

    for f in outdated:
        print(f'{"copying" if write else "OUT OF DATE"}: {f}')
        if write:
            shutil.copy2(SRC / f, DST / f)
    for f in stale:
        print(f'{"removing" if write else "NOT IN THE MANUSCRIPT"}: {f}')
        if write:
            (DST / f).unlink()

    if not (outdated or stale):
        print(f'{len(wanted)} figures, {DST} matches {SRC}')
        return 0
    if write:
        print(f'{DST} now matches {SRC} ({len(wanted)} figures)')
        return 0
    print(f'\n{len(outdated) + len(stale)} difference(s); re-run with --write')
    return 1


if __name__ == '__main__':
    args = sys.argv[1:]
    if args not in ([], ['--write']):
        sys.exit(__doc__)
    raise SystemExit(main(write=bool(args)))
