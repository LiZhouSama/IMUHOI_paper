#!/bin/bash
# Compile the original manuscript, the clean draft and the marked draft side by side (pdfLaTeX, three passes each).
#   bash docs/revision_ot_packages_20261217/compile_draft.sh [BUILD_DIR]
# The build runs outside the repository (default /tmp/imuhoi_ot_draft_build); the three PDFs are copied back next to
# this script. The bibliography is not available locally, so undefined citations are expected.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
B=${1:-/tmp/imuhoi_ot_draft_build}
python3 "$HERE/build_draft.py"
rm -rf "$B"
for v in orig clean marked; do
  mkdir -p "$B/$v/sec"
  cp "$REPO/latex/IEEEtran.cls" "$REPO/latex/algorithm2e.sty" "$B/$v/"
  ln -s "$REPO/latex/Figures" "$B/$v/Figures"
done
cp "$REPO/latex/main.tex" "$B/orig/";             cp "$REPO"/latex/sec/*.tex "$B/orig/sec/"
cp "$HERE/draft/main.tex" "$B/clean/";            cp "$HERE"/draft/sec/*.tex "$B/clean/sec/"
cp "$HERE/draft_marked/main.tex" "$B/marked/";    cp "$HERE"/draft_marked/sec/*.tex "$B/marked/sec/"
for v in orig clean marked; do
  ( cd "$B/$v"
    for i in 1 2 3; do
      pdflatex -interaction=nonstopmode -halt-on-error main.tex > "build_$i.log" 2>&1 || { echo "$v: pass $i failed"; tail -30 "build_$i.log"; exit 1; }
    done
    echo "$v: $(grep -c 'LaTeX Warning: Reference' main.log || true) undefined refs, $(grep -c 'LaTeX Warning: Citation' main.log || true) undefined cites, $(grep -o '([0-9]* pages' main.log | tr -d '(')" )
done
cp "$B/clean/main.pdf" "$HERE/draft/main_draft.pdf"
cp "$B/marked/main.pdf" "$HERE/draft_marked/main_draft_marked.pdf"
rm -rf "$HERE/__pycache__"
echo "PDFs: $HERE/draft/main_draft.pdf , $HERE/draft_marked/main_draft_marked.pdf"
