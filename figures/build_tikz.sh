#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/scis-tikz.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
for n in 2 4; do
  { printf '%s\n' '\documentclass[tikz,border=0pt]{standalone}' '\usepackage{amsmath,amssymb}' '\usetikzlibrary{arrows.meta,positioning,shapes.geometric}' '\begin{document}'; cat "fig$n.tex"; printf '%s\n' '\end{document}'; } > "$tmp/fig$n.tex"
  pdflatex -halt-on-error -interaction=batchmode -output-directory "$tmp" "$tmp/fig$n.tex" >/dev/null
  cp "$tmp/fig$n.pdf" "fig$n.pdf"
done
