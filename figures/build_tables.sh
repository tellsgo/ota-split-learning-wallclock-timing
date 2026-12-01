#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/scis-table.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
for n in 1 2; do
  { printf '%s\n' '\documentclass{article}' '\usepackage{amsmath,amssymb,booktabs}' '\begin{document}'; cat "table$n.tex"; printf '%s\n' '\end{document}'; } > "$tmp/table$n.tex"
  pdflatex -halt-on-error -interaction=batchmode -output-directory "$tmp" "$tmp/table$n.tex" >/dev/null
  cp "$tmp/table$n.pdf" "table$n.pdf"
done
