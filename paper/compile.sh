#!/usr/bin/env bash
# recuerden instalado latexmk,pdflatex y bibtex
set -e
cd "$(dirname "$0")"
MAIN="main.tex"
if ! command -v latexmk >/dev/null 2>&1; then
  echo "Error: latexmk no esta instalado"
  exit 1
fi
echo "Compilando ${MAIN}"

latexmk -pdf -interaction=nonstopmode -file-line-error "$MAIN"
echo "Compilación terminada: main.pdf"
