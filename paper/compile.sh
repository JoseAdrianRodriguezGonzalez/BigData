#!/usr/bin/env bash
# recuerden instalado latexmk,pdflatex y bibtex
set -e
cd "$(dirname "$0")"
MAIN="main.tex"
BUILD="build"
if ! command -v latexmk >/dev/null 2>&1; then
  echo "Error: latexmk no esta instalado"
  exit 1
fi
mkdir -p "$BUILD"
echo "Limpiando Compilacion anterior"
latexmk -C -outdir="$BUILD" "$MAIN"
echo "Compilando ${MAIN}"

latexmk -pdf -interaction=nonstopmode -file-line-error -outdir="$BUILD" "$MAIN"
echo "Compilación terminada: ${BUILD}/main.pdf"
