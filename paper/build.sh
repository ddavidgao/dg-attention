#!/bin/bash
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode dg_attention.tex
bibtex dg_attention 2>/dev/null
pdflatex -interaction=nonstopmode dg_attention.tex
pdflatex -interaction=nonstopmode dg_attention.tex
echo "Built: paper/dg_attention.pdf"
