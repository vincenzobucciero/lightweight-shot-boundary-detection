# Lightweight Spatiotemporal Deep Learning for Video Shot Boundary Detection

Technical report manuscript prepared from the project snapshot
`a7aac270f704c1860bd9954bfde0534807395148`, for Vincenzo Bucciero's review.

## Build

Open `main.tex` in a standard LaTeX distribution or upload the archive to
Overleaf (choose pdfLaTeX and main.tex). The supplied vector figures are
already compiled. The bibliography and diagrams are embedded in main.tex.

Locally, run:
```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Optional: regenerate the three data figures from the archived numerical
values included in `data/figure_data.json`:
```bash
python -m pip install numpy matplotlib
python generate_figures.py
```
The figure values were extracted from the project's Phase 12, 14 and 16
evidence archives. The source bundle contains no video payloads or model
weights. The repository has not been changed by preparing this manuscript.
