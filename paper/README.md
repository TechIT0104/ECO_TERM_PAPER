Project scaffold for Agora term paper

Files:
- main.tex : LaTeX main file for the paper draft
- sections/methods.tex : Methods section included into main.tex
- analysis.py : Python script that reads `Agora.csv` and generates `generated_tables.tex`, `summary_stats.csv`, and `figures/price_hist.png`
- generated_tables.tex : LaTeX fragment produced by analysis.py and included in main.tex
- references.bib : placeholder bibliography file (please add full citations)

How to regenerate analysis outputs:

```powershell
# from project root (paper/ folder)
python .\analysis.py
```

How to compile the LaTeX (Windows, with pdflatex installed):

```powershell
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Notes:
- Add full bibliography entries to `references.bib` before final submission.
- The literature review section is a placeholder: replace with your completed review.
