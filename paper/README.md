# Paper

`Orchards_in_the_Meadow.docx` is the paper (single column; about 7 pages once set in a two-column
LaTeX template). It is edited directly in Word.
`Supplementary_Material.docx` (and `.pdf`) holds Supplementary Tables S1–S15 and Section S1.

The figures are generated from the experiment outputs in `artifacts/` (run from the repository root):

```bash
python paper/figures.py paper   # Fig. 1 (pipeline), Fig. 2 (data flow) and Fig. 4 (rotation gains)
python paper/figure3.py         # Fig. 3 (seasonal curves, precision-recall curves)
```

Both write a vector PDF and a PNG. Figs. 3 and 4 were Figs. 2 and 3 before the first revision, and some
logs (`fig2_ap.log`) keep the old number.

Every number in the paper comes from the logs in [`logs/`](../logs/README.md), which maps each log to
the tables and figures it backs.
