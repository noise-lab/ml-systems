# Lecture decks

Each deck is `NN-Topic/slides.qmd` (Quarto reveal.js; `quarto render` from this
directory uses the shared `_quarto.yml` and `theme.scss`). Rendered `slides.html`
and `slides_files/` are not committed. The legacy `.pptx` files beside the deck
directories are the pre-Quarto originals, kept for figure recovery.

Decks are numbered in teaching order. They were renumbered in December 2026
(the SVM deck had shared number 11, and the Colgate guest lecture on synthetic
data privacy was added after the transformers deck), so from deck 12 on the
deck number no longer matches the hands-on notebook number. Notebooks keep
their numbers because the book, the solutions repo, and the copies already
returned to students use them.

| Deck | Hands-on notebook (`docs/notebooks/`) | Book chapter |
|---|---|---|
| 01-Intro | 01-Packet-Capture-Basics | 1 |
| 02-Security | 02-Motivation-Security | 2 |
| 03-Performance | 03-Performance-Service | 2 |
| 04-Resource | none | 2 |
| 05-Data | 05-Data-Acquisition | 3 |
| 06-Features | 06-Feature-Extraction | 3 |
| 07-Preparation | 07-Data-Preparation | 4 |
| 08-Pipelines | 08-ML-Pipeline | 4 |
| 09-Probabilistic | 09-Naive-Bayes | 5 |
| 10-LinearRegression | 10-Linear-Regression | 5 |
| 11-LogisticRegression | 11-Logistic-Regression | 5 |
| 12-SVM (was 11-SVM) | none | 5 |
| 13-Trees-Ensembles (was 12) | 12-Trees-Ensembles | 5 |
| 14-Deep-Learning (was 13) | 13-Deep-Learning | 5 |
| 15-nPrint (was 14) | 14-nPrint | 3, 5 |
| 16-Dimensionality-Reduction (was 15) | 15-Dimensionality-Reduction | 6 |
| 17-Clustering (was 16) | 16-Clustering | 6 |
| 18-Motivation-NetDiffusion (was 17) | 17-NetDiffusion-Colab | 7 |
| 19-Transformers-SSM (was 18) | none | 7 |
| 20-Synthetic-Privacy (new; Colgate guest lecture, Dec 2 2026) | none | 7, 9 |
| 21-Reinforcement (was 19) | 19-Reinforcement | 8 |
| 22-Timeseries (was 20) | 20-Timeseries | none yet |
| 23-Maintenance (was 21) | none | 10 |

The legacy `.pptx` files were renamed to match (`13-Trees-Ensembles.pptx`,
`18-Diffusion.pptx`, and so on); `11-LogisticRegression-SVM.pptx` covers decks
11 and 12, and `19-Generative.pptx` is the source of deck 19.
