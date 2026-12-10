# Scalable Product Duplicate Detection with LSH (MSMP-TI)

Detects duplicate TV products across four Web shops (Amazon, Newegg, Best Buy,
TheNerds; 1,624 offers). Locality Sensitive Hashing (LSH) selects candidate pairs,
and only those are compared by the Multi-component Similarity Method (MSM).

**MSMP-TI** (MSMP using TF-IDF) represents each product by its top-k TF-IDF terms of
the cleaned title plus its top-l TF-IDF terms of the attribute values that contain a
digit (e.g. `47inch`, `120hz`). The sets are compressed with hand-written minhashing
and banded with hand-written LSH. It is compared with MSMP (model words of the raw
titles) and with MSM on all pairs.

Evaluation uses 10 bootstraps: k, l and the MSM parameters are tuned on the
bootstrap sample, and results are measured on the out-of-bag products (pair quality,
pair completeness, F1\* and F1 against the fraction of comparisons).

## Code structure

```
run_experiments.py              runs the experiments, writes CSVs to results/
src/
  load.py                       load the data; true duplicate pairs (modelID is used only here)
  clean.py                      text normalisation (units, fractions, punctuation, shop names)
  msmp_ti_representation.py     MSMP-TI sets: top-k title + top-l attribute TF-IDF terms
  msmp_representation.py        MSMP sets: model words of the raw titles
  minhash.py                    minhash signatures
  lsh.py                        LSH banding and candidate pairs
  msm.py                        MSM similarity and adapted single-linkage clustering
  evaluate.py                   bootstrap split, PQ, PC, F1*, precision, recall, F1
  plots.py                      figures -> results/figures/
  tables.py                     Markdown and LaTeX tables -> results/tables/
data/TVs-all-merged.json        the data set
results/                        CSVs, figures, tables and logs of the final run
```

## How to run

Tested with Python 3.13.

```bash
python -m pip install -r requirements.txt

python run_experiments.py kl     # PC at 5% of comparisons for every (k, l)   (~15 min)
python run_experiments.py full   # LSH on all products, in-sample check         (~2 min)
python run_experiments.py lsh    # LSH over bootstraps, k and l tuned on train  (~25 min)
python run_experiments.py msm    # LSH + MSM over bootstraps (default)          (~30 min)

python src/plots.py              # figures
python src/tables.py             # tables
```

Run everything from the project root. Settings (grids, seeds, number of bootstraps)
are at the top of `run_experiments.py`; all seeds are fixed, so the results are
reproducible.
