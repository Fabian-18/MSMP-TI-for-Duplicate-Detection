# Scalable Product Duplicate Detection with LSH (MSMP-TI)

Code for the paper *TF-IDF Based Product Representations for Scalable Duplicate
Detection*. It detects duplicate TV products across four Web shops (Amazon, Newegg,
Best Buy, TheNerds; 1,624 offers). Comparing every pair of products is expensive,
because the number of pairs grows quadratically with the number of products. Locality
Sensitive Hashing (LSH) therefore first selects candidate pairs, and only those are
compared by the Multi-component Similarity Method (MSM).

## Method

1. **Cleaning.** Titles and attribute values are lowercased, units are unified and
   attached to their number (`47 inch` → `47inch`), fractions become decimals, and
   shop names are removed from the titles.
2. **Representation (MSMP-TI, MSMP using TF-IDF).** Each product becomes the set of
   its top-k TF-IDF terms from the title plus its top-l TF-IDF terms from the
   attribute values that contain a digit (e.g. `120hz`, `44.1lbs`). TF-IDF favours
   rare, informative terms such as model codes over common ones such as `led` or
   `1080p`, so unrelated products seldom share a term. Title and attributes have
   their own TF-IDF model and quota, so products with many attributes do not push
   out their title terms.
3. **Minhash and LSH (hand-written).** The sets are compressed into 720-value minhash
   signatures, which are split into b bands of r rows (b · r = 720). Products that
   share a bucket in at least one band become candidate pairs. Varying (b, r) trades
   the number of comparisons against the number of duplicates found.
4. **MSM.** The candidate pairs are scored on title and key-value similarity and
   clustered with adapted single-linkage clustering. Every pair inside a cluster is
   a predicted duplicate.

MSMP-TI is compared with MSMP (LSH on the model words of the raw titles) and with
MSM on all pairs.

## Evaluation

The evaluation uses 10 bootstraps. In each, the products drawn form the training
set and the products never drawn form the test set. k and l (by pair completeness
at 5% of comparisons) and the MSM parameters (by F1) are tuned on the training set
and then applied to the test set. Pair quality, pair completeness, F1\* (LSH) and
F1 (after MSM) are reported against the fraction of comparisons. The model IDs are
used only as gold labels, never by the method.

## Code structure

```
run_experiments.py              runs the experiments, writes CSVs to results/
src/
  load.py                       load the data; true duplicate pairs
  clean.py                      text normalisation 
  msmp_ti_representation.py     MSMP-TI sets: top-k title + top-l attribute TF-IDF terms
  msmp_representation.py        MSMP sets: model words of the raw titles
  minhash.py                    minhash signatures
  lsh.py                        LSH banding and candidate pairs
  msm.py                        MSM similarity and adapted single-linkage clustering
  evaluate.py                   bootstrap split, PQ, PC, F1*, precision, recall, F1
  plots.py                      Make figures -> results/figures/
  tables.py                     Construct tables -> results/tables/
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
