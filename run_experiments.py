"""Run the experiments and save the results as CSV files in ``results/``.

Usage (from the project root):

    python run_experiments.py msm    # LSH + MSM over bootstraps (default)
    python run_experiments.py lsh    # LSH over bootstraps
    python run_experiments.py full   # LSH on the full data set
    python run_experiments.py kl     # PC at 5% for every (k, l) on the test sets

Every experiment compares two representations with the same minhash, LSH,
bootstraps and MSM: MSMP-TI ("msmp-ti", top-k title + top-l attribute TF-IDF
terms) and MSMP ("msmp", model words of the raw titles). In every bootstrap,
k and l are tuned on the train set and the results are measured on the
out-of-bag test set.
"""

import csv
import sys
import time
from itertools import combinations, product
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from clean import clean_products                                    # noqa: E402
from evaluate import (average_metrics, bootstrap_split, classification_metrics,  # noqa: E402
                      lsh_metrics, pc_at_fraction, to_global_pairs, total_pairs)
from load import load_products, true_duplicates                     # noqa: E402
from lsh import candidate_pairs, threshold, valid_band_settings     # noqa: E402
from minhash import signatures_from_sets                            # noqa: E402
from msm import (PairScores, add_brands, clustering_merges,         # noqa: E402
                 eligible_pairs, pairs_per_epsilon)
from msmp_representation import represent as represent_msmp         # noqa: E402
from msmp_ti_representation import represent as represent_msmp_ti   # noqa: E402

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
REPRESENTATIONS = ("msmp-ti", "msmp")
K, L = 2, 3                          # MSMP-TI k and l for ``full`` (no train set; the tuned values)
K_GRID = (0, 1, 2, 3, 4, 5)          # title terms (0 = attributes only)
L_GRID = (0, 3, 5, 7, 10)            # attribute terms (0 = title only)
TARGET_FRACTION = 0.05               # (k, l) is scored by PC at this fraction of comparisons
N_HASHES = 720
MINHASH_SEED = 87
N_BOOTSTRAPS = 10
BOOTSTRAP_SEED = 123                 # bootstrap i uses seed BOOTSTRAP_SEED + i
RESULTS_DIR = ROOT / "results"
MEASURES = ["fraction", "PC", "PQ", "F1*"]

MSM_GRID = {
    "alpha": (0.4, 0.5, 0.6, 0.7, 0.8),     # TMWM: cosine threshold for title sim = 1
    "beta": (0.0, 0.2),                     # TMWM: below this the title sim is -1
    "gamma": (0.7, 0.8, 0.9),               # q-gram threshold for two keys to match
    "mu": (0.4, 0.5, 0.6, 0.7, 0.8),        # weight of the title similarity
    "epsilon": (0.4, 0.5, 0.6, 0.7),        # clustering stops above this distance
}
N_JOBS = 5                                  # bootstraps run in parallel processes
MSM_MEASURES = MEASURES + ["precision", "recall", "F1", "msm_pairs", "msm_time"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_sets(representation, products, cleaned, ids, k=K, l=L):
    """Product sets of the products ``ids``: MSMP-TI on cleaned, MSMP on raw products."""
    if representation == "msmp-ti":
        return represent_msmp_ti([cleaned[i] for i in ids], k=k, l=l)
    if representation == "msmp":
        return represent_msmp([products[i] for i in ids])
    raise ValueError(f"unknown representation {representation!r}")


def lsh_sweep(sets, true_pairs, ids, stop_above=None):
    """LSH measures for every (b, r), one dict per setting.

    With ``stop_above`` the settings run from high to low threshold and stop
    after two settings in a row exceed that fraction (enough for
    ``pc_at_fraction``, and much faster).
    """
    start = time.perf_counter()
    signatures = signatures_from_sets(sets, N_HASHES, seed=MINHASH_SEED)
    minhash_time = time.perf_counter() - start

    settings = valid_band_settings(N_HASHES)
    if stop_above is not None:
        settings = sorted(settings, key=lambda br: -threshold(*br))
    rows, n_above = [], 0
    for b, r in settings:
        start = time.perf_counter()
        candidates = to_global_pairs(candidate_pairs(signatures, b, r), ids)
        lsh_time = time.perf_counter() - start
        rows.append({"n_hashes": N_HASHES, "b": b, "r": r, "threshold": threshold(b, r),
                     **lsh_metrics(candidates, true_pairs, len(ids)),
                     "minhash_time": minhash_time, "lsh_time": lsh_time})
        if stop_above is not None:
            n_above = n_above + 1 if rows[-1]["fraction"] > stop_above else 0
            if n_above == 2:
                break
    return rows


def kl_scores(cleaned, model_ids, ids):
    """Dict (k, l) -> MSMP-TI PC at ``TARGET_FRACTION`` on the products ``ids``."""
    true_pairs = true_duplicates(model_ids, subset=ids)
    scores = {}
    for k, l in product(K_GRID, L_GRID):
        if k == 0 and l == 0:
            continue   # empty sets
        sets = represent_msmp_ti([cleaned[i] for i in ids], k=k, l=l)
        rows = lsh_sweep(sets, true_pairs, ids, stop_above=TARGET_FRACTION)
        scores[(k, l)] = pc_at_fraction(rows, TARGET_FRACTION)
    return scores


def tune_k_l(cleaned, model_ids, train):
    """((k, l), scores): the best (k, l) on the train set; ties keep the first in grid order."""
    scores = kl_scores(cleaned, model_ids, train)
    best = max(scores, key=scores.get)
    return best, scores


def lsh_candidate_sets(products, cleaned, ids, k, l):
    """Dict (representation, b, r) -> candidate pairs, plus ("none", "all", "all") = all pairs."""
    result = {}
    for representation in REPRESENTATIONS:
        sets = build_sets(representation, products, cleaned, ids, k=k, l=l)
        signatures = signatures_from_sets(sets, N_HASHES, seed=MINHASH_SEED)
        for b, r in valid_band_settings(N_HASHES):
            result[(representation, b, r)] = to_global_pairs(
                candidate_pairs(signatures, b, r), ids)
    result[("none", "all", "all")] = {(int(i), int(j)) for i, j in combinations(ids, 2)}
    return result


def msm_predictions(scores, candidates, params, epsilons):
    """(dict epsilon -> predicted pairs, number of pairs MSM scored) for one candidate set."""
    alpha, beta, gamma, mu = params
    idx = [scores.index[p] for p in candidates if p in scores.index]
    dist = scores.distances(alpha, beta, gamma, mu)[idx]
    edges = ((scores.pairs[k][0], scores.pairs[k][1], d) for k, d in zip(idx, dist))
    return pairs_per_epsilon(clustering_merges(edges, max(epsilons)), epsilons), len(idx)


def msm_bootstrap(args):
    """One bootstrap of LSH + MSM: tune (k, l) and the MSM parameters on train, test on test."""
    boot, products, cleaned, model_ids, scores = args
    start = time.perf_counter()
    train, test = bootstrap_split(len(cleaned), seed=BOOTSTRAP_SEED + boot)
    train_dups = true_duplicates(model_ids, subset=train)
    test_dups = true_duplicates(model_ids, subset=test)
    (k, l), _ = tune_k_l(cleaned, model_ids, train)
    train_cands = lsh_candidate_sets(products, cleaned, train, k, l)
    test_cands = lsh_candidate_sets(products, cleaned, test, k, l)

    # Grid search per LSH setting: best train F1; ties keep the first in grid order.
    epsilons = MSM_GRID["epsilon"]
    best = {setting: (-1.0, None) for setting in train_cands}
    for params in product(MSM_GRID["alpha"], MSM_GRID["beta"], MSM_GRID["gamma"], MSM_GRID["mu"]):
        for setting, cands in train_cands.items():
            predicted, _ = msm_predictions(scores, cands, params, epsilons)
            for eps in epsilons:
                f1 = classification_metrics(predicted[eps], train_dups)["F1"]
                if f1 > best[setting][0]:
                    best[setting] = (f1, (*params, eps))
    tune_time = time.perf_counter() - start

    rows = []
    for setting, cands in test_cands.items():
        train_f1, (alpha, beta, gamma, mu, eps) = best[setting]
        t0 = time.perf_counter()
        predicted, msm_pairs = msm_predictions(scores, cands, (alpha, beta, gamma, mu), [eps])
        msm_time = time.perf_counter() - t0
        representation, b, r = setting
        rows.append({"bootstrap": boot, "representation": representation, "b": b, "r": r,
                     "k": k if representation == "msmp-ti" else None,
                     "l": l if representation == "msmp-ti" else None,
                     "threshold": threshold(b, r) if b != "all" else 0.0,
                     **lsh_metrics(cands, test_dups, len(test)),
                     **classification_metrics(predicted[eps], test_dups),
                     "train_F1": train_f1, "alpha": alpha, "beta": beta, "gamma": gamma,
                     "mu": mu, "epsilon": eps, "msm_pairs": msm_pairs, "msm_time": msm_time,
                     "n_test": len(test), "test_duplicates": len(test_dups)})
    print(f"  bootstrap {boot}: k={k}, l={l}, tuning {tune_time:.0f}s, total "
          f"{time.perf_counter() - start:.0f}s", flush=True)
    return rows


def save_csv(rows, name):
    """Write a list of dicts to ``results/<name>``."""
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / name
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {out}")


def print_lsh_table(rows, title):
    """Print (b, r) LSH results, with the PC standard deviation if present."""
    print(f"\n{title}")
    has_sd = "PC_sd" in rows[0]
    print(f"{'b':>4} {'r':>4} {'t':>6} {'fraction':>9} {'PC':>6}"
          + (f" {'(sd)':>6}" if has_sd else "") + f" {'PQ':>7} {'F1*':>7}")
    for row in rows:
        print(f"{row['b']:4} {row['r']:4} {threshold(row['b'], row['r']):6.3f} "
              f"{row['fraction']:9.4f} {row['PC']:6.3f}"
              + (f" {row['PC_sd']:6.3f}" if has_sd else "")
              + f" {row['PQ']:7.4f} {row['F1*']:7.4f}")


def print_msm_table(rows, title):
    """Print mean LSH + MSM results per setting."""
    print(f"\n{title}")
    print(f"{'repr':>8} {'b':>4} {'r':>4} {'fraction':>9} {'PC':>6} {'PQ':>7} "
          f"{'prec':>6} {'rec':>6} {'F1':>6} {'(sd)':>6}")
    for row in rows:
        print(f"{row['representation']:>8} {row['b']:>4} {row['r']:>4} "
              f"{row['fraction']:9.4f} {row['PC']:6.3f} "
              f"{row['PQ']:7.4f} {row['precision']:6.3f} {row['recall']:6.3f} "
              f"{row['F1']:6.3f} {row['F1_sd']:6.3f}")


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def lsh_full_data():
    """LSH for every (b, r) on all products (in-sample, MSMP-TI with k = K, l = L)."""
    products, model_ids = load_products()
    cleaned = clean_products(products)
    duplicates = true_duplicates(model_ids)
    ids = list(range(len(products)))
    print(f"{len(products)} products, {total_pairs(len(products))} possible pairs, "
          f"{len(duplicates)} true duplicate pairs, k={K}, l={L}")

    rows = []
    for representation in REPRESENTATIONS:
        sets = build_sets(representation, products, cleaned, ids)
        sweep = [{"representation": representation, **row}
                 for row in lsh_sweep(sets, duplicates, ids)]
        print_lsh_table(sweep, representation)
        rows.extend(sweep)
    save_csv(rows, "lsh_full_data.csv")


def lsh_bootstraps():
    """LSH for every (b, r) on the test sets, with (k, l) tuned on the train sets."""
    products, model_ids = load_products()
    cleaned = clean_products(products)
    print(f"{len(cleaned)} products, {N_BOOTSTRAPS} bootstraps, k in {K_GRID}, "
          f"l in {L_GRID} (tuned on train), n_hashes={N_HASHES}")

    rows, tuning_rows = [], []
    for boot in range(N_BOOTSTRAPS):
        start = time.perf_counter()
        train, test = bootstrap_split(len(cleaned), seed=BOOTSTRAP_SEED + boot)
        (k, l), scores = tune_k_l(cleaned, model_ids, train)
        tuning_rows.extend({"bootstrap": boot, "k": kk, "l": ll,
                            "train_PC_at_target": pc, "target_fraction": TARGET_FRACTION,
                            "chosen": (kk, ll) == (k, l)}
                           for (kk, ll), pc in scores.items())
        test_duplicates = true_duplicates(model_ids, subset=test)
        for representation in REPRESENTATIONS:
            sets = build_sets(representation, products, cleaned, test, k=k, l=l)
            for row in lsh_sweep(sets, test_duplicates, test):
                rows.append({"bootstrap": boot, "representation": representation,
                             "k": k if representation == "msmp-ti" else None,
                             "l": l if representation == "msmp-ti" else None,
                             "n_train": len(train), "n_test": len(test),
                             "test_duplicates": len(test_duplicates), **row})
        print(f"  bootstrap {boot}: train {len(train)}, test {len(test)}, "
              f"test duplicate pairs {len(test_duplicates)}, chosen k={k}, l={l} "
              f"(train PC at {TARGET_FRACTION:.0%} = {scores[(k, l)]:.3f}) "
              f"({time.perf_counter() - start:.1f}s)", flush=True)

    save_csv(tuning_rows, "kl_tuning.csv")
    save_csv(rows, "lsh_bootstraps.csv")
    mean_rows = average_metrics(rows, ["representation", "b", "r"],
                                MEASURES + ["minhash_time", "lsh_time"])
    for representation in REPRESENTATIONS:
        print_lsh_table([m for m in mean_rows if m["representation"] == representation],
                        f"{representation}, mean over {N_BOOTSTRAPS} bootstraps")
    save_csv(mean_rows, "lsh_bootstraps_mean.csv")


def msm_bootstraps():
    """LSH + MSM on every bootstrap, plus MSM on all pairs (5 bootstraps in parallel)."""
    products, model_ids = load_products()
    cleaned = add_brands(clean_products(products))
    n_grid = 1
    for values in MSM_GRID.values():
        n_grid *= len(values)
    print(f"{len(cleaned)} products, {N_BOOTSTRAPS} bootstraps, k in {K_GRID}, "
          f"l in {L_GRID} (tuned on train), n_hashes={N_HASHES}, "
          f"representations {REPRESENTATIONS}, {n_grid} MSM parameter sets", flush=True)

    # Parameter-free MSM parts of every pair MSM can score, shared by all bootstraps.
    start = time.perf_counter()
    pairs = eligible_pairs(cleaned, combinations(range(len(cleaned)), 2))
    scores = PairScores(cleaned, pairs, MSM_GRID["gamma"])
    print(f"MSM pair scores for {len(pairs)} pairs: {time.perf_counter() - start:.0f}s", flush=True)

    jobs = [(boot, products, cleaned, model_ids, scores) for boot in range(N_BOOTSTRAPS)]
    with Pool(N_JOBS) as pool:
        results = pool.map(msm_bootstrap, jobs)
    rows = [row for result in results for row in result]

    save_csv(rows, "msm_bootstraps.csv")
    mean_rows = average_metrics(rows, ["representation", "b", "r"], MSM_MEASURES)
    mean_rows.sort(key=lambda row: (row["representation"], row["fraction"]))
    print_msm_table(mean_rows, f"LSH + MSM, mean over {N_BOOTSTRAPS} bootstraps")
    save_csv(mean_rows, "msm_bootstraps_mean.csv")


def kl_grid():
    """Sensitivity analysis: PC at ``TARGET_FRACTION`` on the test sets for every (k, l), and MSMP."""
    products, model_ids = load_products()
    cleaned = clean_products(products)
    print(f"{len(cleaned)} products, {N_BOOTSTRAPS} bootstraps, k in {K_GRID}, "
          f"l in {L_GRID}, PC at {TARGET_FRACTION:.0%} of comparisons on the test sets")

    rows = []
    for boot in range(N_BOOTSTRAPS):
        start = time.perf_counter()
        _, test = bootstrap_split(len(cleaned), seed=BOOTSTRAP_SEED + boot)
        for (k, l), pc in kl_scores(cleaned, model_ids, test).items():
            rows.append({"bootstrap": boot, "representation": "msmp-ti", "k": k, "l": l,
                         "PC_at_target": pc})
        sets = build_sets("msmp", products, cleaned, test)
        sweep = lsh_sweep(sets, true_duplicates(model_ids, subset=test), test,
                          stop_above=TARGET_FRACTION)
        rows.append({"bootstrap": boot, "representation": "msmp", "k": None, "l": None,
                     "PC_at_target": pc_at_fraction(sweep, TARGET_FRACTION)})
        print(f"  bootstrap {boot} ({time.perf_counter() - start:.0f}s)", flush=True)

    for row in rows:
        row["target_fraction"] = TARGET_FRACTION
    save_csv(rows, "kl_grid.csv")
    mean_rows = average_metrics(rows, ["representation", "k", "l", "target_fraction"],
                                ["PC_at_target"])

    table = {(m["k"], m["l"]): m for m in mean_rows if m["representation"] == "msmp-ti"}
    print(f"\nMSMP-TI: mean PC at {TARGET_FRACTION:.0%} of comparisons over {N_BOOTSTRAPS} "
          f"bootstraps (rows k, columns l)")
    print("  k \\ l" + "".join(f"{l:>8}" for l in L_GRID))
    for k in K_GRID:
        cells = (f"{table[(k, l)]['PC_at_target']:8.3f}" if (k, l) in table else f"{'-':>8}"
                 for l in L_GRID)
        print(f"  {k:>5} " + "".join(cells))
    msmp = next(m for m in mean_rows if m["representation"] == "msmp")
    print(f"  MSMP: {msmp['PC_at_target']:.3f}")
    save_csv(mean_rows, "kl_grid_mean.csv")


EXPERIMENTS = {"msm": msm_bootstraps, "lsh": lsh_bootstraps,
               "full": lsh_full_data, "kl": kl_grid}

if __name__ == "__main__":
    EXPERIMENTS[sys.argv[1] if len(sys.argv) > 1 else "msm"]()
