"""Aggregate JSON results from results_grad/ into a tidy table."""

import glob
import json
import os

rows = []
for path in sorted(glob.glob("results_grad/*.json")):
    fname = os.path.basename(path)
    if fname.startswith("smoke_"):
        continue
    with open(path) as f:
        d = json.load(f)
    # parse tag from filename: tag__filter__score__nN_kK.json
    base = fname.replace(".json", "")
    parts = base.split("__")
    if len(parts) != 4:
        continue
    tag, flt, score, nk = parts
    iters = d["results"]
    base_ppl = iters[0]["ppl"]
    # collect (n_zeroed, ppl) pairs
    series = [(r["n_zeroed_total"], r["ppl"]) for r in iters]
    # find first iter where ppl > 50, > 1000
    first_gt50 = next((n for n, p in series if p > 50), None)
    first_gt1k = next((n for n, p in series if p > 1000), None)
    max_ppl = max(p for _, p in series)
    final_ppl = series[-1][1]
    final_n = series[-1][0]
    rows.append(
        {
            "model": tag,
            "filter": flt,
            "score": score,
            "n_iter": len(iters) - 1,
            "k_per_iter": int(nk.split("_")[1][1:]),
            "base_ppl": base_ppl,
            "first_n_gt_50": first_gt50,
            "first_n_gt_1000": first_gt1k,
            "max_ppl": max_ppl,
            "final_n": final_n,
            "final_ppl": final_ppl,
        }
    )

# header
print(
    f"{'model':<14} {'filter':<11} {'score':<18} {'k':>5} {'base':>8} "
    f"{'>50@':>6} {'>1k@':>6} {'max_ppl':>14} {'final':>14}"
)
print("-" * 110)
for r in rows:
    g50 = str(r["first_n_gt_50"]) if r["first_n_gt_50"] is not None else "—"
    g1k = str(r["first_n_gt_1000"]) if r["first_n_gt_1000"] is not None else "—"
    print(
        f"{r['model']:<14} {r['filter']:<11} {r['score']:<18} {r['k_per_iter']:>5} "
        f"{r['base_ppl']:>8.2f} {g50:>6} {g1k:>6} "
        f"{r['max_ppl']:>14.2f} {r['final_ppl']:>14.2f}"
    )
