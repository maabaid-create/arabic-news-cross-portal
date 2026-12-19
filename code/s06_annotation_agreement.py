"""Step 6 - agreement between annotators and harmonized-label re-scoring.

Usage: python s06_annotation_agreement.py ann_A.csv ann_B.csv [ann_C.csv]

* Cohen's kappa for every annotator pair on primary_topic (Fleiss' kappa if >= 3).
* Acceptable labels of an item = sections named (primary or also_fits) by at
  least two annotators.
* For 'confused' items: share where the portal label is acceptable, where
  the model's prediction is acceptable (a valid alternative topic), both, neither.
* Weighted by how frequent each confusion pair is among ALL cross-source
  errors, the estimated share of cross-source errors that annotators accept
  as valid alternatives, with a bootstrap CI over items.
"""
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import config as C
from common import out


def labels_of(row):
    s = {str(row.primary_topic).strip()}
    if isinstance(row.also_fits, str) and row.also_fits.strip():
        s |= {x.strip() for x in row.also_fits.replace(",", ";").split(";") if x.strip()}
    return s & set(C.CATEGORIES + ["Other"])


def main():
    files = sys.argv[1:]
    if len(files) < 2:
        raise SystemExit(__doc__)
    anns = [pd.read_csv(f, encoding="utf-8-sig").set_index("item_id") for f in files]
    key = pd.read_csv(out("annotation", "annotation_key.csv")).set_index("item_id")
    ids = key.index
    prim = pd.DataFrame({f"A{i+1}": a.loc[ids].primary_topic.astype(str).str.strip() for i, a in enumerate(anns)})
    res = {"n_items": len(ids), "n_annotators": len(anns)}
    for (i, a), (j, b) in combinations(enumerate(prim.columns), 2):
        res[f"cohen_kappa_{a}_{b}"] = round(cohen_kappa_score(prim[a], prim[b]), 3)
    if len(anns) >= 3:
        from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
        res["fleiss_kappa"] = round(fleiss_kappa(aggregate_raters(prim.values)[0]), 3)
    res["raw_agreement_primary_all"] = round(float((prim.nunique(axis=1) == 1).mean()), 3)

    sets = [a.loc[ids].apply(labels_of, axis=1) for a in anns]
    acc = []
    for k in range(len(ids)):
        cnt = {}
        for s in sets:
            for lab in s.iloc[k]:
                cnt[lab] = cnt.get(lab, 0) + 1
        acc.append({lab for lab, n in cnt.items() if n >= 2})
    key["acceptable"] = [";".join(sorted(s)) for s in acc]
    key["gold_ok"] = [g in s for g, s in zip(key.gold_cat, acc)]
    key["pred_ok"] = [p in s for p, s in zip(key.pred_cat, acc)]
    key["any_ambiguous"] = pd.concat([a.loc[ids].ambiguous.astype(str).str.upper().str.startswith("Y") for a in anns],
                                     axis=1).any(axis=1).values
    for t, g in key.groupby("item_type"):
        res[f"{t}_n"] = len(g)
        res[f"{t}_pct_portal_label_acceptable"] = round(100 * g.gold_ok.mean(), 1)
        res[f"{t}_pct_ambiguous_flag"] = round(100 * g.any_ambiguous.mean(), 1)
        if t == "confused":
            res["confused_pct_prediction_acceptable"] = round(100 * g.pred_ok.mean(), 1)
            res["confused_pct_both_acceptable"] = round(100 * (g.gold_ok & g.pred_ok).mean(), 1)
            res["confused_pct_only_prediction_acceptable"] = round(100 * (~g.gold_ok & g.pred_ok).mean(), 1)
            res["confused_pct_neither"] = round(100 * (~g.gold_ok & ~g.pred_ok).mean(), 1)

    # weighted estimate over the whole cross-source error population
    shares = pd.read_csv(out("annotation", "error_population_shares.csv")).set_index(["gold_cat", "pred_cat"]).share_of_errors
    c = key[key.item_type == "confused"].copy()
    c["w"] = [shares.get((g, p), 0) / ((c.gold_cat == g) & (c.pred_cat == p)).sum() for g, p in zip(c.gold_cat, c.pred_cat)]
    covered = shares.loc[list({(g, p) for g, p in zip(c.gold_cat, c.pred_cat)})].sum()
    est = lambda d: float((d.w * d.pred_ok).sum() / d.w.sum())
    rng = np.random.default_rng(0)
    boots = [est(c.iloc[rng.integers(0, len(c), len(c))]) for _ in range(2000)]
    res["errors_covered_by_sampled_pairs_pct"] = round(100 * covered, 1)
    res["est_pct_of_cross_errors_with_acceptable_prediction"] = round(100 * est(c), 1)
    res["bootstrap95"] = [round(float(100 * np.percentile(boots, 2.5)), 1), round(float(100 * np.percentile(boots, 97.5)), 1)]
    key.to_csv(out("annotation", "annotation_scored.csv"))
    pd.Series(res).to_csv(out("annotation", "agreement_summary.csv"), header=["value"])
    for k, v in res.items():
        print(f"{k:55s} {v}")


if __name__ == "__main__":
    main()
