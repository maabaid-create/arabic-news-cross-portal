"""Step 8 - paired comparison of in-source and cross-source scores on the SAME articles.

For every target portal, draw and seed, the model trained on the target portal and a model trained on
another portal (same model type, draw and seed) are scored on the target's test split.  The difference
in macro-F1 (in - cross) gets a 95% CI from a paired story-cluster bootstrap: both prediction vectors
are resampled with the same cluster weights, so the interval is for the difference itself
(simulated referee 2, point 3).  Training variation is reported separately at the draw level.

Writes to xp_out/analysis/:
  same_test_paired_by_run.csv     one row per comparison (difference, paired 95% CI)
  table_same_test_paired.csv      per model: mean gap, how many paired CIs exclude 0, draw-level means
"""
import numpy as np
import pandas as pd

import config as C
import s04_analyze as S
from common import out


def main(B=C.BOOTSTRAP_B):
    runs_all, _ = S.load_runs()
    mr = S.main_runs(runs_all[~runs_all.tier.isin([5, 6])])
    cmap, _ = S.cluster_maps()
    rows = []
    for d in sorted(mr.draw.unique()):
        man = pd.read_csv(out("splits", f"draw{d}_manifest.csv"), usecols=["article_id", "portal", "split"])
        test_ids = {p: set(g.article_id) for p, g in man[man.split == "test"].groupby("portal")}
        md = mr[mr.draw == d]
        for (model, seed), g in md.groupby(["model", "seed"]):
            by_src = {r.source: r.run_id for r in g.itertuples()}
            for tgt in C.PORTALS:
                if tgt not in by_src:
                    continue
                Pin = S.preds(by_src[tgt])
                Pin = Pin[(Pin.eval_set == "test") & (Pin.eval_portal == tgt) & Pin.article_id.isin(test_ids[tgt])]
                Pin = Pin.set_index("article_id").sort_index()
                for src, rid in by_src.items():
                    if src == tgt:
                        continue
                    Px = S.preds(rid)
                    Px = Px[(Px.eval_set == "cross") & (Px.eval_portal == tgt)].set_index("article_id")
                    Px = Px.reindex(Pin.index)
                    ok = Px.pred.notna().values
                    gold = Pin.gold.values[ok]
                    a, b = Pin.pred.values[ok], Px.pred.values[ok].astype(int)
                    grp = pd.Series(Pin.index[ok]).map(cmap).fillna(pd.Series(Pin.index[ok])).values
                    bi, bx = S.cluster_boot(gold, [a, b], grp, B, seed=S.stable_int(f"{rid}{tgt}paired"))
                    diff = 100 * (bi - bx)
                    rows.append({"model": model, "target": tgt, "source": src, "draw": d, "seed": seed, "n": int(ok.sum()),
                                 "in_f1": 100 * S.macro_f1(gold, a), "cross_f1": 100 * S.macro_f1(gold, b),
                                 "diff_ci_low": np.percentile(diff, 2.5), "diff_ci_high": np.percentile(diff, 97.5)})
    t = pd.DataFrame(rows)
    t["gap"] = t.in_f1 - t.cross_f1
    t["ci_excludes_0"] = t.diff_ci_low > 0
    t.round(3).to_csv(out("analysis", "same_test_paired_by_run.csv"), index=False)
    draw_means = t.groupby(["model", "draw"]).gap.mean().unstack()
    summ = t.groupby("model").agg(n_comparisons=("gap", "size"), mean_gap=("gap", "mean"), min_gap=("gap", "min"),
                                  max_gap=("gap", "max"), ci_excludes_0=("ci_excludes_0", "sum"),
                                  mean_ci_halfwidth=("diff_ci_high", lambda s: np.nan))
    summ["mean_ci_halfwidth"] = t.assign(h=(t.diff_ci_high - t.diff_ci_low) / 2).groupby("model").h.mean()
    for dcol in draw_means.columns:
        summ[f"draw{dcol}_mean_gap"] = draw_means[dcol]
    summ.round(2).to_csv(out("analysis", "table_same_test_paired.csv"))
    print(summ.round(2).to_string())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=C.BOOTSTRAP_B)
    main(ap.parse_args().B)
