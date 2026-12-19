"""Step 7 - analysis of tier 6 (second corpus, ANAD).  Run after  s03_run.py --tier 6.

Writes to xp_out/analysis/:
  external_runs.csv            one row per run x evaluation set (macro-F1 with 95% bootstrap CI, accuracy)
  table_external.csv           model x training portal x target: mean / SD over the two seeds
  table_external_summary.csv   model level: in-source, SANAD cross-source, AlArabiya-2021, ANAD-other
  external_vs_tier1.csv        same configuration in tier 1 (draw 0): reproducibility check
  external_pairs.csv           paired model differences on ANAD-other (6 replicates: 3 portals x 2 seeds)
  external_accuracy_by_site.csv  accuracy per original ANAD site (sites hold only some categories)
  external_confusion_<model>.csv summed confusion matrices on ANAD-other
"""
import numpy as np
import pandas as pd
from scipy import stats

import config as C
import s04_analyze as S
from common import out

A = lambda f: out("analysis", f)


def main():
    runs_all, sel = S.load_runs()
    r6 = runs_all[(runs_all.tier == 6) & runs_all.selected]
    if not len(r6):
        raise SystemExit("No tier-6 runs found: run  python s03_run.py --tier 6  first.")
    cmap, _ = S.cluster_maps()
    ext = pd.read_parquet(out("external", "external.parquet"), columns=["article_id", "site", "origin_site"])
    origin = dict(zip(ext.article_id, ext.origin_site))

    rl = S.run_level_table(r6, C.BOOTSTRAP_B, cmap)
    rl["target"] = rl.target.str.replace("EXT:", "", regex=False)
    rl.to_csv(A("external_runs.csv"), index=False)

    rl["kind"] = np.select([rl.eval_set == "test", rl.eval_set == "cross", rl.target == "AlArabiya-2021"],
                           ["in-source", "SANAD cross", "AlArabiya-2021"], "ANAD-other")
    t = rl.groupby(["model", "source", "kind", "target"]).agg(n_runs=("macro_f1", "size"), mean=("macro_f1", "mean"),
                                                              sd=("macro_f1", "std"), acc=("accuracy", "mean")).reset_index()
    t.round(2).to_csv(A("table_external.csv"), index=False)

    rows = []
    for m, g in rl.groupby("model"):
        k = g.groupby("kind").macro_f1.mean()
        same_pub = g[(g.kind == "AlArabiya-2021") & (g.source == "AlArabiya")].macro_f1.mean()
        other_pub = g[(g.kind == "AlArabiya-2021") & (g.source != "AlArabiya")].macro_f1.mean()
        rows.append({"model": C.MODEL_LABELS.get(m, m), "in_source": k.get("in-source"),
                     "sanad_cross": k.get("SANAD cross"), "anad_other": k.get("ANAD-other"),
                     "alarabiya2021_from_AlArabiya": same_pub, "alarabiya2021_from_other_portals": other_pub,
                     "drop_to_anad_other": k.get("in-source") - k.get("ANAD-other")})
    summ = pd.DataFrame(rows)
    summ.round(2).to_csv(A("table_external_summary.csv"), index=False)
    print(summ.round(2).to_string(index=False))

    # reproducibility: the same configuration was run in tier 1 (draw 0, same seeds)
    t1 = runs_all[(runs_all.tier == 1) & runs_all.selected & (runs_all.draw == 0) & (runs_all.cond == "none")
                  & (runs_all.seg == "") & runs_all.model.isin(r6.model.unique())]
    t1 = t1[t1.seed.isin(r6.seed.unique())]
    rl1 = S.run_level_table(t1, 200, cmap)
    key = ["model", "source", "seed", "eval_set", "target"]
    cmp_ = rl[rl.eval_set.isin(["test", "cross"])].merge(rl1, on=key, suffixes=("_t6", "_t1"))
    cmp_["diff"] = cmp_.macro_f1_t6 - cmp_.macro_f1_t1
    cmp_[key + ["macro_f1_t6", "macro_f1_t1", "diff"]].round(3).to_csv(A("external_vs_tier1.csv"), index=False)
    print("tier 6 vs tier 1 (same config): mean |diff| %.2f, max |diff| %.2f points"
          % (cmp_["diff"].abs().mean(), cmp_["diff"].abs().max()))

    # paired model differences on ANAD-other
    ao = rl[rl.kind == "ANAD-other"].copy()
    ao["rep"] = ao.source + "_" + ao.seed.astype(str)
    svm = ao[ao.model == "svm"].set_index("source").macro_f1
    prs = []
    models = sorted(ao.model.unique())
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            if "svm" in (a, b):
                enc = b if a == "svm" else a
                e = ao[ao.model == enc]
                d = (e.source.map(svm) - e.macro_f1.values).values * (1 if a == "svm" else -1)
            else:
                x = ao[ao.model == a].set_index("rep").macro_f1
                y = ao[ao.model == b].set_index("rep").macro_f1
                d = (x - y.reindex(x.index)).values
            tt = stats.ttest_1samp(d, 0) if len(d) > 1 and np.std(d) > 0 else None
            prs.append({"model_a": a, "model_b": b, "n": len(d), "mean_delta": d.mean(),
                        "t_p": tt.pvalue if tt else np.nan, "same_sign": int(max((d > 0).sum(), (d < 0).sum()))})
    pr = pd.DataFrame(prs)
    if len(pr):
        pr["p_holm"] = np.minimum(1, np.maximum.accumulate(
            np.sort(pr.t_p.fillna(1).values) * (len(pr) - np.arange(len(pr)))))[np.argsort(np.argsort(pr.t_p.fillna(1).values))]
    pr.round(4).to_csv(A("external_pairs.csv"), index=False)

    # accuracy per original site and confusion matrices on ANAD-other
    acc_rows = []
    K = len(C.CATEGORIES)
    for m, g in r6.groupby("model"):
        conf = np.zeros((K, K), dtype=int)
        for rid in g.run_id:
            P = S.preds(rid)
            P = P[P.eval_set == "external"].copy()
            P["origin"] = P.article_id.map(origin)
            for o, h in P.groupby("origin"):
                acc_rows.append({"model": m, "run_id": rid, "origin_site": o, "n": len(h),
                                 "accuracy": 100 * float((h.gold == h.pred).mean())})
            h = P[P.eval_portal == "EXT:ANAD-other"]
            np.add.at(conf, (h.gold.values.astype(int), h.pred.values.astype(int)), 1)
        pd.DataFrame(conf, index=C.CATEGORIES, columns=C.CATEGORIES).to_csv(A(f"external_confusion_{m}.csv"))
    pd.DataFrame(acc_rows).groupby(["model", "origin_site"]).agg(n=("n", "first"), accuracy=("accuracy", "mean")) \
        .round(2).to_csv(A("external_accuracy_by_site.csv"))
    print(f"\nAll outputs in {A('')}")


if __name__ == "__main__":
    main()
