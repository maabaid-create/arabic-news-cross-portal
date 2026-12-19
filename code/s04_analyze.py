"""Step 4 - every table and figure of the paper, from ONE documented run set.

All numbers come from the per-article prediction files in xp_out/runs/preds,
and xp_out/analysis/figure_sources.json lists the exact run ids behind each
table and figure.

Uncertainty is reported at two levels, kept separate:
  * test-sample uncertainty: story-cluster bootstrap inside one run
    (articles of the same near-duplicate cluster, and all predictions for the
    same target article, are resampled together);
  * training variation: spread over independent source draws x seeds.
Model comparisons use paired differences in macro-F1 (effect size, points),
a t interval over training replicates with Holm correction across the whole
family of comparisons, plus per-run exact McNemar tests of paired
correctness (per direction only, never on pooled predictions, because one
article appears twice there).

Usage: python s04_analyze.py [--B 1000]
"""
import argparse
import json
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config as C
from common import out, stable_int

K = len(C.CATEGORIES)
SRC = {}           # figure/table -> run ids
A = lambda *p: out("analysis", *p)


# ----------------------------------------------------------------- loading
def load_runs():
    rows = []
    for p in sorted(out("runs", "meta").glob("*.json")):
        m = json.loads(p.read_text())
        j = m["job"]
        rows.append({**j, "run_id": m["run_id"], "val_macro_f1": m["val_macro_f1"],
                     "best_epoch": m.get("best_epoch"), "seconds": m.get("seconds")})
    runs = pd.DataFrame(rows)
    sel = json.loads(out("runs", "selection.json").read_text())
    runs["seg"] = runs.seg.fillna("")
    multi = runs.source.str.contains("+", regex=False)
    runs["selected"] = [(not mu) and h == sel[m][s]["value"]
                        for m, s, h, mu in zip(runs.model, runs.source, runs.hp, multi)]
    # tier 5 (two portals -> third): encoders have no grid; SVM keeps the best joint-validation C
    for i, r in runs[multi].iterrows():
        if r.model != "svm":
            runs.at[i, "selected"] = True
        else:
            g = runs[multi & (runs.model == "svm") & (runs.source == r.source) & (runs.seg == "")]
            best = g.sort_values(["val_macro_f1", "hp"], ascending=[False, True]).iloc[0].hp
            runs.at[i, "selected"] = r.hp == best
    return runs, sel


_PRED = {}


def preds(rid):
    if rid not in _PRED:
        _PRED[rid] = pd.read_parquet(out("runs", "preds", f"{rid}.parquet"))
    return _PRED[rid]


def main_runs(runs):
    enc = runs.model.isin(list(C.ENCODERS)) & (runs.maxlen == C.MAIN_MAXLEN)
    svm = (runs.model == "svm") & (runs.seg == "")
    return runs[(enc | svm) & (runs.cond == "none") & runs.selected].copy()


# --------------------------------------------------------------- metrics
def f1_from_conf(conf):                    # conf: (..., K*K) row = gold
    c = conf.reshape(*conf.shape[:-1], K, K)
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    fp = c.sum(-2) - tp
    fn = c.sum(-1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return f1.mean(-1)


def onehot(gold, pred):
    M = np.zeros((len(gold), K * K), dtype=np.float32)
    M[np.arange(len(gold)), gold.astype(int) * K + pred.astype(int)] = 1
    return M


def macro_f1(gold, pred):
    return float(f1_from_conf(onehot(gold, pred).sum(0)))


def cluster_boot(gold, pred_list, groups, B, seed=0, chunk=100):
    """B bootstrap macro-F1 values for each prediction vector, resampling
    whole groups (story clusters / target articles) with the same weights
    for all vectors, so differences are paired."""
    codes, inv = np.unique(groups, return_inverse=True)
    G = len(codes)
    rng = np.random.default_rng(seed)
    Ms = [onehot(gold, p) for p in pred_list]
    res = [np.empty(B) for _ in pred_list]
    for b0 in range(0, B, chunk):
        nb = min(chunk, B - b0)
        W = rng.multinomial(G, np.full(G, 1.0 / G), size=nb).astype(np.float32)[:, inv]
        for r, M in zip(res, Ms):
            r[b0:b0 + nb] = f1_from_conf(W @ M)
    return res


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


# ------------------------------------------------------------ main pieces
def cluster_maps():
    corpus = pd.read_parquet(out("corpus", "corpus.parquet"), columns=["article_id", "cluster_id", "cluster_portals"])
    return dict(zip(corpus.article_id, corpus.cluster_id)), dict(zip(corpus.article_id, corpus.cluster_portals))


def run_level_table(runs, B, cmap):
    rows = []
    for r in runs.itertuples():
        P = preds(r.run_id)
        for (es, ep), g in P.groupby(["eval_set", "eval_portal"]):
            if es == "val":
                continue
            grp = g.article_id.map(cmap).fillna(g.article_id).values
            f1 = macro_f1(g.gold.values, g.pred.values)
            lo, hi = ci(cluster_boot(g.gold.values, [g.pred.values], grp, B, seed=stable_int(r.run_id))[0])
            rows.append({"run_id": r.run_id, "model": r.model, "source": r.source, "draw": r.draw, "seed": r.seed,
                         "cond": r.cond, "maxlen": r.maxlen, "seg": r.seg, "eval_set": es,
                         "target": ep, "n": len(g),
                         "macro_f1": 100 * f1, "ci_low": 100 * lo, "ci_high": 100 * hi,
                         "accuracy": 100 * float((g.gold == g.pred).mean())})
    return pd.DataFrame(rows)


def direction_summary(rl):
    """mean / SD over all replicates, SD across seeds (within draw) and across draws."""
    rows = []
    for (m, s, t, es), g in rl.groupby(["model", "source", "target", "eval_set"]):
        dm = g.groupby("draw").macro_f1.mean()
        sd_seed = g.groupby("draw").macro_f1.std(ddof=1).mean() if g.seed.nunique() > 1 else np.nan
        rows.append({"model": m, "source": s, "target": t, "eval_set": es, "n_runs": len(g),
                     "mean": g.macro_f1.mean(), "sd_all": g.macro_f1.std(ddof=1), "sd_seed_within_draw": sd_seed,
                     "sd_between_draw_means": dm.std(ddof=1), "min": g.macro_f1.min(), "max": g.macro_f1.max(),
                     "mean_test_ci_halfwidth": ((g.ci_high - g.ci_low) / 2).mean()})
    return pd.DataFrame(rows)


def model_level(ds):
    rows = []
    for m, g in ds.groupby("model"):
        ins = g[g.eval_set == "test"]; cr = g[g.eval_set == "cross"]
        rows.append({"model": C.MODEL_LABELS.get(m, m),
                     "in_source_mean_over_3_portals": ins["mean"].mean(),
                     "in_source_portal_means_min": ins["mean"].min(), "in_source_portal_means_max": ins["mean"].max(),
                     "max_in_source_sd_all": ins.sd_all.max(),
                     "cross_mean_over_6_directions": cr["mean"].mean(),
                     "cross_direction_means_min": cr["mean"].min(), "cross_direction_means_max": cr["mean"].max(),
                     "drop_model_level_points": ins["mean"].mean() - cr["mean"].mean(),
                     "retention_pct": 100 * cr["mean"].mean() / ins["mean"].mean()})
    return pd.DataFrame(rows)


def in_vs_cross(rl):
    """Every run x direction: does the cross-source CI lie entirely below the
    same run's in-source CI?  (seed- and direction-level)"""
    ins = rl[rl.eval_set == "test"].set_index("run_id")
    cr = rl[rl.eval_set == "cross"].copy()
    cr["in_f1"] = cr.run_id.map(ins.macro_f1)
    cr["in_ci_low"] = cr.run_id.map(ins.ci_low)
    cr["in_ci_high"] = cr.run_id.map(ins.ci_high)
    cr["cross_ci_entirely_below"] = cr.ci_high < cr.in_ci_low
    return cr[["run_id", "model", "source", "target", "draw", "seed", "in_f1", "in_ci_low", "in_ci_high",
               "macro_f1", "ci_low", "ci_high", "cross_ci_entirely_below"]]


def replicates(mr):
    """(draw, seed) replicates per model; SVM has one fit per draw and is
    paired with each encoder seed of the same draw."""
    seeds = sorted(set(mr[mr.model != "svm"].seed)) or [42]
    rep = {}
    for r in mr.itertuples():
        for sd in (seeds if r.model == "svm" else [r.seed]):
            rep.setdefault((r.model, r.draw, sd), {})[r.source] = r.run_id
    return rep


def comparisons(mr, B, cmap):
    rep = replicates(mr)
    models = sorted(mr.model.unique(), key=lambda m: (m != "svm", m))
    keys = sorted({(d, s) for (_, d, s) in rep})
    per_rep = []
    for a, b in combinations(models, 2):
        for d, s in keys:
            ra, rb = rep.get((a, d, s)), rep.get((b, d, s))
            if not ra or not rb:
                continue
            pooled_g, pooled_a, pooled_b, pooled_grp = [], [], [], []
            for src in C.PORTALS:
                if src not in ra or src not in rb:
                    continue
                Pa = preds(ra[src]); Pb = preds(rb[src])
                Pa = Pa[Pa.eval_set == "cross"].reset_index(drop=True); Pb = Pb[Pb.eval_set == "cross"].set_index(["article_id"]).loc[Pa.article_id].reset_index()
                for tgt, ga in Pa.groupby("eval_portal"):
                    gb = Pb.loc[ga.index]
                    grp = ga.article_id.map(cmap).fillna(ga.article_id).values
                    fa, fb = macro_f1(ga.gold.values, ga.pred.values), macro_f1(ga.gold.values, gb.pred.values)
                    ba, bb = cluster_boot(ga.gold.values, [ga.pred.values, gb.pred.values], grp, B, seed=d * 100 + s)
                    ca = (ga.pred.values == ga.gold.values); cb = (gb.pred.values == ga.gold.values)
                    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                    p_mc = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
                    lo, hi = ci(100 * (ba - bb))
                    per_rep.append({"model_a": a, "model_b": b, "direction": f"{src}->{tgt}", "draw": d, "seed": s,
                                    "delta_macro_f1": 100 * (fa - fb), "test_ci_low": lo, "test_ci_high": hi,
                                    "a_right_b_wrong": n01, "a_wrong_b_right": n10,
                                    "mcnemar_exact_p_paired_correctness": p_mc, "n_articles": len(ga)})
                    pooled_g.append(ga.gold.values); pooled_a.append(ga.pred.values); pooled_b.append(gb.pred.values)
                    pooled_grp.append(grp)
            if pooled_g:
                g_, a_, b_, grp_ = map(np.concatenate, (pooled_g, pooled_a, pooled_b, pooled_grp))
                ba, bb = cluster_boot(g_, [a_, b_], grp_, B, seed=d * 100 + s + 7)
                lo, hi = ci(100 * (ba - bb))
                per_rep.append({"model_a": a, "model_b": b, "direction": "POOLED (6 directions)", "draw": d, "seed": s,
                                "delta_macro_f1": 100 * (macro_f1(g_, a_) - macro_f1(g_, b_)),
                                "test_ci_low": lo, "test_ci_high": hi, "n_predictions": len(g_),
                                "n_unique_target_groups": len(np.unique(grp_)),
                                "mcnemar_exact_p_paired_correctness": np.nan})
    per_rep = pd.DataFrame(per_rep)
    agg = []
    for (a, b, dirn), g in per_rep.groupby(["model_a", "model_b", "direction"]):
        x = g.delta_macro_f1.values
        n = len(x); m = x.mean(); sd = x.std(ddof=1) if n > 1 else np.nan
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
        p = stats.ttest_1samp(x, 0).pvalue if n > 1 and sd > 0 else np.nan
        agg.append({"model_a": a, "model_b": b, "direction": dirn, "n_replicates": n,
                    "mean_delta_points": m, "sd_training_replicates": sd,
                    "t95_low_training": m - half, "t95_high_training": m + half, "p_t_over_replicates": p,
                    "mean_test_ci_low": g.test_ci_low.mean(), "mean_test_ci_high": g.test_ci_high.mean(),
                    "replicates_same_sign": int(max((x > 0).sum(), (x < 0).sum())),
                    "replicates_test_ci_excludes_0": int(((g.test_ci_low > 0) | (g.test_ci_high < 0)).sum())})
    agg = pd.DataFrame(agg)
    agg["p_holm"] = holm(agg.p_t_over_replicates.fillna(1).values)
    return per_rep, agg


def variance_decomposition(rl):
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    d = rl[rl.eval_set == "cross"].copy()
    d["draw"] = d.draw.astype(str)
    d["direction"] = d.source + "->" + d.target
    # residual = training-seed variation (string columns are treated as categorical)
    fit = smf.ols("macro_f1 ~ model * direction + draw", data=d).fit()
    t = anova_lm(fit, typ=2)
    t["eta_sq"] = t.sum_sq / t.sum_sq.sum()
    return t


def ranking_stability(rl):
    d = rl[rl.eval_set == "cross"]
    seeds = sorted(set(d[d.model != "svm"].seed)) or [42]
    rows = []
    for (src, tgt), g in d.groupby(["source", "target"]):
        wins = {}
        reps = 0
        for dr in sorted(g.draw.unique()):
            for sd in seeds:
                gg = g[(g.draw == dr) & ((g.seed == sd) | (g.model == "svm"))]
                if gg.model.nunique() < g.model.nunique():
                    continue
                reps += 1
                w = gg.groupby("model").macro_f1.mean().idxmax()
                wins[w] = wins.get(w, 0) + 1
        rows.append({"direction": f"{src}->{tgt}", "replicates": reps,
                     **{f"best_{C.MODEL_LABELS.get(m, m)}": wins.get(m, 0) for m in sorted(g.model.unique())}})
    return pd.DataFrame(rows)


def clean_subset(mr, pmap):
    """Sensitivity: drop target articles whose story cluster contains ANY
    article of the training portal (near-duplicates across portals)."""
    rows = []
    for r in mr.itertuples():
        P = preds(r.run_id); P = P[P.eval_set == "cross"]
        leak = P.article_id.map(pmap).fillna("").str.contains(r.source)
        for tgt, g in P.groupby("eval_portal"):
            lk = leak.loc[g.index]
            rows.append({"model": r.model, "source": r.source, "target": tgt, "draw": r.draw, "seed": r.seed,
                         "n_full": len(g), "n_removed": int(lk.sum()),
                         "f1_full": 100 * macro_f1(g.gold.values, g.pred.values),
                         "f1_clean": 100 * macro_f1(g.gold.values[~lk.values], g.pred.values[~lk.values])})
    d = pd.DataFrame(rows)
    d["delta_clean_minus_full"] = d.f1_clean - d.f1_full
    return d


def truncation(runs):
    rows = []
    for (m, L), g in runs[runs.model.isin(list(C.ENCODERS)) & (runs.cond == "none")].groupby(["model", "maxlen"]):
        rid = g.sort_values(["draw", "seed"]).run_id.iloc[0]
        P = preds(rid).drop_duplicates("article_id")
        P = P[P.eval_set != "external"]
        cat = P.gold.map(dict(enumerate(C.CATEGORIES)))
        for (portal, c), gg in P.assign(category=cat).groupby(["eval_portal", "category"]):
            rows.append({"tokenizer": C.MODEL_LABELS[m], "max_len": L, "portal": portal, "category": c,
                         "n": len(gg), "median_tokens": float(gg.n_tokens.median()),
                         "pct_truncated": 100 * float((gg.n_tokens > L).mean())})
    return pd.DataFrame(rows)


def paired_effect(runs, rl, cond_filter, label):
    """Paired change (condition - baseline) for the same model, source, draw, seed."""
    base = rl[(rl.cond == "none")]
    rows = []
    for r in runs[cond_filter].itertuples():
        x = rl[rl.run_id == r.run_id]
        if r.model == "svm" and label == "length":
            b = base[(base.model == "svm") & (base.source == r.source) & (base.draw == r.draw) & (base.seg == r.seg.replace(f"@{C.LONG_MAXLEN}", f"@{C.MAIN_MAXLEN}"))]
        else:
            b = base[(base.model == r.model) & (base.source == r.source) & (base.draw == r.draw) & (base.seed == r.seed)
                     & (base.seg == "") & (base.maxlen == (C.MAIN_MAXLEN if r.model != "svm" else 0))]
        for xr in x.itertuples():
            bb = b[(b.eval_set == xr.eval_set) & (b.target == xr.target)]
            if len(bb):
                rows.append({"model": r.model, "variant": r.cond if label == "masking" else (r.seg or f"L{r.maxlen}"),
                             "source": r.source, "target": xr.target, "eval_set": xr.eval_set, "draw": r.draw,
                             "seed": r.seed, "baseline": bb.macro_f1.iloc[0], "variant_f1": xr.macro_f1,
                             "delta": xr.macro_f1 - bb.macro_f1.iloc[0], "run_id": r.run_id,
                             "baseline_run_id": bb.run_id.iloc[0]})
    return pd.DataFrame(rows)


def confusion_figures(mr):
    names = C.CATEGORIES
    for m, g in mr.groupby("model"):
        fig, axes = plt.subplots(3, 3, figsize=(10, 10))
        for i, s in enumerate(C.PORTALS):
            for k, t in enumerate(C.PORTALS):
                ax = axes[i, k]
                Ps = [preds(r) for r in g[g.source == s].run_id]
                es = "test" if s == t else "cross"
                conf = np.zeros((K, K))
                for P in Ps:
                    q = P[(P.eval_set == es) & (P.eval_portal == t)]
                    conf += onehot(q.gold.values, q.pred.values).sum(0).reshape(K, K)
                conf = 100 * conf / conf.sum(1, keepdims=True)
                ax.imshow(conf, cmap="Greys", vmin=0, vmax=100)
                for a in range(K):
                    for b in range(K):
                        ax.text(b, a, f"{conf[a, b]:.0f}", ha="center", va="center", fontsize=7,
                                color="white" if conf[a, b] > 55 else "black")
                ax.set_xticks(range(K)); ax.set_yticks(range(K))
                ax.set_xticklabels(names, rotation=45, fontsize=7); ax.set_yticklabels(names, fontsize=7)
                ax.set_title(f"{s} → {t}", fontsize=9)
        fig.suptitle(f"{C.MODEL_LABELS.get(m, m)}: row-normalized confusion (%), mean of {len(g) // 3} runs per source",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(A(f"fig_confusion_{m}.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        SRC[f"fig_confusion_{m}.png"] = sorted(g.run_id)


def direction_figure(ds):
    d = ds[ds.eval_set == "cross"].copy()
    d["direction"] = d.source.str[:5] + "→" + d.target.str[:5]
    dirs = sorted(d.direction.unique())
    order = ["svm"] + list(C.ENCODERS)
    models = [m for m in order if m in set(d.model)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / len(models)
    hatches = ["", "///", "...", "xx"]
    for i, m in enumerate(models):
        g = d[d.model == m].set_index("direction").reindex(dirs)
        ax.bar(np.arange(len(dirs)) + i * w, g["mean"], w, yerr=g.sd_all, capsize=2, color="white",
               edgecolor="black", hatch=hatches[i % 4], label=C.MODEL_LABELS.get(m, m))
    ax.set_xticks(np.arange(len(dirs)) + w * (len(models) - 1) / 2)
    ax.set_xticklabels(dirs, fontsize=8)
    ax.set_ylabel("Macro-F1 (%)"); ax.set_ylim(max(0, 5 * np.floor((d["mean"] - d.sd_all.fillna(0)).min() / 5) - 5), 100)
    ax.legend(fontsize=8, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    fig.tight_layout(); fig.savefig(A("fig_directions.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def same_test_table(mr, B, cmap):
    """In-source and cross-source scored on the SAME articles: the fixed test split
    of each target portal (simulated referee: "même test fixe par portail")."""
    rows = []
    for d in sorted(mr.draw.unique()):
        man = pd.read_csv(out("splits", f"draw{d}_manifest.csv"), usecols=["article_id", "portal", "split"])
        test_ids = {p: set(g.article_id) for p, g in man[man.split == "test"].groupby("portal")}
        for r in mr[mr.draw == d].itertuples():
            P = preds(r.run_id)
            for tgt in C.PORTALS:
                es = "test" if tgt == r.source else "cross"
                g = P[(P.eval_set == es) & (P.eval_portal == tgt) & P.article_id.isin(test_ids[tgt])]
                if not len(g):
                    continue
                grp = g.article_id.map(cmap).fillna(g.article_id).values
                lo, hi = ci(cluster_boot(g.gold.values, [g.pred.values], grp, B, seed=stable_int(r.run_id + tgt))[0])
                rows.append({"run_id": r.run_id, "model": r.model, "source": r.source, "target": tgt,
                             "draw": d, "seed": r.seed, "kind": "in" if es == "test" else "cross", "n": len(g),
                             "macro_f1": 100 * macro_f1(g.gold.values, g.pred.values),
                             "ci_low": 100 * lo, "ci_high": 100 * hi})
    t = pd.DataFrame(rows)
    summ = t.groupby(["model", "target", "kind", "source"]).macro_f1.agg(["mean", "std", "count"]).reset_index()
    return t, summ


def multi_source_table(runs, rl_single, B, cmap):
    """Tier 5: two portals -> third, compared with each single portal -> same target
    (same draw 0 and seeds, equal training size)."""
    m = runs[runs.source.str.contains("+", regex=False) & runs.selected].copy()
    if not len(m):
        return None, None
    rl = run_level_table(m, B, cmap)
    rows = []
    for (mod, src, seg), g in rl[rl.eval_set == "cross"].groupby(["model", "source", "seg"]):
        tgt = g.target.iloc[0]
        single = rl_single[(rl_single.eval_set == "cross") & (rl_single.model == mod) & (rl_single.seg == seg)
                           & (rl_single.draw == 0) & (rl_single.target == tgt)
                           & rl_single.source.isin(src.split("+"))]
        by_src = single.groupby("source").macro_f1.mean()
        rows.append({"model": mod if not seg else f"svm_{seg}", "sources": src, "target": tgt,
                     "n_runs": len(g), "multi_mean": g.macro_f1.mean(), "multi_sd": g.macro_f1.std(ddof=1),
                     "single_best": by_src.max() if len(by_src) else np.nan,
                     "single_mean": by_src.mean() if len(by_src) else np.nan,
                     "gain_vs_best_single": g.macro_f1.mean() - by_src.max() if len(by_src) else np.nan,
                     "gain_vs_mean_single": g.macro_f1.mean() - by_src.mean() if len(by_src) else np.nan})
    return rl, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=C.BOOTSTRAP_B)
    B = ap.parse_args().B
    runs_all, sel = load_runs()
    tier5 = runs_all[runs_all.tier == 5]
    runs = runs_all[~runs_all.tier.isin([5, 6])].copy()      # tier 6 (ANAD) is analysed by s07_external.py
    cmap, pmap = cluster_maps()
    mr = main_runs(runs)
    print(f"{len(runs)} runs; main run set: {len(mr)}")
    SRC["main_run_set"] = sorted(mr.run_id)

    rl_all = run_level_table(runs[runs.selected], B, cmap)
    rl_all.to_csv(A("runs_by_eval_set.csv"), index=False)
    rl = rl_all[rl_all.run_id.isin(mr.run_id)]

    ds = direction_summary(rl[rl.eval_set.isin(["test", "cross"])])
    ds.round(2).to_csv(A("table_directions.csv"), index=False)
    ml = model_level(ds); ml.round(2).to_csv(A("table_model_level.csv"), index=False)
    SRC["table_directions.csv"] = SRC["table_model_level.csv"] = SRC["main_run_set"]
    ivc = in_vs_cross(rl); ivc.round(2).to_csv(A("ci_in_vs_cross_by_run.csv"), index=False)

    per_rep, agg = comparisons(mr, B, cmap)
    per_rep.round(4).to_csv(A("comparisons_by_replicate.csv"), index=False)
    agg.round(4).to_csv(A("comparisons_summary.csv"), index=False)

    variance_decomposition(rl).round(4).to_csv(A("anova_cross_f1.csv"))
    ranking_stability(rl).to_csv(A("ranking_stability.csv"), index=False)
    cs = clean_subset(mr, pmap); cs.round(3).to_csv(A("sensitivity_neardup_clean.csv"), index=False)
    truncation(runs).round(2).to_csv(A("truncation_rates.csv"), index=False)

    seg_rl = rl_all[rl_all.run_id.isin(runs[(runs.model == "svm") & (runs.seg != "")].run_id)]
    if len(seg_rl):
        direction_summary(seg_rl.assign(model="svm_" + seg_rl.seg)).round(2).to_csv(A("table_svm_matched_segments.csv"), index=False)
    long_f = (runs.cond == "none") & runs.selected & (((runs.model != "svm") & (runs.maxlen == C.LONG_MAXLEN))
                                                       | ((runs.model == "svm") & runs.seg.str.endswith(f"@{C.LONG_MAXLEN}")))
    le = paired_effect(runs, rl_all, long_f, "length"); le.round(3).to_csv(A("length_effect_paired.csv"), index=False)
    mk = paired_effect(runs, rl_all, (runs.cond != "none") & runs.selected, "masking")
    mk.round(3).to_csv(A("masking_effect_paired.csv"), index=False)
    if len(mk):
        mk.groupby(["model", "variant", "eval_set"]).delta.agg(["mean", "std", "min", "max", "count"]).round(2) \
          .to_csv(A("masking_effect_summary.csv"))
    if len(le):
        le.groupby(["model", "variant", "eval_set"]).delta.agg(["mean", "std", "min", "max", "count"]).round(2) \
          .to_csv(A("length_effect_summary.csv"))

    ext = rl[rl.eval_set == "external"]
    if len(ext):
        ext.groupby(["model", "target"]).macro_f1.agg(["mean", "std", "count"]).round(2).to_csv(A("external_by_site.csv"))

    st, st_sum = same_test_table(mr, B, cmap)
    st.round(3).to_csv(A("same_test_by_run.csv"), index=False)
    st_sum.round(2).to_csv(A("table_same_test_in_vs_cross.csv"), index=False)
    SRC["table_same_test_in_vs_cross.csv"] = SRC["main_run_set"]

    if len(tier5):
        rl5, ms = multi_source_table(tier5, rl_all, B, cmap)
        if ms is not None:
            rl5.to_csv(A("runs_multi_source.csv"), index=False)
            ms.round(2).to_csv(A("table_multi_source.csv"), index=False)
            SRC["table_multi_source.csv"] = sorted(tier5[tier5.selected].run_id)
            print(ms.round(2).to_string(index=False))

    confusion_figures(mr); direction_figure(ds)
    SRC["fig_directions.png"] = SRC["main_run_set"]
    A("figure_sources.json").write_text(json.dumps(SRC, indent=1))
    A("selection_used.json").write_text(json.dumps(sel, indent=2))
    print(ml.round(2).to_string(index=False))
    print(agg[agg.direction.str.startswith("POOLED")].round(3).to_string(index=False))
    print(f"\nAll outputs in {A('')}")


if __name__ == "__main__":
    main()
