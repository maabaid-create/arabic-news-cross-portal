"""Step 2 - independent source draws, grouped stratified splits, masking statistics.

For each draw d (config.DRAWS) and portal: sample N_PER_CAT articles per
category from the de-duplicated pool, then split 70/10/20 with
StratifiedGroupKFold so that near-duplicate stories (same cluster_id) never
fall in two different splits.  The cross-source target set of a portal is
all of its sampled articles (exactly 6 x 2,000 = 12,000).

Outputs (xp_out/splits/):
  draw{d}.parquet           text + labels + split for the jobs
  draw{d}_manifest.csv      article ids, SANAD file paths, MD5 hashes, split  (publish this)
  split_counts.csv          support by draw, portal, split and class
  masking_stats.csv         matches per portal: outlet-identifying vs topical, boilerplate removed
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config as C
from common import apply_condition, find_outlet_tokens, label_ids, load_boilerplate, out


def split_portal(g: pd.DataFrame, seed: int) -> pd.Series:
    skf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=g.index)
    for k, (_, te) in enumerate(skf.split(g, g.category, groups=g.cluster_id)):
        fold.iloc[te] = k
    return fold.map(lambda k: "train" if k < 7 else ("val" if k == 7 else "test"))


def masking_stats(d: pd.DataFrame, boiler: dict, draw: int) -> list:
    rows = []
    for portal, g in d.groupby("portal"):
        n_out = n_top = art_out = art_top = art_any = 0
        names = {}
        removed_chars = 0
        for aid, t in zip(g.article_id, g.text):
            hits = find_outlet_tokens(t)
            o = sum(k == "outlet" for *_, k in hits); tp = len(hits) - o
            n_out += o; n_top += tp
            art_out += o > 0; art_top += tp > 0; art_any += len(hits) > 0
            for _, _, nm, k in hits:
                names[f"{nm}|{k}"] = names.get(f"{nm}|{k}", 0) + 1
            removed_chars += len(t) - len(apply_condition(t, "deboiler", aid, boiler.get(portal)))
        n = len(g)
        rows.append({"draw": draw, "portal": portal, "articles": n,
                     "pct_articles_any_match": 100 * art_any / n,
                     "pct_articles_outlet_match": 100 * art_out / n,
                     "pct_articles_topical_match": 100 * art_top / n,
                     "outlet_matches": n_out, "topical_matches": n_top,
                     "mean_masked_tokens_allnames": (n_out + n_top) / n,
                     "pct_chars_removed_deboiler": 100 * removed_chars / g.text.str.len().sum(),
                     "matches_by_name_kind": json.dumps(names, ensure_ascii=False)})
    return rows


def main():
    corpus = pd.read_parquet(out("corpus", "corpus.parquet"))
    have = set(zip(corpus.portal, corpus.category))
    missing = [(p, c) for p in C.PORTALS for c in C.CATEGORIES if (p, c) not in have]
    if missing:
        raise SystemExit(f"STOP: missing portal/category cells {missing}. Check SANAD_DIR and the folder names.")
    boiler = load_boilerplate()
    lab = label_ids()
    counts, mstats = [], []
    for draw in C.DRAWS:
        seed = C.DRAW_SEED[draw]
        rng = np.random.default_rng(seed)
        parts = []
        for (portal, cat), g in corpus.groupby(["portal", "category"]):
            if len(g) < C.N_PER_CAT:
                raise SystemExit(f"{portal}/{cat}: only {len(g)} articles after filtering")
            parts.append(g.iloc[np.sort(rng.choice(len(g), C.N_PER_CAT, replace=False))])
        d = pd.concat(parts)
        d["split"] = pd.concat([split_portal(g, seed) for _, g in d.groupby("portal")])
        d["label"] = d.category.map(lab)
        d = d[["article_id", "portal", "category", "label", "split", "cluster_id", "cross_neardup",
               "relpath", "hash", "n_chars", "text"]].reset_index(drop=True)
        d.to_parquet(out("splits", f"draw{draw}.parquet"), index=False)
        d.drop(columns="text").to_csv(out("splits", f"draw{draw}_manifest.csv"), index=False)
        c = d.groupby(["portal", "split", "category"]).size().rename("n").reset_index()
        counts.append(c.assign(draw=draw))
        mstats += masking_stats(d, boiler, draw)
        print(f"draw {draw}: {len(d):,} articles;",
              d.groupby(["portal", "split"]).size().unstack().to_dict("index"))
    pd.concat(counts).pivot_table(index=["draw", "portal", "split"], columns="category", values="n") \
        .to_csv(out("splits", "split_counts.csv"))
    pd.DataFrame(mstats).to_csv(out("splits", "masking_stats.csv"), index=False)
    print(pd.DataFrame(mstats).drop(columns="matches_by_name_kind").round(2).to_string())


if __name__ == "__main__":
    main()
