"""Step 5 - blinded, stratified sample for human re-annotation.

Takes the main run set, draw 0.  For every cross-source target article it
takes the majority prediction over all models, seeds and both training
portals.  Items:
  * 'confused' : majority prediction != portal label, stratified over the
                 most frequent (label -> prediction) pairs and target portals
  * 'control'  : majority prediction == portal label, stratified by category
Items are shuffled and given neutral ids; portal, label and prediction are
NOT shown to annotators (they stay in annotation_key.csv).

Outputs (xp_out/annotation/):
  annotation_items.csv           give this to EVERY annotator (UTF-8 with BOM, opens in Excel)
  annotator_TEMPLATE.csv         each annotator fills one copy independently
  annotation_key.csv             keep private until agreement is computed
  annotation_rubric.md           the common rubric

Usage: python s05_annotation_sample.py [--pairs 8 --per-pair 25 --controls-per-class 8]
"""
import argparse

import numpy as np
import pandas as pd

import config as C
from common import apply_condition, load_boilerplate, load_draw, out
from s04_analyze import load_runs, main_runs, preds

RUBRIC = f"""# Annotation rubric (topic of a news article)

Read the article and answer, without looking anything up:

1. **primary_topic** - the ONE section that fits best: {", ".join(C.CATEGORIES)}, or Other.
2. **also_fits** - any OTHER sections that would also be a reasonable home for the
   article (separate with ;). Leave empty if only one fits.
   Example: an article on a central-bank decision driven by a government crisis
   -> primary Finance, also_fits Politics.
3. **ambiguous** - Y if you hesitated seriously between two or more sections, else N.

Definitions
- Culture: arts, literature, cinema, music, heritage, cultural events, religion-as-culture.
- Finance: economy, markets, companies, banking, trade, oil prices, budgets.
- Medical: health, diseases, hospitals, medicine, nutrition, health policy.
- Politics: government, elections, diplomacy, conflict, security, law.
- Sports: competitions, clubs, athletes, sports administration.
- Tech: technology, internet, telecoms, devices, science and space.

Work alone; do not discuss items with the other annotators until all are done.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--per-pair", type=int, default=25)
    ap.add_argument("--controls-per-class", type=int, default=8)
    ap.add_argument("--chars", type=int, default=1500)
    a = ap.parse_args()

    runs, _ = load_runs()
    mr = main_runs(runs)
    mr = mr[mr.draw == 0]
    votes = []
    for rid in mr.run_id:
        P = preds(rid)
        votes.append(P[P.eval_set == "cross"][["article_id", "eval_portal", "gold", "pred"]])
    v = pd.concat(votes)
    maj = v.groupby("article_id").agg(gold=("gold", "first"), portal=("eval_portal", "first"),
                                      pred=("pred", lambda s: s.value_counts().idxmax()),
                                      agree=("pred", lambda s: s.value_counts().iloc[0] / len(s)))
    cats = dict(enumerate(C.CATEGORIES))
    maj["gold_cat"] = maj.gold.map(cats); maj["pred_cat"] = maj.pred.map(cats)
    rng = np.random.default_rng(2027)

    conf = maj[maj.gold != maj.pred]
    top = conf.groupby(["gold_cat", "pred_cat"]).size().sort_values(ascending=False).head(a.pairs)
    print("most frequent cross-source confusions (label -> majority prediction):\n", top)
    items = []
    for (g, p), _ in top.items():
        pool = conf[(conf.gold_cat == g) & (conf.pred_cat == p)]
        per_portal = max(1, a.per_pair // pool.portal.nunique())
        for _, pp in pool.groupby("portal"):
            take = pp.iloc[rng.choice(len(pp), min(len(pp), per_portal), replace=False)]
            items.append(take.assign(item_type="confused"))
    ok = maj[maj.gold == maj.pred]
    for c, pool in ok.groupby("gold_cat"):
        items.append(pool.iloc[rng.choice(len(pool), min(len(pool), a.controls_per_class), replace=False)]
                     .assign(item_type="control"))
    items = pd.concat(items).reset_index()
    items = items.sample(frac=1, random_state=11).reset_index(drop=True)
    items["item_id"] = [f"T{i+1:03d}" for i in range(len(items))]

    # blinding: remove portal boilerplate (bylines, footers) and outlet-identifying names
    d0 = load_draw(0).set_index("article_id")
    boiler = load_boilerplate()
    def blind(aid):
        t = apply_condition(d0.at[aid, "text"], "deboiler", aid, boiler.get(d0.at[aid, "portal"]))
        return apply_condition(t, "outlet", aid).replace(C.MASK_PLACEHOLDER, "[...]")[: a.chars]
    items["text"] = items.article_id.map(blind)
    d = out("annotation", "x")
    items[["item_id", "text"]].to_csv(out("annotation", "annotation_items.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({"item_id": items.item_id, "primary_topic": "", "also_fits": "", "ambiguous": "", "comment": ""}) \
        .to_csv(out("annotation", "annotator_TEMPLATE.csv"), index=False, encoding="utf-8-sig")
    items[["item_id", "article_id", "portal", "item_type", "gold_cat", "pred_cat", "agree"]] \
        .to_csv(out("annotation", "annotation_key.csv"), index=False)
    out("annotation", "annotation_rubric.md").write_text(RUBRIC, encoding="utf-8")
    # share of all cross-source errors covered by each sampled confusion pair (for re-weighting later)
    (conf.groupby(["gold_cat", "pred_cat"]).size() / len(conf)).rename("share_of_errors") \
        .to_csv(out("annotation", "error_population_shares.csv"))
    print(items.item_type.value_counts().to_dict(), "items written to", d.parent)


if __name__ == "__main__":
    main()
