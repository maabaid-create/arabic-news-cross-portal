"""Step 9 - zero-shot instruction-tuned LLM on the same articles .

A zero-shot model is fitted on NO portal, so it tests two things at once:
  1. how a large generative model does on each portal's labels without any training data;
  2. whether the portals' label boundaries differ (if the LLM disagrees most with one portal's
     labels, and mostly in the same category pairs as the fine-tuned cross-source models, the
     disagreement lies in the labels, not in what a model learned from one newsroom).

Sample (seed 2028, fixed):
  SANAD   100 articles per category from the draw-0 TEST split of each portal  (3 x 600)
  ANAD    100 articles per category from ANAD-other and from AlArabiya-2021     (2 x 600)
  ANNOT   the 214 blinded annotation items (same text the annotators saw)
Every text is blinded exactly like the annotation items: portal boilerplate removed (SANAD),
outlet-identifying names masked, first 1,500 characters.

Scoring: one forward pass per article; the answer is the option letter (A-F) with the highest
next-token logit after the chat prompt (no free generation, so no parsing failures).  The
category definitions are the ones given to the human annotators.

Usage
  python s09_llm_zeroshot.py                      # run (resumes if interrupted)
  python s09_llm_zeroshot.py --analyze            # tables (CPU)
  XP_LLM=humain-ai/ALLaM-7B-Instruct-preview python s09_llm_zeroshot.py   # optional second model
Outputs: xp_out/llm/<model_short>/preds.parquet, run_info.json and analysis/*.csv
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import config as C
from common import apply_condition, load_boilerplate, load_draw, out

MODEL = os.environ.get("XP_LLM", "Qwen/Qwen2.5-7B-Instruct")
SHORT = MODEL.split("/")[-1]
SEED = 2028
PER_CAT = int(os.environ.get("XP_LLM_PER_CAT", 100))
CHARS = 1500
LETTERS = ["A", "B", "C", "D", "E", "F"]          # same order as C.CATEGORIES

DEFS = {   # identical to the annotation rubric (s05_annotation_sample.py)
    "Culture": "arts, literature, cinema, music, heritage, cultural events, religion-as-culture",
    "Finance": "economy, markets, companies, banking, trade, oil prices, budgets",
    "Medical": "health, diseases, hospitals, medicine, nutrition, health policy",
    "Politics": "government, elections, diplomacy, conflict, security, law",
    "Sports": "competitions, clubs, athletes, sports administration",
    "Tech": "technology, internet, telecoms, devices, science and space",
}
SYSTEM = "You are an expert editor who assigns Arabic news articles to newspaper sections."


def prompt(text):
    opts = "\n".join(f"{L}) {c}: {DEFS[c]}" for L, c in zip(LETTERS, C.CATEGORIES))
    return (f"Article (Arabic, possibly truncated):\n\"\"\"\n{text}\n\"\"\"\n\n"
            f"Which ONE newspaper section fits this article best?\n{opts}\n\n"
            "Answer with the letter only.")


def odir(*p):
    d = out("llm", SHORT)
    return d.joinpath(*p)


# ----------------------------------------------------------------- sample
def build_sample():
    rng = np.random.default_rng(SEED)
    boiler = load_boilerplate()
    blind = lambda t, aid, b: apply_condition(apply_condition(t, "deboiler", aid, b), "outlet", aid) \
        .replace(C.MASK_PLACEHOLDER, "[...]")[:CHARS]
    rows = []
    d0 = load_draw(0)
    te = d0[d0.split == "test"]
    for (p, c), g in te.groupby(["portal", "category"]):
        g = g.iloc[np.sort(rng.choice(len(g), min(PER_CAT, len(g)), replace=False))]
        for r in g.itertuples():
            rows.append(("SANAD", p, r.article_id, int(r.label), "", blind(r.text, r.article_id, boiler.get(p))))
    ep = out("external", "external.parquet")
    if ep.exists():
        e = pd.read_parquet(ep)
        for (s, c), g in e.groupby(["site", "category"]):
            g = g.iloc[np.sort(rng.choice(len(g), min(PER_CAT, len(g)), replace=False))]
            for r in g.itertuples():
                rows.append(("ANAD", s, r.article_id, int(r.label), r.origin_site, blind(r.text, r.article_id, None)))
    else:
        print("note: no external.parquet, ANAD skipped")
    ai, ak = out("annotation", "annotation_items.csv"), out("annotation", "annotation_key.csv")
    if ai.exists() and ak.exists():
        items = pd.read_csv(ai, encoding="utf-8-sig").merge(pd.read_csv(ak), on="item_id")
        lab = {c: i for i, c in enumerate(C.CATEGORIES)}
        for r in items.itertuples():
            rows.append(("ANNOT", r.portal, r.item_id, lab[r.gold_cat], r.article_id, str(r.text)[:CHARS]))
    else:
        print("note: no annotation items, ANNOT skipped")
    s = pd.DataFrame(rows, columns=["corpus", "set", "id", "gold", "extra", "text"])
    print(s.groupby(["corpus", "set"]).size().to_string())
    return s


# ------------------------------------------------------------------ model
def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {"device_map": "auto"}
    if not torch.cuda.is_available():
        print("WARNING: no GPU - this will be very slow (Runtime -> Change runtime type -> T4 GPU)")
        kw["dtype"] = torch.float32
    elif os.environ.get("XP_LLM_4BIT", "1") == "1":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["dtype"] = torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, **kw).eval()
    return tok, model


def letter_ids(tok):
    """Token ids that can start each answer letter ("A" and " A")."""
    ids = []
    for L in LETTERS:
        cand = set()
        for form in (L, " " + L):
            t = tok.encode(form, add_special_tokens=False)
            if len(t) == 1:
                cand.add(t[0])
        if not cand:
            raise SystemExit(f"letter {L} is not a single token for {MODEL}")
        ids.append(sorted(cand))
    return ids


def chat_input(tok, text):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(text)}]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:                                   # templates without a system role
        msgs = [{"role": "user", "content": SYSTEM + "\n\n" + prompt(text)}]
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return s


def score(tok, model, texts, lids):
    import torch
    res = []
    for t in texts:
        enc = tok(chat_input(tok, t), return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            logits = model(**enc).logits[0, -1].float()
        lg = torch.stack([logits[i].max() for i in [torch.tensor(x, device=logits.device) for x in lids]])
        res.append((torch.softmax(lg, 0).cpu().numpy(), int(enc["input_ids"].shape[1])))
    return res


def run(limit=None):
    odir().mkdir(parents=True, exist_ok=True)
    sp = odir("sample.parquet")
    if not sp.exists():
        build_sample().to_parquet(sp, index=False)
    s = pd.read_parquet(sp)
    if limit:
        s = s.groupby(["corpus", "set"]).head(limit)
    pp = odir("preds.parquet")
    done = pd.read_parquet(pp) if pp.exists() else pd.DataFrame()
    key = lambda d: d.corpus + "|" + d.set + "|" + d.id
    todo = s[~key(s).isin(set(key(done)))] if len(done) else s
    print(f"{MODEL}: {len(todo)} of {len(s)} articles to score")
    if len(todo) == 0:
        return
    tok, model = load_model()
    lids = letter_ids(tok)
    try:
        from huggingface_hub import model_info
        rev = model_info(MODEL).sha
    except Exception:
        rev = None
    info = {"model": MODEL, "revision": rev, "4bit": os.environ.get("XP_LLM_4BIT", "1") == "1",
            "letters": LETTERS, "categories": C.CATEGORIES, "per_cat": PER_CAT, "seed": SEED,
            "chars": CHARS, "system": SYSTEM, "prompt_example": prompt("<ARTICLE>")}
    odir("run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    t0, buf = time.time(), []
    for i in range(0, len(todo), 50):
        b = todo.iloc[i:i + 50]
        for (prob, ntok), r in zip(score(tok, model, b.text.tolist(), lids), b.itertuples()):
            buf.append({"corpus": r.corpus, "set": r.set, "id": r.id, "gold": r.gold, "extra": r.extra,
                        "pred": int(prob.argmax()), "n_tokens": ntok, **{f"p{k}": float(prob[k]) for k in range(6)}})
        allp = pd.concat([done, pd.DataFrame(buf)], ignore_index=True)
        allp.to_parquet(pp, index=False)
        n = len(buf)
        acc = (allp.gold == allp.pred).mean() * 100
        print(f"  {n}/{len(todo)}  {(time.time() - t0) / n:.2f} s/article  running accuracy {acc:.1f}%", flush=True)


# --------------------------------------------------------------- analysis
def macro_f1(y, p, k=6):
    f = []
    for c in range(k):
        tp = ((y == c) & (p == c)).sum(); fp = ((y != c) & (p == c)).sum(); fn = ((y == c) & (p != c)).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return 100 * float(np.mean(f))


def boot_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [macro_f1(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(v, [2.5, 97.5])


def finetuned_votes(ids):
    """Majority predictions of the fine-tuned main runs (draw 0) for the given SANAD article ids:
    in-source (models trained on the article's own portal) and cross-source (trained on another)."""
    from s04_analyze import load_runs, main_runs, preds
    runs, _ = load_runs()
    runs = runs[~runs.tier.isin([5, 6])] if "tier" in runs else runs
    mr = main_runs(runs)
    mr = mr[mr.draw == 0]
    ins, crs = [], []
    for r in mr.itertuples():
        P = preds(r.run_id)
        P = P[P.article_id.isin(ids)]
        ins.append(P[P.eval_set == "test"][["article_id", "pred"]].assign(model=r.model))
        crs.append(P[P.eval_set == "cross"][["article_id", "pred"]].assign(model=r.model))
    maj = lambda L: pd.concat(L).groupby("article_id").pred.agg(lambda s: s.value_counts().idxmax())
    per_model = lambda L: pd.concat(L).groupby(["model", "article_id"]).pred.agg(lambda s: s.value_counts().idxmax())
    return maj(ins), maj(crs), per_model(ins), per_model(crs)


def analyze():
    A = lambda f: odir("analysis", f)
    odir("analysis").mkdir(parents=True, exist_ok=True)
    P = pd.read_parquet(odir("preds.parquet"))
    cats = C.CATEGORIES

    # 1. LLM vs portal labels, per set
    rows = []
    for (cp, st), g in P[P.corpus != "ANNOT"].groupby(["corpus", "set"]):
        y, p = g.gold.to_numpy(), g.pred.to_numpy()
        lo, hi = boot_ci(y, p)
        rows.append({"corpus": cp, "set": st, "n": len(g), "macro_f1": round(macro_f1(y, p), 2),
                     "ci_low": round(lo, 2), "ci_high": round(hi, 2), "accuracy": round(100 * (y == p).mean(), 2)})
        conf = pd.crosstab(pd.Categorical(g.gold.map(dict(enumerate(cats))), cats),
                           pd.Categorical(g.pred.map(dict(enumerate(cats))), cats), dropna=False)
        conf.to_csv(A(f"confusion_{st}.csv"))
    T = pd.DataFrame(rows)

    # 2. fine-tuned models on the SAME SANAD articles
    S = P[P.corpus == "SANAD"].copy()
    ins, crs, insm, crsm = finetuned_votes(set(S.id))
    S["ft_in"], S["ft_cross"] = S.id.map(ins), S.id.map(crs)
    extra = []
    for st, g in S.groupby("set"):
        g = g.dropna(subset=["ft_in", "ft_cross"])
        y = g.gold.to_numpy()
        e = {"set": st, "n_matched": len(g),
             "ft_in_majority_f1": round(macro_f1(y, g.ft_in.astype(int).to_numpy()), 2),
             "ft_cross_majority_f1": round(macro_f1(y, g.ft_cross.astype(int).to_numpy()), 2)}
        for m in C.MODEL_LABELS:
            for nm, src in (("in", insm), ("cross", crsm)):
                if m in src.index.get_level_values(0):
                    v = src.loc[m].reindex(g.id)
                    ok = v.notna().to_numpy()
                    e[f"{m}_{nm}_f1"] = round(macro_f1(y[ok], v.dropna().astype(int).to_numpy()), 2)
        # agreement of LLM errors with fine-tuned cross-source errors
        err_llm = g[g.pred != g.gold]
        err_x = g[g.ft_cross != g.gold]
        e["llm_errors"] = len(err_llm)
        e["cross_errors"] = len(err_x)
        e["llm_err_same_as_cross_pred_pct"] = round(100 * (err_llm.pred == err_llm.ft_cross).mean(), 1) if len(err_llm) else np.nan
        e["cross_err_llm_agrees_with_cross_pct"] = round(100 * (err_x.pred == err_x.ft_cross).mean(), 1) if len(err_x) else np.nan
        e["cross_err_llm_agrees_with_label_pct"] = round(100 * (err_x.pred == err_x.gold).mean(), 1) if len(err_x) else np.nan
        extra.append(e)
    T = T.merge(pd.DataFrame(extra), on="set", how="left")
    T.to_csv(A("llm_vs_labels.csv"), index=False)
    print(T.to_string())

    # 3. most frequent LLM confusions per set
    E = P[(P.corpus != "ANNOT") & (P.pred != P.gold)].copy()
    E["pair"] = E.gold.map(dict(enumerate(cats))) + " -> " + E.pred.map(dict(enumerate(cats)))
    (E.groupby(["set", "pair"]).size().rename("n").reset_index()
     .sort_values(["set", "n"], ascending=[True, False]).groupby("set").head(5)
     .to_csv(A("top_confusions.csv"), index=False))

    # 4. ANAD by origin site
    N = P[P.corpus == "ANAD"]
    if len(N):
        (N.assign(ok=N.gold == N.pred).groupby(["set", "extra"]).ok.agg(["size", "mean"])
         .rename(columns={"size": "n", "mean": "accuracy"}).assign(accuracy=lambda d: (100 * d.accuracy).round(2))
         .to_csv(A("anad_by_site.csv")))

    # 5. annotation items: LLM predictions (agreement with the annotators: see annotation/)
    P[P.corpus == "ANNOT"][["id", "set", "gold", "pred"] + [f"p{k}" for k in range(6)]] \
        .rename(columns={"id": "item_id", "set": "portal"}).to_csv(A("annotation_items_llm.csv"), index=False)
    print("written to", odir("analysis"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--limit", type=int, help="score only the first N articles of each set (smoke test)")
    a = ap.parse_args()
    analyze() if a.analyze else run(a.limit)
