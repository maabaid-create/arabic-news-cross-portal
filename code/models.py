"""Training and prediction for one job (SVM or fine-tuned encoder).

Every job trains on ONE source portal (its training split only), selects
nothing itself unless it is a grid job, and writes per-article predictions
for: source validation, source test (in-source), all 12,000 sampled
articles of each other portal (cross-source) and, if present, the external
corpus.  Vocabulary, IDF weights, tokenizer, and model selection only ever
see the source portal's training / validation data.
"""
import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config as C
from common import apply_condition, env_info, flat, load_boilerplate, load_draw, out, set_seed

K = len(C.CATEGORIES)


def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", labels=list(range(K))))


# --------------------------------------------------------------- data
@lru_cache(maxsize=2)
def job_data(draw: int, source: str, cond: str):
    """Texts (after the condition) for every evaluation set of one job."""
    d = load_draw(draw)
    boiler = load_boilerplate()
    d["x"] = [flat(apply_condition(t, cond, a, boiler.get(p))) for t, a, p in zip(d.text, d.article_id, d.portal)]
    srcs = source.split("+")          # "A+B" = multi-source job (tier 5)

    def part(split):
        g = d[d.portal.isin(srcs) & (d.split == split)]
        if len(srcs) == 1 or split == "test":
            return g
        # equal training size: a stratified 1/len(srcs) share of each source portal
        return pd.concat([h.groupby("label").sample(frac=1 / len(srcs), random_state=C.DRAW_SEED[draw])
                          for _, h in g.groupby("portal")])
    sets = {
        "train": part("train"),
        "val": part("val"),
        "test": part("test"),
        "cross": d[~d.portal.isin(srcs)],
    }
    ext_p = out("external", "external.parquet")
    if ext_p.exists():
        e = pd.read_parquet(ext_p)
        e["portal"] = "EXT:" + e.site
        # external texts: outlet masks target SANAD outlet names only, deboiler uses no list
        e["x"] = [flat(apply_condition(t, cond if cond != "deboiler" else "none", a)) for t, a in zip(e.text, e.article_id)]
        sets["external"] = e
    return {k: v[["article_id", "portal", "label", "x"]].reset_index(drop=True) for k, v in sets.items()}


def revisions():
    p = out("env", "revisions.json")
    return json.loads(p.read_text()) if p.exists() else {}


@lru_cache(maxsize=4)
def get_tokenizer(model_key: str):
    from transformers import AutoTokenizer
    rev = revisions().get(model_key, {}).get("revision")
    return AutoTokenizer.from_pretrained(C.ENCODERS[model_key]["hf"], revision=rev)


def segment(texts, model_key: str, maxlen: int):
    """Head of each text that a given encoder actually reads at maxlen (used to give the SVM exactly the same article segment)."""
    tok = get_tokenizer(model_key)
    enc = tok(list(texts), truncation=True, max_length=maxlen, return_offsets_mapping=True)
    outs = []
    for t, offs in zip(texts, enc["offset_mapping"]):
        ends = [e for s, e in offs if e > 0]
        outs.append(t[: max(ends)] if ends else "")
    return outs


def n_tokens(texts, model_key: str):
    tok = get_tokenizer(model_key)
    return np.array([len(x) for x in tok(list(texts), truncation=False)["input_ids"]], dtype=np.int32)


def save_run(rid: str, preds: list, meta: dict):
    pd.concat(preds, ignore_index=True).to_parquet(out("runs", "preds", f"{rid}.parquet"), index=False)
    meta["environment"] = env_info()
    out("runs", "meta", f"{rid}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def _pred_frame(df, set_name, scores, ntok):
    f = pd.DataFrame({"article_id": df.article_id.values, "eval_set": set_name,
                      "eval_portal": df.portal.values, "gold": df.label.values.astype(np.int8),
                      "pred": scores.argmax(1).astype(np.int8), "n_tokens": ntok})
    for k in range(K):
        f[f"s{k}"] = scores[:, k].astype(np.float16)
    return f


# ---------------------------------------------------------------- SVM
@lru_cache(maxsize=1)
def _svm_features(draw, source, cond, seg):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    sets = job_data(draw, source, cond)
    ntok = {}
    texts = {}
    for name, df in sets.items():
        x = df.x.tolist()
        if seg:
            mk, L = seg.split("@")
            ntok[name] = n_tokens(x, mk)
            x = segment(x, mk, int(L))
        else:
            ntok[name] = np.full(len(x), -1, dtype=np.int32)
        texts[name] = x
    F = C.SVM_FEATURES
    vec = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=F["word_ngram"], max_features=F["max_features"],
                                 token_pattern=r"(?u)\b\w+\b", sublinear_tf=F["sublinear_tf"], dtype=np.float32)),
        ("char", TfidfVectorizer(analyzer=F["char_analyzer"], ngram_range=F["char_ngram"],
                                 max_features=F["max_features"], sublinear_tf=F["sublinear_tf"], dtype=np.float32)),
    ])
    Xtr = vec.fit_transform(texts["train"])                       # vocabulary + IDF: source TRAIN split only
    X = {k: (Xtr if k == "train" else vec.transform(v)) for k, v in texts.items()}
    return X, ntok, {k: v.shape[0] for k, v in X.items()}


def run_svm(job: dict, rid: str):
    from sklearn.svm import LinearSVC
    t0 = time.time()
    sets = job_data(job["draw"], job["source"], job["cond"])
    X, ntok, _ = _svm_features(job["draw"], job["source"], job["cond"], job.get("seg"))
    clf = LinearSVC(C=job["hp"], random_state=job["seed"], max_iter=20000)
    clf.fit(X["train"], sets["train"].label.values)
    preds, scores = [], {}
    for name in [s for s in sets if s != "train"]:
        sc = clf.decision_function(X[name])
        preds.append(_pred_frame(sets[name], name, sc, ntok[name]))
        scores[name] = macro_f1(sets[name].label.values, sc.argmax(1))
    meta = {"job": job, "run_id": rid, "val_macro_f1": scores["val"], "macro_f1": scores,
            "estimator": f"LinearSVC(C={job['hp']}, loss=squared_hinge, max_iter=20000), no calibration",
            "features": C.SVM_FEATURES, "segment": job.get("seg"), "seconds": round(time.time() - t0, 1)}
    save_run(rid, preds, meta)
    return meta


# ------------------------------------------------------------ encoders
def run_encoder(job: dict, rid: str):
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoConfig, AutoModelForSequenceClassification, DataCollatorWithPadding,
                              get_linear_schedule_with_warmup)
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    t0 = time.time()
    mk, L = job["model"], job["maxlen"]
    sets = job_data(job["draw"], job["source"], job["cond"])
    rev = revisions().get(mk, {}).get("revision")
    tok = get_tokenizer(mk)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = dev == "cuda"

    def prep(df):
        x = [t.replace(C.MASK_PLACEHOLDER, tok.mask_token) for t in df.x]
        enc = tok(x, truncation=True, max_length=L)
        return enc, n_tokens(x, mk)

    encs = {k: prep(v) for k, v in sets.items()}

    set_seed(job["seed"])
    cfg = AutoConfig.from_pretrained(C.ENCODERS[mk]["hf"], revision=rev, num_labels=K,
                                     id2label=dict(enumerate(C.CATEGORIES)),
                                     label2id={c: i for i, c in enumerate(C.CATEGORIES)})
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False            # ModernBERT: no torch.compile on Colab/Kaggle
    model = AutoModelForSequenceClassification.from_pretrained(C.ENCODERS[mk]["hf"], revision=rev, config=cfg).to(dev)
    collate = DataCollatorWithPadding(tok)

    def rows(enc, labels=None):
        r = [{"input_ids": ids, "attention_mask": am} for ids, am in zip(enc["input_ids"], enc["attention_mask"])]
        if labels is not None:
            for d, y in zip(r, labels):
                d["labels"] = int(y)
        return r

    bs = C.EFFECTIVE_BATCH if L <= 256 else C.EFFECTIVE_BATCH // 2
    accum = C.EFFECTIVE_BATCH // bs
    g = torch.Generator().manual_seed(job["seed"])
    train_rows = rows(encs["train"][0], sets["train"].label.values)
    dl = DataLoader(train_rows, batch_size=bs, shuffle=True, collate_fn=collate, generator=g)
    steps = (len(dl) // accum) * C.EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=job["hp"], weight_decay=C.WEIGHT_DECAY)
    sch = get_linear_schedule_with_warmup(opt, int(C.WARMUP * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    @torch.no_grad()
    def predict(enc):
        model.eval()
        lens = np.array([len(x) for x in enc["input_ids"]])
        order = np.argsort(lens)
        r = rows(enc)
        out_logits = np.zeros((len(r), K), dtype=np.float32)
        eb = C.EVAL_BATCH if L <= 256 else C.EVAL_BATCH // 2
        for i in range(0, len(order), eb):
            idx = order[i:i + eb]
            batch = {k: v.to(dev) for k, v in collate([r[j] for j in idx]).items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                lg = model(**batch).logits
            out_logits[idx] = lg.float().cpu().numpy()
        model.train()
        return out_logits

    log, best, best_state, best_epoch = [], -1.0, None, None
    model.train()
    for ep in range(1, C.EPOCHS + 1):
        tot, n = 0.0, 0
        for step, batch in enumerate(dl):
            batch = {k: v.to(dev) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
            tot += loss.item() * accum; n += 1
        vf1 = macro_f1(sets["val"].label.values, predict(encs["val"][0]).argmax(1))
        log.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_macro_f1": vf1})
        print(f"    epoch {ep}: loss {tot/max(n,1):.4f}  val macro-F1 {vf1:.4f}", flush=True)
        if vf1 > best:                         # strict: ties keep the EARLIER epoch
            best, best_epoch = vf1, ep
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    preds, scores = [], {}
    for name, df in sets.items():
        if name == "train":
            continue
        lg = predict(encs[name][0])
        prob = torch.softmax(torch.from_numpy(lg), -1).numpy()
        preds.append(_pred_frame(df, name, prob, encs[name][1]))
        scores[name] = macro_f1(df.label.values, lg.argmax(1))
    mask_ids = tok(C.MASK_PLACEHOLDER.replace(C.MASK_PLACEHOLDER, tok.mask_token), add_special_tokens=False)["input_ids"]
    meta = {"job": job, "run_id": rid, "hf": C.ENCODERS[mk]["hf"], "revision_requested": rev,
            "revision_resolved": getattr(model.config, "_commit_hash", None),
            "tokenizer": type(tok).__name__, "vocab_size": tok.vocab_size,
            "mask_placeholder_becomes": {"string": tok.mask_token, "ids": mask_ids,
                                         "pieces": tok.convert_ids_to_tokens(mask_ids)},
            "batch": bs, "grad_accum": accum, "epochs": C.EPOCHS, "lr": job["hp"], "warmup": C.WARMUP,
            "weight_decay": C.WEIGHT_DECAY, "fp16": use_amp, "best_epoch": best_epoch,
            "selection_rule": "epoch with highest source-validation macro-F1; ties -> earlier epoch",
            "val_macro_f1": best, "epoch_log": log, "macro_f1": scores, "seconds": round(time.time() - t0, 1)}
    save_run(rid, preds, meta)
    del model, best_state
    if dev == "cuda":
        torch.cuda.empty_cache()
    return meta
