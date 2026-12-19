"""Step 3 - the experiment plan and a resume-safe job runner.

Tiers (run them in order; each can be stopped and restarted any time,
finished runs are skipped):

  0  selection  draw 0, seed 42, full condition, 256 tokens:
                encoders x {1e-5, 2e-5, 5e-5};  SVM x C grid.
                -> selection.json (best value per model and source portal on
                   source-VALIDATION macro-F1; ties -> smaller value).
  1  main       every model x source x draw {0,1,2} x seed {42,123}
                + SVM on exactly the segment each encoder reads at 256 tokens
  2  length     encoders at 512 tokens, draw 0, both seeds
                + SVM on the 512-token segments
  3  masking    outlet / allnames / random / deboiler for SVM, AraBERT, MARBERTv2
  4  masking    the same for AraModernBERT
  5  two portals -> third (equal training size)
  6  external   draw 0, seeds 42 and 123, every model and source portal, also scored on the
                second corpus (ANAD: AlArabiya-2021 and ten held-out publishers).  Needs
                xp_out/external/external.parquet (s02b_build_external.py).  Same settings as
                tier 1; separate run ids ("__ext") so tier 1 is untouched.

Examples
  python s03_run.py --list                 # plan + what is done + rough GPU time
  python s03_run.py --tier 0
  python s03_run.py --tier 1 --model svm   # CPU-only part
  python s03_run.py --tier 1 --max-hours 8 # stop cleanly before a Colab limit
"""
import argparse
import json
import time

import config as C
from common import out

ENC = list(C.ENCODERS)
P0 = dict(draw=0, seed=42, cond="none")


def J(tier, model, source, draw, seed, cond, maxlen, hp, seg=None, tag=None):
    return dict(tier=tier, model=model, source=source, draw=draw, seed=seed, cond=cond,
                maxlen=maxlen, hp=hp, seg=seg, tag=tag)


def plan():
    jobs = []
    for s in C.PORTALS:
        for m in ENC:
            jobs += [J(0, m, s, 0, 42, "none", C.MAIN_MAXLEN, lr) for lr in C.LR_GRID]
        jobs += [J(0, "svm", s, 0, 42, "none", 0, c) for c in C.C_GRID]
    for s in C.PORTALS:
        for d in C.DRAWS:
            for m in ENC:
                jobs += [J(1, m, s, d, sd, "none", C.MAIN_MAXLEN, "sel") for sd in C.TRAIN_SEEDS]
            jobs.append(J(1, "svm", s, d, 42, "none", 0, "sel"))
            jobs += [J(1, "svm", s, d, 42, "none", 0, "sel", f"{m}@{C.MAIN_MAXLEN}") for m in ENC]
    for s in C.PORTALS:
        for m in ENC:
            jobs += [J(2, m, s, 0, sd, "none", C.LONG_MAXLEN, "sel") for sd in C.TRAIN_SEEDS]
            jobs.append(J(2, "svm", s, 0, 42, "none", 0, "sel", f"{m}@{C.LONG_MAXLEN}"))
    for cond in ["outlet", "allnames", "random", "deboiler"]:
        for s in C.PORTALS:
            jobs.append(J(3, "svm", s, 0, 42, cond, 0, "sel"))
            for m in ["arabert", "marbert"]:
                jobs += [J(3, m, s, 0, sd, cond, C.MAIN_MAXLEN, "sel") for sd in C.TRAIN_SEEDS]
            jobs += [J(4, "aramodernbert", s, 0, sd, cond, C.MAIN_MAXLEN, "sel") for sd in C.TRAIN_SEEDS]
    # tier 5: train on two portals (equal total size), test on the third
    for s in C.MULTI_SOURCES:
        jobs += [J(5, "svm", s, 0, 42, "none", 0, c) for c in C.C_GRID]        # SVM grid on the joint source validation (CPU)
        for m in C.MULTI_ENCODERS:
            jobs += [J(5, m, s, 0, sd, "none", C.MAIN_MAXLEN, "sel") for sd in C.TRAIN_SEEDS]
        jobs.append(J(5, "svm", s, 0, 42, "none", 0, "sel"))
        jobs += [J(5, "svm", s, 0, 42, "none", 0, "sel", f"{m}@{C.MAIN_MAXLEN}") for m in C.MULTI_ENCODERS]
    # tier 6: the main configuration on draw 0, re-trained so that it is also scored on ANAD
    for s in C.PORTALS:
        jobs.append(J(6, "svm", s, 0, 42, "none", 0, "sel", tag="ext"))
        for m in ENC:
            jobs += [J(6, m, s, 0, sd, "none", C.MAIN_MAXLEN, "sel", tag="ext") for sd in C.TRAIN_SEEDS]
    return jobs


def run_id(j):
    hp = f"C{j['hp']:g}" if j["model"] == "svm" else f"lr{j['hp']:g}"
    L = "full" if j["model"] == "svm" and not j["seg"] else f"L{j['maxlen']}"
    seg = f"__seg-{j['seg'].replace('@', '-')}" if j["seg"] else ""
    tag = f"__{j['tag']}" if j.get("tag") else ""
    return f"{j['model']}__{j['source']}__d{j['draw']}__s{j['seed']}__{j['cond']}__{L}__{hp}{seg}{tag}"


def done(rid):
    return out("runs", "meta", f"{rid}.json").exists()


def make_selection():
    sel = {}
    for j in [j for j in plan() if j["tier"] == 0]:
        rid = run_id(j)
        if not done(rid):
            raise SystemExit(f"Tier 0 not finished ({rid} missing): run --tier 0 first")
        v = json.loads(out("runs", "meta", f"{rid}.json").read_text())["val_macro_f1"]
        cur = sel.setdefault(j["model"], {}).get(j["source"])
        # higher validation macro-F1 wins; on a tie the SMALLER value (C or lr) wins
        if cur is None or v > cur["val_macro_f1"] or (v == cur["val_macro_f1"] and j["hp"] < cur["value"]):
            sel[j["model"]][j["source"]] = {"value": j["hp"], "val_macro_f1": v, "run_id": rid}
    out("runs", "selection.json").write_text(json.dumps(sel, indent=2))
    return sel


def multi_value(j, sel):
    """Selected value for a two-portal job (tier 5).
    SVM: best C on the joint source validation among the tier-5 grid runs (ties -> smaller C).
    Encoders: the smaller of the two single-portal selected learning rates (no new grid)."""
    if j["model"] == "svm":
        best = None
        for c in C.C_GRID:
            rid = run_id(J(5, "svm", j["source"], 0, 42, "none", 0, c))
            if not done(rid):
                return None
            v = json.loads(out("runs", "meta", f"{rid}.json").read_text())["val_macro_f1"]
            if best is None or v > best[0] or (v == best[0] and c < best[1]):
                best = (v, c)
        return best[1]
    return min(sel[j["model"]][p]["value"] for p in j["source"].split("+"))


def resolve(j, sel):
    if j["hp"] == "sel":
        if "+" in j["source"]:
            v = multi_value(j, sel)
            return None if v is None else dict(j, hp=v)
        j = dict(j, hp=sel[j["model"]][j["source"]]["value"])
    return j


EST_MIN = {"svm": 3, 256: 9, 512: 22}      # rough minutes per job on one T4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, nargs="*", default=None)
    ap.add_argument("--model", nargs="*")
    ap.add_argument("--source", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--max-hours", type=float, default=1e9)
    a = ap.parse_args()

    jobs = plan()
    if a.tier is not None:
        jobs = [j for j in jobs if j["tier"] in a.tier]
    if a.model:
        jobs = [j for j in jobs if j["model"] in a.model]
    if a.source:
        jobs = [j for j in jobs if j["source"] in a.source]
    if any(j["tier"] == 6 for j in jobs) and not a.list and not out("external", "external.parquet").exists():
        raise SystemExit("Tier 6 needs xp_out/external/external.parquet: run s02b_build_external.py first.")
    sel_p = out("runs", "selection.json")

    def load_sel():
        if sel_p.exists():
            return json.loads(sel_p.read_text())
        try:
            return make_selection()
        except SystemExit:
            return None

    def resolved(js, sel):
        """resolve 'sel', de-duplicate (main draw-0/seed-42 runs = selected grid runs)"""
        seen, todo = set(), []
        for j in js:
            if j["hp"] == "sel":
                if sel is None:
                    continue
                j = resolve(j, sel)
                if j is None:          # tier-5 SVM grid not finished yet
                    continue
            rid = run_id(j)
            if rid not in seen:
                seen.add(rid); todo.append((rid, j))
        return todo

    fixed = [j for j in jobs if j["hp"] != "sel"]
    selj = [j for j in jobs if j["hp"] == "sel"]

    if a.list:
        from collections import Counter
        sel = load_sel()
        items = [(rid, j, done(rid)) for rid, j in resolved(fixed, None) + resolved(selj, sel)]
        if sel is None:      # not yet resolvable: count them as to-do
            items += [("?", j, False) for j in selj]
        c, mins = Counter(), Counter()
        for rid, j, d in items:
            c[(j["tier"], d)] += 1
            if not d:
                mins[j["tier"]] += EST_MIN["svm"] if j["model"] == "svm" else EST_MIN[256 if j["maxlen"] <= 256 else 512]
        for t in sorted({k[0] for k in c}):
            print(f"tier {t}: done {c[(t, True)]:3d}  todo {c[(t, False)]:3d}  ~{mins[t]/60:.1f} GPU-h left (T4 estimate)")
        return

    t_start = time.time()
    from models import run_encoder, run_svm

    def run_all(todo):
        for i, (rid, j) in enumerate(todo):
            if done(rid):
                continue
            if (time.time() - t_start) / 3600 > a.max_hours:
                print("time budget reached - stopping cleanly; run the same command again to continue")
                return False
            print(f"[{i+1}/{len(todo)}] {rid}", flush=True)
            meta = (run_svm if j["model"] == "svm" else run_encoder)(j, rid)
            print(f"    done in {meta['seconds']}s  val {meta['val_macro_f1']:.4f}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in meta["macro_f1"].items()), flush=True)
        return True

    ok = run_all(resolved(fixed, None))          # tier 0 (grids) first
    if ok and selj:
        sel = load_sel()
        if sel is None:
            raise SystemExit("Tier 0 is not finished: run  python s03_run.py --tier 0  first")
        print("selected values:", {m: {s: v["value"] for s, v in d.items()} for m, d in sel.items()})
        run_all(resolved(selj, sel))
    elif ok and any(j["tier"] == 0 for j in jobs) and not sel_p.exists():
        sel = load_sel()
        if sel:
            print(json.dumps(sel, indent=2))

if __name__ == "__main__":
    main()
