"""Step 1 - read SANAD, filter, de-duplicate, cluster near-duplicate stories.

Outputs (xp_out/corpus/):
  corpus.parquet          every article that survives filtering (+ story cluster ids)
  exclusions.csv          every removed file, the stage and reason
  counts_by_stage.csv     raw -> empty -> short -> within-portal dup -> cross-portal dup
  near_dup_clusters.csv   clusters that contain more than one article
  boilerplate_lines.json  lines repeated in >= N articles per portal (for 'deboiler')
  boilerplate_top.csv     the most frequent boilerplate lines, for inspection

Usage:  python s01_build_corpus.py
"""
import hashlib
import json
import re
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from datasketch import LeanMinHash, MinHash, MinHashLSH

import config as C
from common import normalize, flat, text_hash, out


def _match(part: str, aliases: dict):
    key = re.sub(r"[^a-z]", "", part.lower())
    return aliases[key] if key in aliases else "MISSING"


def read_sanad():
    rows, skipped = [], Counter()
    files = sorted(C.SANAD_DIR.rglob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files under {C.SANAD_DIR}. Set SANAD_DIR to the unzipped SANAD folder.")
    for f in files:
        rel = f.relative_to(C.SANAD_DIR).as_posix()
        if "subset" in rel.lower():
            skipped["SANAD_SUBSET file (ignored)"] += 1
            continue
        parts = rel.split("/")[:-1]
        portal = next((_match(p, C.PORTAL_ALIASES) for p in parts if _match(p, C.PORTAL_ALIASES) != "MISSING"), None)
        # category: a folder name, or else the file-name prefix (e.g. "Finance_123.txt")
        parts = parts + [re.sub(r"[\d_\-\s]+$", "", f.stem)]
        cat = next((_match(p, C.CAT_ALIASES) for p in parts if _match(p, C.CAT_ALIASES) != "MISSING"), "MISSING")
        if portal is None or cat == "MISSING":
            skipped["portal/category not recognised"] += 1
            continue
        if cat is None:
            skipped["religion (not shared by all portals)"] += 1
            continue
        raw = f.read_text(encoding="utf-8", errors="replace")
        aid = f"{portal[:3].upper()}-{hashlib.md5(rel.encode()).hexdigest()[:10]}"
        rows.append((aid, portal, cat, rel, raw))
    print("skipped:", dict(skipped))
    return pd.DataFrame(rows, columns=["article_id", "portal", "category", "relpath", "raw"])


def main():
    t0 = time.time()
    df = read_sanad()
    print(f"read {len(df):,} files in {time.time()-t0:.0f}s")
    df["text"] = df.raw.map(normalize)
    df["n_chars"] = df.text.str.len()
    df["hash"] = df.text.map(text_hash)
    df = df.drop(columns="raw").sort_values(["portal", "relpath"]).reset_index(drop=True)

    excl, counts = [], {}

    def count(stage, d):
        counts[stage] = d.groupby(["portal", "category"]).size()

    count("0_raw", df)
    # 1-2: empty and short
    for reason, mask in [("empty", df.n_chars == 0), ("short_lt_%d_chars" % C.MIN_CHARS, (df.n_chars > 0) & (df.n_chars < C.MIN_CHARS))]:
        e = df[mask].assign(stage=1 if reason == "empty" else 2, reason=reason, dup_of="")
        excl.append(e); df = df[~mask]
        count(f"{1 if reason == 'empty' else 2}_{reason}", df)

    # 3: exact duplicates inside a portal (same normalized text)
    drop_idx = []
    for (portal, h), g in df.groupby(["portal", "hash"]):
        if len(g) < 2:
            continue
        if g.category.nunique() > 1:      # same text, different section label -> remove every copy
            excl.append(g.assign(stage=3, reason="dup_within_portal_conflicting_labels", dup_of=""))
            drop_idx += list(g.index)
        else:                              # keep the first file (sorted path), drop the copies
            keep = g.index[0]
            excl.append(g.iloc[1:].assign(stage=3, reason="dup_within_portal_same_label", dup_of=df.at[keep, "article_id"]))
            drop_idx += list(g.index[1:])
    df = df.drop(index=drop_idx)
    count("3_within_portal_dups", df)

    # 4: exact duplicates ACROSS portals -> every copy removed from the pool,
    #    so every target set later has exactly 12,000 articles.
    multi = df.groupby("hash").portal.nunique()
    xh = set(multi[multi > 1].index)
    m = df.hash.isin(xh)
    xd = df[m].copy()
    lab_agree = xd.groupby("hash").category.nunique().eq(1)
    xd["reason"] = np.where(xd.hash.map(lab_agree), "dup_cross_portal_same_label", "dup_cross_portal_conflicting_labels")
    excl.append(xd.assign(stage=4, dup_of=""))
    df = df[~m]
    count("4_cross_portal_dups", df)
    print(f"cross-portal exact duplicate groups: {len(xh)}")

    # 5: near-duplicate story clusters (MinHash LSH, word 5-gram shingles)
    t1 = time.time()
    df = df.reset_index(drop=True)
    lsh = MinHashLSH(threshold=C.NEARDUP_JACCARD, num_perm=C.MINHASH_PERM)
    sigs = []
    for i, t in enumerate(df.text):
        w = flat(t).split()[: C.MAX_WORDS_SHINGLE]
        sh = {" ".join(w[j:j + C.SHINGLE]).encode("utf-8") for j in range(max(1, len(w) - C.SHINGLE + 1))}
        mh = MinHash(num_perm=C.MINHASH_PERM, seed=1)
        mh.update_batch(list(sh))
        mh = LeanMinHash(mh)
        sigs.append(mh)
        lsh.insert(str(i), mh)
        if i and i % 20000 == 0:
            print(f"  minhash {i:,}/{len(df):,}  {time.time()-t1:.0f}s")
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for i, mh in enumerate(sigs):
        for j in map(int, lsh.query(mh)):
            if j > i and sigs[i].jaccard(sigs[j]) >= C.NEARDUP_JACCARD:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = [find(i) for i in range(len(df))]
    df["cluster_id"] = [f"S{r:07d}" for r in roots]
    df["cluster_size"] = df.groupby("cluster_id").article_id.transform("size")
    cp = df.groupby("cluster_id").portal.agg(lambda s: "|".join(sorted(set(s))))
    df["cluster_portals"] = df.cluster_id.map(cp)
    df["cross_neardup"] = df.cluster_portals.str.contains(r"\|")
    print(f"near-dup clustering {time.time()-t1:.0f}s; clusters>1: {(df.cluster_size>1).sum():,} articles; "
          f"cross-portal near-dup articles: {df.cross_neardup.sum():,}")
    big = df[df.cluster_size > 1][["cluster_id", "article_id", "portal", "category", "relpath", "n_chars"]]
    big.sort_values(["cluster_id", "portal"]).to_csv(out("corpus", "near_dup_clusters.csv"), index=False)

    # 6: boilerplate lines per portal
    boiler, top = {}, []
    for portal, g in df.groupby("portal"):
        c = Counter()
        for t in g.text:
            c.update({ln for ln in t.split("\n") if len(ln) >= 3})
        lines = {ln: n for ln, n in c.items() if n >= C.BOILERPLATE_MIN_DOCS}
        boiler[portal] = sorted(lines)
        top += [(portal, n, ln[:200]) for ln, n in sorted(lines.items(), key=lambda x: -x[1])[:40]]
        print(f"  {portal}: {len(lines)} boilerplate lines")
    out("corpus", "boilerplate_lines.json").write_text(json.dumps(boiler, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(top, columns=["portal", "n_articles", "line"]).to_csv(out("corpus", "boilerplate_top.csv"), index=False)

    # save
    exc = pd.concat(excl, ignore_index=True)[["article_id", "portal", "category", "relpath", "hash", "stage", "reason", "dup_of"]]
    exc.to_csv(out("corpus", "exclusions.csv"), index=False)
    ct = pd.DataFrame(counts).fillna(0).astype(int)
    ct.to_csv(out("corpus", "counts_by_stage.csv"))
    df.to_parquet(out("corpus", "corpus.parquet"), index=False)
    meta = {"release": C.SANAD_RELEASE, "n_articles": len(df), "n_excluded": len(exc),
            "excluded_by_reason": exc.reason.value_counts().to_dict(),
            "cross_portal_exact_dup_groups": len(xh),
            "near_dup_threshold": C.NEARDUP_JACCARD, "shingle": C.SHINGLE, "num_perm": C.MINHASH_PERM,
            "seconds": round(time.time() - t0)}
    out("corpus", "corpus_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(ct)


if __name__ == "__main__":
    main()
