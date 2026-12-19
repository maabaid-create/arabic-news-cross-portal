"""Step 2b - second corpus (ANAD) for held-out-publisher tests (Reviewer 2, comment 2.3).

ANAD (Altamimi & Alayba 2023, Data in Brief 50:109460; github.com/alaybaa/ANAD-Arabic-News-Article-Dataset)
holds 500,725 MSA articles collected in 2021 from 12 sites, one .txt per article in <site>/<Category>/.
Its categories Art, Economy, Health, Politics, Sport and Technology are mapped onto our six; Car,
Entertainment, Local and Tourism are ignored.  Two balanced test sets (6 x 1,000 articles) are built:

  AlArabiya-2021   alarabiya.net in ANAD: the SANAD publisher AlArabiya, about three years later
  ANAD-other       the ten other sites (held-out publishers); each category is spread as evenly
                   as possible over the sites that have it

Articles whose normalized text equals a SANAD article (MD5) and duplicates inside ANAD are removed
before sampling.  Input: either the cloned ANAD folder (EXTERNAL_DIR) or the prebuilt
xp_out/external/anad_candidates.parquet (made with --prepare on any machine that has ANAD).

Output: xp_out/external/external.parquet, external_counts.csv, external_manifest.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from common import label_ids, normalize, out, text_hash

CAT = {"Art": "Culture", "Economy": "Finance", "Health": "Medical", "Politics": "Politics",
       "Sport": "Sports", "Technology": "Tech"}
PER_CAT = int(__import__("os").environ.get("XP_EXT_PER_CAT", 1000))
CAND_PER_CELL = 3000          # candidates kept per site x category before de-duplication
SEED = 2021


def prepare(root: Path):
    """Read ANAD, normalize, keep up to CAND_PER_CELL random candidates per site x category."""
    rng = np.random.default_rng(SEED)
    rows = []
    for site_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for cat_dir in sorted(p for p in site_dir.iterdir() if p.is_dir()):
            if cat_dir.name not in CAT:
                continue
            files = sorted(cat_dir.glob("*.txt"))
            idx = np.sort(rng.choice(len(files), min(len(files), CAND_PER_CELL), replace=False))
            for i in idx:
                f = files[i]
                text = normalize(f.read_text(encoding="utf-8", errors="replace"))
                if len(text) < C.MIN_CHARS:
                    continue
                rows.append((site_dir.name, CAT[cat_dir.name], f.relative_to(root).as_posix(), text))
    d = pd.DataFrame(rows, columns=["origin_site", "category", "relpath", "text"])
    d["hash"] = d.text.map(text_hash)
    p = out("external", "anad_candidates.parquet")
    d.to_parquet(p, index=False)
    print(f"{len(d)} candidates -> {p}")
    print(d.groupby(["origin_site", "category"]).size().unstack(fill_value=0))


def spread(g: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """n articles of one category spread as evenly as possible over the sites in g."""
    sizes = g.origin_site.value_counts().sort_values()
    take, left, sites = {}, n, list(sizes.index)
    for i, s in enumerate(sites):                       # smallest sites first; leftovers go to larger ones
        q = min(sizes[s], left // (len(sites) - i))
        take[s] = q; left -= q
    parts = [h.iloc[np.sort(rng.choice(len(h), take[s], replace=False))] for s, h in g.groupby("origin_site")]
    return pd.concat(parts)


def build():
    cand_p = out("external", "anad_candidates.parquet")
    if not cand_p.exists():
        raise SystemExit("No anad_candidates.parquet: run  python s02b_build_external.py --prepare  first "
                         "(with EXTERNAL_DIR pointing to the cloned ANAD folder), or upload the prebuilt file.")
    d = pd.read_parquet(cand_p)
    sanad = set(pd.read_parquet(out("corpus", "corpus.parquet"), columns=["hash"]).hash)
    n0 = len(d)
    in_sanad = d.hash.isin(sanad)
    d = d[~in_sanad]
    dup = d.duplicated("hash", keep=False)
    d = d[~dup]
    print(f"candidates {n0}; identical to a SANAD article {int(in_sanad.sum())}; duplicated inside ANAD {int(dup.sum())}")
    d["site"] = np.where(d.origin_site == "alarabiya.net", "AlArabiya-2021", "ANAD-other")
    rng = np.random.default_rng(SEED)
    keep = []
    for (site, cat), g in d.groupby(["site", "category"]):
        if len(g) < PER_CAT:
            print(f"WARNING {site} {cat}: only {len(g)} articles")
        keep.append(g.iloc[np.sort(rng.choice(len(g), min(len(g), PER_CAT), replace=False))] if site == "AlArabiya-2021"
                    else spread(g, min(len(g), PER_CAT), rng))
    e = pd.concat(keep).reset_index(drop=True)
    e["article_id"] = [f"EXT-{h[:12]}" for h in e.hash]
    e["label"] = e.category.map(label_ids())
    e.to_parquet(out("external", "external.parquet"), index=False)
    e[["article_id", "site", "origin_site", "category", "relpath", "hash"]].to_csv(out("external", "external_manifest.csv"), index=False)
    ct = e.groupby(["site", "origin_site", "category"]).size().unstack(fill_value=0)
    ct.to_csv(out("external", "external_counts.csv"))
    print(ct)
    print(e.groupby(["site", "category"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="read the ANAD folder (EXTERNAL_DIR) into candidates")
    a = ap.parse_args()
    if a.prepare:
        if not C.EXTERNAL_DIR.exists():
            sys.exit(f"EXTERNAL_DIR {C.EXTERNAL_DIR} not found")
        prepare(C.EXTERNAL_DIR)
    else:
        build()
