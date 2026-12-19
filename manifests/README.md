# Manifests

These files identify every article used in the experiments without redistributing any text.

| File | Content |
|---|---|
| `draw0_manifest.csv`, `draw1_manifest.csv`, `draw2_manifest.csv` | One row per sampled SANAD article: identifier, portal, category, label, split (train/val/test), story-cluster identifier, cross-portal near-duplicate flag, original file path, MD5 hash of the normalized text, length |
| `exclusions.csv` | Every SANAD file removed before sampling, with the stage and reason (empty, too short, exact duplicate, conflicting labels, ...) |
| `near_dup_clusters.csv` | Every near-duplicate cluster with more than one article |
| `../results/anad/external_manifest.csv` | The two ANAD test sets: identifier, test set, origin site, category, original file path, MD5 hash |

To rebuild a split, run `code/s01_build_corpus.py` and `code/s02_make_splits.py` on the original SANAD v2 release,
or match the file paths and hashes above.
