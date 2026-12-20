# Same Topic, Different Newsroom: cross-portal evaluation of Arabic news classifiers

This repository contains the code, data manifests and results for the article

> M. Aabaid, A. Akarid, A. Kadar, S. El Adib, O. El Hichami and A. Souri. *Same Topic, Different Newsroom:
> Cross-Portal Transfer of TF-IDF, AraBERT, MARBERTv2 and AraModernBERT for Arabic News Classification.*
> Manuscript submitted for publication, 2026.

The study trains a TF-IDF + linear SVM and three Arabic encoders (AraBERT v0.2, MARBERTv2, AraModernBERT) on one
news portal of SANAD v2 (AlKhaleej, AlArabiya, Akhbarona) and tests them on the other two portals and on unseen
publishers of ANAD. It covers three data draws, two training seeds, near-duplicate-aware splits, sensitivity
checks, a blinded human re-annotation and a zero-shot LLM check.

**No article text is redistributed.** SANAD v2 and ANAD are public; the manifests in this repository identify each
article by its original file path and the MD5 hash of its normalized text, so that every split can be rebuilt
from the original corpora.

## Contents

| Folder | What it contains |
|---|---|
| `code/` | The full pipeline (Python scripts `s00`–`s09`, `config.py`, `common.py`, `models.py`), `requirements.txt` and the Colab notebook `run_colab.ipynb` used for all runs |
| `manifests/` | Split manifests for the three draws, the exclusion log and the near-duplicate clusters (see `manifests/README.md`) |
| `results/sanad/` | Every table and figure of the SANAD experiments: per-run scores, same-test comparisons, variance decomposition, draw-level model comparisons, sensitivity checks, two-portal training |
| `results/anad/` | External evaluation on ANAD: test-set manifest, counts, scores, model comparisons, accuracy by site, confusion matrices |
| `results/llm/` | Zero-shot Qwen2.5-7B-Instruct check: prompt and settings (`run_info.json`), per-article predictions (`predictions.csv`), tables |
| `results/environment/` | Pinned model revisions, Python environment and the full `pip freeze` |
| `annotation/` | Rubric, item key (portal label and majority prediction for each item), the two annotators' labels, error-population shares |

Per-article predictions of every fine-tuning run are archived on Zenodo (see *Citation* below), because they are
too large for GitHub.

## Data

| Corpus | Source | Used as |
|---|---|---|
| SANAD v2 (full release, not SANAD_SUBSET) | Einea, Elnagar and Al-Debsi (2019), Mendeley Data, doi:10.17632/57zpx667y9.2 | Training, validation and test (three portals, six categories) |
| ANAD | Arabic News Article Dataset (2021), GitHub `alaybaa/anad-arabic-news-article-dataset`, commit `17d5294` | External test only: AlArabiya-2021 and ANAD-other |

Category mapping for ANAD: Art → Culture, Economy → Finance, Health → Medical, Politics → Politics,
Sport → Sports, Technology → Tech.

## Models (pinned Hugging Face revisions)

| Model | Checkpoint | Revision |
|---|---|---|
| AraBERT v0.2 | `aubmindlab/bert-base-arabertv02` | `016fb9d` |
| MARBERTv2 | `UBC-NLP/MARBERTv2` | `fe88db9` |
| AraModernBERT | `NAMAA-Space/AraModernBert-Base-V1.0` | `5b76dac` |
| Qwen2.5-7B-Instruct (zero-shot check only) | `Qwen/Qwen2.5-7B-Instruct` | `a09a354` |

## Reproducing the results

All runs were made on Google Colab with one NVIDIA T4 GPU. Settings are in `code/config.py`.

1. Download SANAD v2 (full) and clone ANAD. Upload `code/` to Google Drive and open `code/run_colab.ipynb`.
2. Set the paths in cell 3 (`SANAD_DIR`, `EXTERNAL_DIR`, `XP_OUT`).
3. Run the cells in order:

| Step | Script | What it does | GPU time (T4) |
|---|---|---|---|
| 0 | `s00_pin_environment.py` | Pins model revisions, records the environment | – |
| 1 | `s01_build_corpus.py` | Reads SANAD, normalizes, removes empty, short, duplicate and conflicting files, builds near-duplicate clusters (MinHash, word 5-grams, Jaccard ≥ 0.70) | CPU, 20–40 min |
| 2 | `s02_make_splits.py` | Three draws of 2,000 articles per portal and category; 70/10/20 split grouped by story cluster | CPU |
| 2b | `s02b_build_external.py` | Builds the two ANAD test sets (1,000 articles per category each) | CPU |
| 3 | `s03_run.py --tier N` | All training runs, resume-safe (tier 0 selection, 1 main, 2 longer input, 3–4 masking, 5 two-portal training, 6 ANAD) | about 30 h in total |
| 4 | `s04_analyze.py` | All SANAD tables and figures | CPU |
| 5–6 | `s05_annotation_sample.py`, `s06_annotation_agreement.py` | Blinded annotation sample and agreement | CPU |
| 7 | `s07_external.py` | ANAD tables | CPU |
| 8 | `s08_paired_same_test.py` | Paired story-cluster bootstrap of in-source minus cross-source | CPU |
| 9 | `s09_llm_zeroshot.py` | Zero-shot LLM check (4-bit) and its analysis | about 1 h |

Finished runs are skipped, so a disconnected session can simply be restarted. Small differences from the
published numbers can occur on other GPUs or library versions because of GPU non-determinism; the article
reports their size for the retrained ANAD runs.

## Annotation

Two native Arabic speakers who are not authors annotated 214 blinded items (166 frequent cross-source confusions
and 48 controls) with the rubric in `annotation/annotation_rubric.md`. The annotators saw only the first 1,500
characters of each article after boilerplate removal and outlet masking; they never saw the portal, the label or
any prediction. Item texts are not included here; `annotation/annotation_key.csv` gives each item's SANAD article
identifier, from which the text can be rebuilt.

## Licence

The code and all files in this repository are released under the MIT licence (see `LICENSE`). SANAD and ANAD keep
their own licences and are not redistributed.

## Citation

Please cite the article above and the archived version of this repository: Zenodo, doi:[10.5281/zenodo.25415592](https://doi.org/10.5281/zenodo.25415592).
