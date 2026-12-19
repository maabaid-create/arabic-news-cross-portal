"""Central configuration for the cross-portal re-run.

Every script reads its settings from here, so the paper's Methods section
and Table 2 can be written from this one file.  Paths can be overridden
with environment variables (useful on Colab / Kaggle).
"""
import os
from pathlib import Path

# ----------------------------------------------------------------- paths
SANAD_DIR = Path(os.environ.get("SANAD_DIR", "data/SANAD"))          # unzipped SANAD v2 (full, not SANAD_SUBSET)
EXTERNAL_DIR = Path(os.environ.get("EXTERNAL_DIR", "data/ANAD"))      # optional second corpus (held-out publishers)
OUT = Path(os.environ.get("XP_OUT", "xp_out"))                        # everything produced goes here

SANAD_RELEASE = "SANAD v2, Mendeley Data, doi:10.17632/57zpx667y9.2 (full corpus, not SANAD_SUBSET)"

# ---------------------------------------------------------- corpus design
PORTALS = ["AlKhaleej", "AlArabiya", "Akhbarona"]
PORTAL_ALIASES = {"alkhaleej": "AlKhaleej", "khaleej": "AlKhaleej",
                  "alarabiya": "AlArabiya", "arabiya": "AlArabiya",
                  "akhbarona": "Akhbarona"}
CATEGORIES = ["Culture", "Finance", "Medical", "Politics", "Sports", "Tech"]
CAT_ALIASES = {"culture": "Culture", "finance": "Finance", "medical": "Medical",
               "politics": "Politics", "sports": "Sports", "sport": "Sports",
               "tech": "Tech", "technology": "Tech", "religion": None}

MIN_CHARS = 50                 # shorter (normalized) texts are excluded
N_PER_CAT = 2000               # per portal x category, per draw
SPLIT = (0.7, 0.1, 0.2)        # train / validation / test (grouped + stratified)

# Independent source draws: each draw re-samples the 2,000 articles
# per cell AND re-splits them.  Training seeds change initialisation/batch order.
DRAWS = [0, 1, 2]
DRAW_SEED = {0: 42, 1: 1042, 2: 2042}
TRAIN_SEEDS = [42, 123]

# ------------------------------------------------------- near-duplicates
SHINGLE = 5                    # word 5-gram shingles on normalized text
MAX_WORDS_SHINGLE = 3000
MINHASH_PERM = 128
NEARDUP_JACCARD = 0.70         # estimated Jaccard >= 0.70 -> same story cluster

# --------------------------------------------------------------- masking
MASK_PLACEHOLDER = "SRCMASK"   # replaced by each tokenizer's own mask token
BOILERPLATE_MIN_DOCS = 20      # a line repeated in >= 20 articles of a portal = boilerplate

# ---------------------------------------------------------------- models
ENCODERS = {
    "arabert":       {"hf": "aubmindlab/bert-base-arabertv02", "label": "AraBERT v0.2"},
    "marbert":       {"hf": "UBC-NLP/MARBERTv2",               "label": "MARBERTv2"},
    "aramodernbert": {"hf": "NAMAA-Space/AraModernBert-Base-V1.0", "label": "AraModernBERT"},
}
MODEL_LABELS = {"svm": "TF-IDF + SVM", **{k: v["label"] for k, v in ENCODERS.items()}}

# Matched source-validation selection rule: every model gets a small
# grid, selected per training portal on draw 0 / seed 42 validation macro-F1,
# then frozen for all other draws, seeds and conditions.
LR_GRID = [1e-5, 2e-5, 5e-5]
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
EPOCHS = 4                     # best epoch (validation macro-F1) is kept; ties -> earlier epoch
EFFECTIVE_BATCH = 16
WARMUP = 0.1
WEIGHT_DECAY = 0.01
MAIN_MAXLEN = 256
LONG_MAXLEN = 512
EVAL_BATCH = 64

SVM_FEATURES = dict(word_ngram=(1, 2), char_ngram=(2, 5), char_analyzer="char_wb",
                    max_features=200_000, sublinear_tf=False)
SVM_CALIBRATE = False          # plain LinearSVC decision scores (no calibration needed for F1)

BOOTSTRAP_B = 1000

# --------------------------- tier 5: two portals -> third (simulated referee, generalisation)
# Training size is kept equal to a single-source run: each source portal contributes a
# stratified half of its training and validation splits (total 8,400 / 1,200).
MULTI_SOURCES = ["AlKhaleej+AlArabiya", "AlKhaleej+Akhbarona", "AlArabiya+Akhbarona"]
MULTI_ENCODERS = ["arabert", "marbert"]

# ------------------------------------- optional second corpus
# ANAD (Altamimi & Alayba 2023, Data in Brief, doi:10.1016/j.dib.2023.109460):
# 12 Saudi/pan-Arab sites, collected in 2021, one .txt per article.  Only its
# categories that map onto our six are used; held-out publishers are tested
# zero-shot.  alarabiya.net in ANAD = same publisher, later period (temporal shift).
EXT_CAT_MAP = {"sport": "Sports", "sports": "Sports", "economies": "Finance", "economy": "Finance",
               "politics": "Politics", "technology": "Tech", "tech": "Tech",
               "health": "Medical", "art": "Culture", "arts": "Culture"}
EXT_PER_CELL = 1000            # max articles per site x category
EXT_MIN_PER_CELL = 50          # cells smaller than this are dropped

# ------------------------------------------------ smoke test (XP_TEST=1)
# Tiny settings to check the whole pipeline on a laptop/CPU in minutes.
if os.environ.get("XP_TEST"):
    N_PER_CAT, DRAWS, LR_GRID, C_GRID, EPOCHS = 60, [0, 1], [3e-3, 5e-3], [0.1, 1.0], 5
    MAIN_MAXLEN, LONG_MAXLEN, BOOTSTRAP_B, BOILERPLATE_MIN_DOCS, EXT_MIN_PER_CELL = 32, 64, 50, 20, 5
    for _k in ENCODERS:
        ENCODERS[_k]["hf"] = os.environ.get(f"XP_LOCAL_{_k.upper()}", ENCODERS[_k]["hf"])
