"""Shared helpers: normalization, hashing, masking conditions, IO."""
import hashlib
import json
import platform
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

# ------------------------------------------------------------ normalization
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_DIAC = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_SPACES = re.compile(r"[ \t ​-‏‪-‮]+")


def normalize(text: str) -> str:
    """Light normalization used everywhere (paper, Sec. 3.2).

    URLs, diacritics and tatweel removed; alef variants (U+0622/3/5) -> bare
    alef; final alif maqsura -> yaa; whitespace collapsed inside lines.
    Line breaks are kept (needed for boilerplate detection) and are turned
    into spaces only when a model reads the text.
    """
    t = _URL.sub(" ", text)
    t = _DIAC.sub("", t).replace(_TATWEEL, "")
    t = re.sub("[آأإ]", "ا", t)
    t = t.replace("ى", "ي")
    lines = [_SPACES.sub(" ", ln).strip() for ln in t.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def flat(text: str) -> str:
    return text.replace("\n", " ")


def text_hash(norm_text: str) -> str:
    return hashlib.md5(" ".join(norm_text.split()).encode("utf-8")).hexdigest()


def stable_int(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


# ------------------------------------------------------------------ masking
# Outlet-name strings AFTER normalization (alef variants already unified).
OUTLET_NAMES = {
    "الخليج": "AlKhaleej", "العربية": "AlArabiya", "العربيه": "AlArabiya",
    "اخبارنا": "Akhbarona", "الانباء": "Akhbarona",
}
UNAMBIGUOUS = {"اخبارنا"}                       # never a common word
# Ambiguous names count as outlet-identifying only in these contexts:
OUTLET_PREV = {"قناة", "قناه", "موقع", "صحيفة", "صحيفه", "جريدة", "جريده", "شبكة", "شبكه",
               "دار", "لموقع", "لقناة", "لصحيفة", "لجريدة", "وموقع", "وقناة", "وصحيفة", "مراسل",
               "مراسلة", "ومراسل", "لمراسل", "حصريا", "خاص"}
OUTLET_NEXT = {"نت", "net", "دوت", "الحدث", "اليوم"}   # "العربية نت", "العربية.نت", "الخليج اليوم"...
CLITICS = ["", "و", "ف", "ب", "ك", "ل", "وب", "ول", "فب", "فل", "وك"]

_TOKEN = re.compile(r"[ء-ي٠-٩A-Za-z0-9]+")


def _name_forms():
    forms = {}
    for name in OUTLET_NAMES:
        for p in CLITICS:
            forms[p + name] = name
        if name.startswith("ال"):            # li- + al- -> lil- (alef dropped)
            for p in ["ل", "ول", "فل"]:
                forms[p + "ل" + name[2:]] = name
    return forms


NAME_FORMS = _name_forms()


def find_outlet_tokens(text: str):
    """Return [(start, end, name, kind)] for every WHOLE-TOKEN match.

    Matching rule: a token matches when it equals an outlet
    string, optionally preceded by a proclitic (wa-, fa-, bi-, ka-, li-
    and their combinations; li+al -> lil).  No suffix and no substring
    matching inside longer words.  kind = 'outlet' if the name is
    unambiguous or in an outlet context, otherwise 'topical'.
    """
    toks = [(m.start(), m.end(), m.group(0)) for m in _TOKEN.finditer(text)]
    out = []
    for i, (s, e, w) in enumerate(toks):
        name = NAME_FORMS.get(w)
        if name is None:
            continue
        prev = toks[i - 1][2] if i > 0 else ""
        nxt = toks[i + 1][2] if i + 1 < len(toks) else ""
        kind = "outlet" if (name in UNAMBIGUOUS or prev in OUTLET_PREV or nxt.lower() in OUTLET_NEXT) else "topical"
        # keep the proclitic outside the mask: "والخليج" -> "و" + mask
        core = name if w.endswith(name) else name[1:]
        out.append((s + len(w) - len(core), e, name, kind))
    return out


def _replace_spans(text, spans):
    if not spans:
        return text
    parts, last = [], 0
    for s, e in sorted(spans):
        sep = " " if s > 0 and text[s - 1].isalpha() else ""      # proclitic stays as its own token
        parts.append(text[last:s]); parts.append(sep + C.MASK_PLACEHOLDER); last = e
    parts.append(text[last:])
    return "".join(parts)


def apply_condition(text: str, condition: str, article_id: str, boiler: set | None = None) -> str:
    """Text seen by a model under one experimental condition.

    none      - normalized text
    outlet    - only outlet-identifying matches masked (targeted)
    allnames  - every whole-token match masked (broad, as in the first version)
    random    - same NUMBER of tokens as 'allnames', chosen at random among
                non-name tokens (seeded by article id): matched random control
    deboiler  - lines repeated in >= BOILERPLATE_MIN_DOCS articles of the same
                portal removed (bylines, footers, share buttons ...)
    """
    if condition == "none":
        return text
    if condition == "deboiler":
        boiler = boiler or set()
        return "\n".join(ln for ln in text.split("\n") if ln not in boiler)
    hits = find_outlet_tokens(text)
    if condition == "outlet":
        return _replace_spans(text, [(s, e) for s, e, _, k in hits if k == "outlet"])
    if condition == "allnames":
        return _replace_spans(text, [(s, e) for s, e, _, _ in hits])
    if condition == "random":
        k = len(hits)
        if k == 0:
            return text
        hit_starts = {s for s, _, _, _ in hits}
        cands = [(m.start(), m.end()) for m in _TOKEN.finditer(text) if m.start() not in hit_starts]
        rng = random.Random(stable_int(article_id))
        return _replace_spans(text, rng.sample(cands, min(k, len(cands))))
    raise ValueError(condition)


CONDITIONS = ["none", "outlet", "allnames", "random", "deboiler"]


# ----------------------------------------------------------------------- IO
def out(*parts) -> Path:
    p = C.OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_boilerplate() -> dict:
    p = out("corpus", "boilerplate_lines.json")
    if not p.exists():
        return {}
    return {k: set(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}


def load_draw(draw: int) -> pd.DataFrame:
    return pd.read_parquet(out("splits", f"draw{draw}.parquet"))


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ["numpy", "pandas", "sklearn", "scipy", "torch", "transformers", "tokenizers", "datasketch"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            pass
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass
    return info


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def label_ids():
    return {c: i for i, c in enumerate(C.CATEGORIES)}
