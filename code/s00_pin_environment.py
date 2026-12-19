"""Step 0 - pin model revisions and record the software environment.

Run once (with internet) BEFORE training.  It writes
  xp_out/env/revisions.json        exact Hugging Face commit of every checkpoint
  xp_out/env/environment.json      Python / library / GPU versions
  xp_out/env/requirements-lock.txt pip freeze
All training jobs load the checkpoints at these exact commits.
"""
import json
import subprocess
import sys

import config as C
from common import env_info, out


def main():
    from huggingface_hub import HfApi
    api = HfApi()
    p = out("env", "revisions.json")
    revs = json.loads(p.read_text()) if p.exists() else {}
    for key, enc in C.ENCODERS.items():
        if key in revs:
            print(f"{key}: already pinned at {revs[key]['revision']}"); continue
        info = api.model_info(enc["hf"])
        revs[key] = {"hf": enc["hf"], "revision": info.sha,
                     "last_modified": str(getattr(info, "last_modified", ""))}
        print(f"{key}: {enc['hf']} @ {info.sha}")
    p.write_text(json.dumps(revs, indent=2))
    out("env", "environment.json").write_text(json.dumps(env_info(), indent=2))
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    out("env", "requirements-lock.txt").write_text(freeze)
    print(json.dumps(env_info(), indent=2))


if __name__ == "__main__":
    main()
