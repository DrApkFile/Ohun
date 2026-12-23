"""Create (or version) the private Kaggle dataset from --data and push the
training kernel. Needs KAGGLE_API_TOKEN; the Kaggle username comes from the
API or from --user."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sh(*cmd, check=True):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def username(given: str) -> str:
    if given:
        return given
    r = sh("kaggle", "config", "view", check=False)
    for line in (r.stdout or "").splitlines():
        if line.strip().startswith("- username:"):
            u = line.split(":", 1)[1].strip()
            if u and u.lower() != "none":
                return u
    sys.exit("Couldn't read the Kaggle username; pass --user")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["dataset", "kernel"])
    ap.add_argument("--data", default="yecs-kaggle")
    ap.add_argument("--user", default="")
    ap.add_argument("--slug", default="ohun-yecs-train")
    ap.add_argument("--augment", action="store_true", help="run 2: train on messier copies of each clip")
    a = ap.parse_args()
    user = username(a.user)
    if a.what == "dataset":
        meta = {"title": "Ohun YECS training copy", "id": f"{user}/{a.slug}",
                "licenses": [{"name": "other"}],
                "description": "Private training copy of the YECS corpus (LyngualLabs, NOODL-1.0) for the Ohun hackathon entry."}
        Path(a.data, "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
        r = sh("kaggle", "datasets", "create", "-p", a.data, "--dir-mode", "zip", check=False)
        print(r.stdout[-2000:], r.stderr[-2000:])
        if r.returncode != 0 and "already" in (r.stdout + r.stderr).lower():
            r = sh("kaggle", "datasets", "version", "-p", a.data, "--dir-mode", "zip", "-m", "refresh", check=False)
            print(r.stdout[-2000:], r.stderr[-2000:])
        if r.returncode != 0:
            sys.exit(1)
    else:
        k = Path("kernel")
        k.mkdir(exist_ok=True)
        code = (ROOT / "kaggle" / "finetune.py").read_text()
        name = "ohun-finetune-aug" if a.augment else "ohun-finetune"
        if a.augment:
            code = code.replace("AUGMENT = False", "AUGMENT = True", 1)
        (k / "finetune.py").write_text(code)
        meta = {"id": f"{user}/{name}", "title": name, "code_file": "finetune.py",
                "language": "python", "kernel_type": "script", "is_private": "true",
                "enable_gpu": "true", "enable_internet": "true",
                "dataset_sources": [f"{user}/{a.slug}"], "competition_sources": [], "kernel_sources": []}
        (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        r = sh("kaggle", "kernels", "push", "-p", str(k), check=False)
        print(r.stdout[-2000:], r.stderr[-2000:])
        if r.returncode != 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
