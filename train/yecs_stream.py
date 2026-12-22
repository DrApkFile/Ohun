"""Stream the YECS archive from Mozilla Data Collective without storing it.

  probe:   list what is inside (folders, file counts, CSV column names), print
           no audio and no transcript text, since this repo's CI logs are public.
  extract: unpack the CSVs and the audio of the splits asked for into --out.

The download URL and token are never printed.
"""

import argparse
import collections
import csv
import io
import json
import os
import sys
import tarfile
import urllib.request

UA = "datacollective-python/0.8.1 (ohun yecs_stream)"  # the site refuses the default Python user agent
API = "https://mozilladatacollective.com/api/datasets/{id}/download"  # as in the official datacollective package


def open_stream(dataset: str, key: str):
    req = urllib.request.Request(API.format(id=dataset), method="POST", headers={"Authorization": f"Bearer {key}", "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            session = json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read()[:400].decode("utf-8", "replace")
        sys.exit(f"Download refused: HTTP {e.code}: {body}")
    print("download session:", {k: v for k, v in session.items() if k not in ("downloadToken", "downloadUrl")})
    url = session["downloadUrl"]
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=120)  # pre-signed URL


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["probe", "extract"])
    ap.add_argument("--dataset", default="cmo09pqp300gbnx07xcl42los")
    ap.add_argument("--out", default="yecs")
    ap.add_argument("--splits", default="train,validation,val,dev", help="folder names to keep when extracting")
    a = ap.parse_args()
    key = os.environ["MDC_API_KEY"]
    keep = {s.strip().lower() for s in a.splits.split(",")}
    dirs, sizes, examples = collections.Counter(), collections.Counter(), {}
    n = 0
    with open_stream(a.dataset, key) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            n += 1
            parts = m.name.split("/")
            folder = "/".join(parts[:-1])
            ext = os.path.splitext(m.name)[1].lower()
            dirs[(folder, ext)] += 1
            sizes[(folder, ext)] += m.size
            if ext in (".csv", ".tsv"):
                data = tar.extractfile(m).read()
                rows = list(csv.reader(io.StringIO(data.decode("utf-8", "replace"))))
                examples[m.name] = {"columns": rows[0] if rows else [], "rows": max(0, len(rows) - 1)}
                if a.action == "extract":
                    dest = os.path.join(a.out, m.name)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    open(dest, "wb").write(data)
            elif a.action == "extract" and ext in (".wav", ".flac", ".mp3") and any(p.lower() in keep for p in parts):
                tar.extract(m, a.out, filter="data")
            if n % 20000 == 0:
                print(f"... {n} files read", flush=True)
    print(f"{n} files in the archive")
    for (folder, ext), c in sorted(dirs.items()):
        print(f"  {folder or '.'}  {ext or '(none)'}  {c} files  {sizes[(folder, ext)] / 1e9:.2f} GB")
    for name, info in examples.items():
        print(f"  table {name}: {info['rows']} rows, columns {info['columns']}")


if __name__ == "__main__":
    main()
