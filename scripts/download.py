"""Download the TSFabrics archive (9.2 GB) with resume, then verify its size and MD5."""

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

import yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--dest", required=True, help="directory with enough free space")
    a = ap.parse_args()
    ds = yaml.safe_load(Path(a.config).read_text())["dataset"]
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    final, part = dest / ds["archive"], dest / (ds["archive"] + ".part")
    if final.exists():
        part = final
    else:
        have = part.stat().st_size if part.exists() else 0
        need = ds["size_bytes"] - have
        # On WSL, free space inside the VM can exceed the host drive's. Check the host too.
        if shutil.disk_usage(dest).free < need * 1.1:
            sys.exit(f"not enough free space in {dest} for {need / 1e9:.1f} GB")
        if need > 0:
            req = urllib.request.Request(ds["url"], headers={"Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=120) as r, part.open("ab") as fh:
                if r.status != 206:
                    sys.exit(f"server does not support resume (HTTP {r.status})")
                shutil.copyfileobj(r, fh, 1 << 20)
    with part.open("rb") as fh:
        md5 = hashlib.file_digest(fh, "md5").hexdigest()
    if part.stat().st_size != ds["size_bytes"] or md5 != ds["md5"]:
        sys.exit(f"verification failed: {part.stat().st_size} bytes, md5 {md5}")
    part.rename(final)
    print(f"verified {final} md5={md5}")


if __name__ == "__main__":
    main()
