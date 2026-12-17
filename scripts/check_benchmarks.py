"""Check the pinned raw files offline. With --fetch, restore missing files only."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "docs/benchmark_manifest.json").read_text())
    for name, entry in manifest.items():
        path = ROOT / name
        missing = not path.exists()
        if missing and args.fetch:
            with urlopen(entry["url"], timeout=30) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if (len(data) != entry["bytes"] or blob != entry["git_blob"]
                or hashlib.sha256(data).hexdigest() != entry["sha256"]):
            raise ValueError(f"hash or size mismatch: {name}")
        if path.parent.name == "titan23":
            archives = ROOT / "upstream/HySpecPro/benchmarks/Titan23_benchmark"
            with lzma.open(archives / (path.name + ".xz")) as archive:
                if archive.read() != data:
                    raise ValueError(f"upstream archive mismatch: {name}")
        if missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
        print("OK", name)


if __name__ == "__main__":
    main()
