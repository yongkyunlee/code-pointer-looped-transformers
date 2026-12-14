"""Build the W8 figures and their audit from the immutable Wave 1 Git blobs."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import language
import maze
import readouts

BASE = "436e3b665c1bbe15ff657d44ab3ce450e1ec2776"
HERE = Path(__file__).resolve().parent


class Sources:
    def __init__(self, root, scratch):
        self.root = root
        self.scratch = scratch
        self.blobs = {}

    def _blob(self, path):
        if path not in self.blobs:
            self.blobs[path] = subprocess.check_output(
                ["git", "rev-parse", "--verify", f"{BASE}:{path}"], cwd=self.root, text=True
            ).strip()
        return self.blobs[path]

    def text(self, path):
        return subprocess.check_output(
            ["git", "cat-file", "blob", self._blob(path)], cwd=self.root
        ).decode("utf-8")

    def archive(self, path):
        blob = self._blob(path)
        local = self.scratch / f"{blob}.zip"
        if not local.exists():
            with local.open("wb") as dst:
                subprocess.run(["git", "cat-file", "blob", blob], cwd=self.root,
                               stdout=dst, check=True)
        return local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE, help="directory for the audit and figures")
    args = parser.parse_args()
    root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"],
                                   cwd=HERE, text=True).strip()
    with tempfile.TemporaryDirectory(prefix="contrast-figures-") as tmp:
        sources = Sources(root, Path(tmp))
        data = {"evidence_revision": BASE, "maze": maze.collect(sources),
                "language": language.collect(sources), "readouts": readouts.collect(sources),
                "inputs": sources.blobs}
    from figures import draw_depth, draw_readouts

    args.out.mkdir(parents=True, exist_ok=True)
    draw_depth(data, args.out / "extra-depth.png")
    draw_readouts(data["readouts"], args.out / "early-readout.png")
    (args.out / "audit.json").write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                                    sort_keys=True) + "\n", encoding="utf-8")
    from designs import alternatives
    studies = args.out / "design-studies"
    studies.mkdir(exist_ok=True)
    alternatives(data, studies)
    print(f"Verified Wave 1 evidence at {BASE[:12]} and wrote figures and audit to {args.out}")


if __name__ == "__main__":
    main()
