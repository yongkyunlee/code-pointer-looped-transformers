"""Build and check the offline page: python build_explorer.py maze-recipes-results.zip"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
A_COMMIT = "7decdbc685f366453c4ad3665472a4d3ae08d4b9"
MAZE_DIR = "experiments/loop-transformer/maze"
DEPTHS = (2, 4, 8, 16, 32, 64)
LABELS = {"fixed4": "four training loops", "fixed5": "five training loops",
          "fixed9": "nine training loops", "fixed16": "sixteen training loops",
          "random_last": "random depth, final loss", "random_all": "random depth, loss at every loop",
          "random_trunc": "random depth, truncated gradients"}
TRAINING = {
    "fixed4": "The looped model trained at four loops with loss on the final loop.",
    "fixed5": "The looped model trained at five loops with loss on the final loop.",
    "fixed9": "The looped model trained at nine loops with loss on the final loop.",
    "fixed16": "The looped model trained at sixteen loops with loss on the final loop.",
    "random_last": "Training used two to eight loops per batch and applied the path loss at the final loop.",
    "random_all": "Training used two to eight loops per batch and averaged the path loss over every loop.",
    "random_trunc": ("Training used two to sixteen loops per batch and applied the path loss at the final "
                     "loop. Gradients passed through at most the last four loops."),
}
BROWSER_MASK_AUDIT = """
const results = [];
for(const [size, rows] of Object.entries(expectedMasks)) {
  const grid = payload.fixtures[size].grid.flat();
  let cache = [], fixed = null;
  for(const [blocks, expected] of Object.entries(rows.tied)) {
    const result = infer(grid, Number(size), Number(blocks)/2, cache, fixed);
    cache = result.cache; fixed = result.fixed;
    for(const [kind, mask, expectedMask] of [
      ['tied', result.tied, expected], ['untied', fixed, rows.untied['8']]
    ]) {
      const mismatches = [];
      for(let i=0; i<mask.length; i++) if(mask[i] !== expectedMask[i]) mismatches.push(i);
      if(mismatches.length) results.push({size, blocks:kind==='tied'?blocks:8, kind, mismatches});
    }
  }
}
if(results.length) throw Error('Browser versus Kaggle test masks: '+JSON.stringify(results));
console.log('Browser masks agree with Kaggle on test example zero at every reported depth.');
"""


def verified_archive_member(archive, manifest, name):
    data = archive.read(name)
    if hashlib.sha256(data).hexdigest() != manifest[name]:
        raise ValueError(f"Result digest differs for {name}")
    return data


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected exactly one copy of {before!r} in the original page")
    return text.replace(before, after)


def build(results, output):
    with ZipFile(results) as archive:
        manifest = json.loads(archive.read("manifest.json"))["sha256"]
        winner = json.loads(verified_archive_member(archive, manifest, "decision.json"))["winner"]
        if winner not in TRAINING:
            raise ValueError(f"Unknown export recipe {winner}")
        demo = verified_archive_member(archive, manifest, "demo-input.json")
        export = json.loads(demo)
        payload, references = export["payload"], export["reference"]
        seed = payload["seed"]
        if seed != 1729 or set(references) != {"9", "17"}:
            raise ValueError("Unexpected paired seed or fixture sizes")
        expected_masks = {size: {} for size in references}
        for kind, recipe in (("tied", winner), ("untied", "regular8")):
            fit = f"fits/{seed}-{recipe}.pt"
            data = verified_archive_member(archive, manifest, fit)
            if payload["models"][kind]["sha256"] != hashlib.sha256(data).hexdigest():
                raise ValueError(f"Explorer checkpoint does not match {fit}")
            depths = DEPTHS if kind == "tied" else (8,)
            for size in references:
                required = (2, 8, 16, 32) if kind == "tied" else (8,)
                if set(map(int, references[size][kind])) != set(required):
                    raise ValueError(f"Missing reference logits for {size} {kind}")
                expected_masks[size][kind] = {}
            rows = verified_archive_member(archive, manifest, f"test/{seed}-{recipe}/paths.jsonl")
            for line in rows.splitlines():
                row = json.loads(line)
                if row["index"] != 0:
                    continue
                size, blocks = row["size"], row["blocks"]
                if row["split"] != "test" or row["recipe"] != recipe or row["seed"] != seed or row["checkpoint_sha256"] != manifest[fit]:
                    raise ValueError("Unexpected test row identity")
                mask = base64.b64decode(row["pred_mask"], validate=True)
                if len(mask) != (size**2 + 7) // 8:
                    raise ValueError("Incorrect packed mask length")
                bucket = expected_masks[str(size)][kind]
                if blocks in bucket:
                    raise ValueError("Duplicate reference mask")
                bucket[blocks] = [(mask[i // 8] >> (i % 8)) & 1 for i in range(size**2)]
            for size in expected_masks:
                if set(expected_masks[size][kind]) != set(depths):
                    raise ValueError(f"Missing held-out masks for {size} {kind}")

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        # Use the original inference functions, template and fixture verifier
        # from the same immutable checkout as the Kaggle export.
        for name in ("build_demo.py", "inference.js", "demo_template.html"):
            data = subprocess.check_output(["git", "show", f"{A_COMMIT}:{MAZE_DIR}/{name}"], cwd=HERE)
            (root / name).write_bytes(data)
        (root / "demo-input.json").write_bytes(demo)
        subprocess.run([sys.executable, str(root / "build_demo.py"), str(root / "demo-input.json"),
                        str(root / "explorer.html")], check=True)

        # Compare the actual slider inference function (including its cache)
        # to held-out GPU masks, also at 64 blocks beyond the logit fixtures.
        script = "const payload=" + json.dumps(payload) + ";\n"
        script += "const expectedMasks=" + json.dumps(expected_masks, sort_keys=True) + ";\n"
        script += (root / "inference.js").read_text() + "\n" + BROWSER_MASK_AUDIT
        subprocess.run(["node"], input=script, text=True, check=True)
        page = (root / "explorer.html").read_text()

    page = page.replace("Can a Transformer trace the maze?", "Maze paths by training recipe")
    page = replace_once(page, '<figcaption>Looped model</figcaption>',
                        f'<figcaption>Looped model ({LABELS[winner]})</figcaption>')
    page = replace_once(page, '<figcaption>Regular model</figcaption>',
                        '<figcaption>Regular model (8 layers)</figcaption>')
    page = replace_once(page, 'min="1" max="16" value="4"', 'min="1" max="32" value="4"')
    page = replace_once(page, "The slider starts at the four loops used in training. Longer runs extrapolate.",
                        TRAINING[winner] + " The slider starts at four loops.")
    output.write_text(page, encoding="utf-8")
    print(f"Saved {output} with {winner} and regular8, seed {seed}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "maze-recipes-explorer.html")
    args = parser.parse_args()
    build(args.results, args.output)
