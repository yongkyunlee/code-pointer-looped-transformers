"""Plot the lookup scoring sensitivity from audited counts and measured continuations."""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from figures import INK, LINE, MUTED, PAPER, label

ROOT = Path(__file__).resolve().parent
EXAMPLE = "test-101-lookup-03"
COLORS = {"primary": "#9b461d", "strict": "#126656", "period": "#665091"}


def render(directory, sensitivity, output):
    summary = json.loads((directory / "summary.json").read_text())
    primary = summary["models"]["ouro"]["subgroups"]["all/lookup"]
    variants = json.loads(sensitivity.read_text())["variants"]
    n = primary["n"]
    stages = sorted(map(int, primary["depth"]))
    values = {"primary": [primary["depth"][str(d)]["n_correct"] for d in stages]}
    for key in ("strict", "period"):
        panel = variants[key]["ouro"]["panels"]["all"]
        assert panel["n"] == n
        values[key] = [panel["stages"][str(d)]["alternate_correct"]["count"] for d in stages]
        assert [panel["stages"][str(d)]["primary_correct"]["count"] for d in stages] == values["primary"]
    with (directory / "items.csv").open(newline="") as stream:
        sample = {int(r["depth"]): r for r in csv.DictReader(stream)
                  if r["model"] == "ouro" and r["id"] == EXAMPLE}
    case = next(c for c in map(json.loads, (directory / "corpus.jsonl").read_text().splitlines()) if c["id"] == EXAMPLE)
    entries, name = case["prompt"].removesuffix("=").split(". Follow names to a digit. Value of ")
    pairs = dict(x.split("=") for x in entries.split(", "))
    alias = pairs[name]
    assert pairs[alias] == case["answer"]

    im = Image.new("RGB", (1450, 860), PAPER)
    dr = ImageDraw.Draw(im)
    label(dr, 50, 24, "Ouro’s lookup score depends on the answer format", 48, bold=True)
    label(dr, 50, 96, f"Correct answers on the same {n} questions at each loop of Ouro-1.4B", 28, MUTED)
    xs = [124, 325, 526, 727]
    y = lambda value: 574 - (value - 20) * 18
    for tick in (20, 25, 30, 35, 40):
        yy = y(tick)
        label(dr, 69, yy, tick, 22, MUTED, anchor="rm")
        dr.line((83, yy, xs[-1]+1, yy), fill=LINE, width=1)
    for x, d in zip(xs, stages):
        label(dr, x, 590, f"Loop {d}", 23, MUTED, anchor="ma")
    # Equal segments carry a single dark line and one value.
    for i in range(len(stages)-1):
        identical = len({(v[i], v[i+1]) for v in values.values()}) == 1
        for key, v in values.items():
            dr.line((xs[i], y(v[i]), xs[i+1], y(v[i+1])), fill=INK if identical else COLORS[key], width=5)
            if identical:
                break
    for i, x in enumerate(xs):
        for count in sorted({v[i] for v in values.values()}):
            keys = [k for k, v in values.items() if v[i] == count]
            color = INK if len(keys) > 1 else COLORS[keys[0]]
            yy = y(count)
            dr.ellipse((x-7, yy-7, x+7, yy+7), fill=color)
            if i != len(stages)-1:
                # The upper branch leaves the space above the flat middle branch free on its left.
                xx = x-23 if i == 2 and keys == ["strict"] else x
                anchor = "rm" if xx != x else "mb"
                label(dr, xx, yy-12, count, 24, color, bold=True, anchor=anchor)

    # Each endpoint connects to its own direct label, keeping explanations apart.
    for key, yy, title, detail in [
        ("period", 181, "Post hoc · label and final period", "Also accept a number ending in a period at cutoff."),
        ("strict", 318, "Post hoc · explicit label", "Allow the query name or its alias before the digit."),
        ("primary", 479, "Preregistered · leading integer", "The first field must be a complete integer."),
    ]:
        end = values[key][-1]
        color = COLORS[key]
        dr.line([(xs[-1]+8, y(end)), (775, y(end)), (820, yy+22)], fill=color, width=2)
        label(dr, 835, yy-3, f"{end}", 40, color, bold=True)
        label(dr, 908, yy+3, title, 27, color, bold=True)
        label(dr, 835, yy+51, detail, 24, MUTED)

    dr.rounded_rectangle((48, 663, 1402, 827), radius=12, fill="#edf0e9")
    label(dr, 73, 678, f"One measured question asks for {name}. The prompt gives {name}={alias} and {alias}={case['answer']}.", 27, bold=True)
    for i, (x, d) in enumerate(zip([76, 393, 748, 1070], stages)):
        first_line = sample[d]["generated_text"].splitlines()[0]
        label(dr, x, 735, f"Loop {d} · first line", 22, MUTED)
        label(dr, x, 769, first_line, 29, COLORS["strict"] if i >= 2 else INK, bold=True)
    im.save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory holding summary, items and corpus")
    parser.add_argument("--sensitivity", type=Path, help="Override the lookup-sensitivity.json path")
    parser.add_argument("--out", type=Path, help="Output PNG path")
    opts = parser.parse_args()
    render(opts.root, opts.sensitivity or opts.root / "lookup-sensitivity.json",
           opts.out or opts.root / "lookup-answer-formats.png")
