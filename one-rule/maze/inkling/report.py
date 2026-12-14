"""Replay the complete frozen test sweep and write per-board scores, totals and a figure."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from scoring import make_boards, score_route


SIZES = (9, 17)
DEPTHS = (1, 2, 3, 4, 5)
INDICES = range(16)


def replay(raw_path, boards):
    expected = {(size, depth, index) for size in SIZES for depth in DEPTHS for index in INDICES}
    scored = {}
    with raw_path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            record = json.loads(line)
            key = (record["size"], record["depth"], record["index"])
            if record["split"] != "test" or key not in expected or key in scored:
                raise ValueError(f"Unexpected or duplicate test record at row {line_number}: {key}")
            size, depth, index = key
            choices = record["response"]["choices"]
            if len(choices) != 1:
                raise ValueError(f"Expected one assistant reply for {key}")
            result = score_route(boards[size, index], choices[0]["message"]["content"])
            scored[key] = {"size": size, "depth": depth, "index": index, **result}
    missing = sorted(expected - scored.keys())
    if missing:
        raise ValueError(f"Incomplete run. Missing {len(missing)} replies, starting with {missing[:5]}")
    return [scored[key] for key in sorted(scored)]


def summarize(rows):
    summary = []
    for size in SIZES:
        baseline = {r["index"] for r in rows if r["size"] == size and r["depth"] == 3 and r["exact"]}
        for depth in DEPTHS:
            group = [r for r in rows if r["size"] == size and r["depth"] == depth]
            solved = {r["index"] for r in group if r["exact"]}
            counts = Counter(r["status"] for r in group)
            summary.append({
                "size": size, "depth": depth, "n": len(group),
                "exact_count": len(solved), "exact_accuracy": len(solved) / len(group),
                "mean_f1": mean(r["f1"] for r in group),
                "invalid_count": counts["malformed"] + counts["illegal"],
                "malformed_count": counts["malformed"], "illegal_count": counts["illegal"],
                "off_goal_count": counts["off_goal"], "detour_count": counts["detour"],
                "gained_vs_3": sorted(solved - baseline), "lost_vs_3": sorted(baseline - solved),
            })
    return summary


def markdown(summary):
    lines = [
        "# Frozen Inkling maze results", "",
        "Each loop count received the same 16 held-out boards per size. "
        "Board indices are zero-based within each size.", "",
        "An exact solve reaches the goal in the reference number of moves. "
        "For a legal walk, path-cell F1 compares the set of visited cells, including the start, "
        "with the unique shortest-path cells. The table averages F1 across all 16 boards. "
        "Malformed replies and walks crossing a wall or the grid boundary receive zero for both metrics.", "",
        "| Board | Loops | Exact solves | Accuracy | Mean F1 | Invalid | Malformed | Illegal | Legal, off goal | Legal detour to goal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['size']}×{r['size']} | {r['depth']} | {r['exact_count']}/{r['n']} | "
            f"{r['exact_accuracy']:.2%} | {r['mean_f1']:.4f} | {r['invalid_count']} | "
            f"{r['malformed_count']} | {r['illegal_count']} | {r['off_goal_count']} | {r['detour_count']} |"
        )
    lines.extend(["", "## Exact solves gained or lost relative to depth 3", "",
                  "| Board | Loops | Gained indices | Lost indices |", "|---|---:|---|---|"])
    for r in summary:
        if r["depth"] == 3:
            continue
        gained = ", ".join(map(str, r["gained_vs_3"])) or "None"
        lost = ", ".join(map(str, r["lost_vs_3"])) or "None"
        lines.append(f"| {r['size']}×{r['size']} | {r['depth']} | {gained} | {lost} |")
    lines.extend(["", "The example shows 9×9 test board 0 across all five depths.",
                  "", "![9×9 test board 0, reference and five route replays](example.png)", ""])
    return "\n".join(lines)


def font(size, bold=False):
    dejavu = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    mac_name = "Arial Bold.ttf" if bold else "Arial.ttf"
    mac_font = Path("/System/Library/Fonts/Supplemental") / mac_name
    for candidate in (dejavu, str(mac_font)):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    raise RuntimeError("Pillow requires DejaVu Sans or Arial to draw the example.")


def example_figure(board, rows, output):
    # Use the prespecified first board even if no depth solves it.
    paper, ink, secondary = "#FAF9F4", "#19363B", "#425C60"
    wall, floor, path = "#344B50", "#EEEFE7", "#68C5B6"
    walk, error = "#F5C267", "#B92D41"
    image = Image.new("RGB", (1104, 980), paper)
    draw = ImageDraw.Draw(image)
    title, label, body, small = font(38, True), font(24, True), font(20), font(18)
    draw.text((43, 26), "How Inkling walked the same maze", fill=ink, font=title)
    draw.text((45, 81), "9×9 test board 0   ·   S = start   G = goal", fill=secondary, font=body)
    gold = score_route(board, board["shortest_route"])
    panels = [("Shortest path", gold)] + [(f"Depth {r['depth']}", r) for r in rows]
    if [r["depth"] for r in rows] != list(DEPTHS):
        raise ValueError("Example board missing a depth")
    grid = board["ascii"].splitlines()
    for j, (name, result) in enumerate(panels):
        x, y = 45 + j % 3 * 349, 142 + j // 3 * 365
        draw.text((x, y), name, fill=ink, font=label)
        status = result["status"]
        details = {"exact": "Exact solve", "detour": "Detour to goal", "off_goal": "Stopped off goal",
                   "malformed": "Malformed reply", "illegal": f"Illegal move {result.get('illegal_step')}"}
        subtitle = f"{len(board['shortest_route'])} moves" if j == 0 else f"{details[status]}   ·   F1 {result['f1']:.2f}"
        draw.text((x, y + 37), subtitle, fill=secondary, font=small)
        top, cell = y + 74, 27
        visited = set(map(tuple, result["visited"])) if status != "malformed" else set()
        for row, line in enumerate(grid):
            for col, tile in enumerate(line):
                fill = floor
                if tile == "#":
                    fill = wall
                elif (row, col) in visited:
                    fill = path if j == 0 else walk
                px, py = x + col * cell, top + row * cell
                draw.rectangle((px, py, px+cell-1, py+cell-1), fill=fill)
                if tile in "SG":
                    draw.text((px+cell/2, py+cell/2), tile, font=small, fill=ink, anchor="mm",
                              stroke_width=1, stroke_fill=fill)
        if status == "illegal":
            row, col = result["illegal_target"]
            cx, cy = x + (col+0.5)*cell, top + (row+0.5)*cell
            for sign in (-1, 1):
                segment = (cx-7, cy-7*sign, cx+7, cy+7*sign)
                draw.line(segment, fill=paper, width=7)
                draw.line(segment, fill=error, width=4)
    draw.line((45, 860, 1059, 860), fill="#CBD3CE", width=2)
    draw.rectangle((45, 889, 66, 910), fill=path)
    draw.text((78, 886), "Reference cells", fill=ink, font=body)
    draw.rectangle((286, 889, 307, 910), fill=walk)
    draw.text((319, 886), "Cells reached by a move or at start", fill=ink, font=body)
    draw.text((750, 886), "×", fill=error, font=label)
    draw.text((777, 886), "First illegal move", fill=ink, font=body)
    draw.text((45, 933), "Illegal routes show moves up to their first error. Their scored F1 is zero.",
              fill=secondary, font=small)
    image.save(output, format="PNG", optimize=True)


def write_report(raw_path, output_dir):
    raw_path, output_dir = Path(raw_path), Path(output_dir)
    boards = {(b["size"], b["index"]): b for b in make_boards("test")}
    rows = replay(raw_path, boards)
    summary = summarize(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "scores.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output_dir / "results.md").write_text(markdown(summary))
    example = [r for r in rows if r["size"] == 9 and r["index"] == 0]
    example_figure(boards[9, 0], example, output_dir / "example.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_path", type=Path, help="Path to replies.jsonl")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    write_report(args.raw_path, args.output_dir)
