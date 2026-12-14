"""Redraw the original study's measured probe masks on one held-out board. Requires Pillow."""
import argparse
from collections import deque
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
BACKGROUND, INK, MUTED = "#FAF9F6", "#152B33", "#435B62"
WALL, FLOOR, REACHED, EXTRA, MISSED = "#AAB7BA", "#FFFFFF", "#097363", "#DC8051", "#DEC75B"
CELL = 14


def font(size, bold=False):
    candidates = (
        Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental") / ("Arial Bold.ttf" if bold else "Arial.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def distances(grid):
    start, = [(r, c) for r, row in enumerate(grid) for c, val in enumerate(row) if val == 2]
    dist = {start: 0}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if (0 <= rr < len(grid) and 0 <= cc < len(grid[rr]) and grid[rr][cc]
                    and (rr, cc) not in dist):
                dist[rr, cc] = dist[r, c] + 1
                queue.append((rr, cc))
    return dist


def map_panel(draw, x, y, grid, target, positive):
    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            point = r, c
            if val == 1 and point in positive:
                color = REACHED if point in target else EXTRA
            elif val == 1 and point in target:
                color = MISSED
            else:
                color = FLOOR if val else WALL
            x0, y0 = x + CELL * c, y + CELL * r
            draw.rectangle((x0, y0, x0 + CELL - 1, y0 + CELL - 1), fill=color)
            marker = (x0 + 2, y0 + 2, x0 + CELL - 3, y0 + CELL - 3)
            if val == 2:
                draw.ellipse(marker, fill=INK)
            elif val == 3:
                draw.rectangle(marker, outline=INK, width=2)


def legend(draw, x, y):
    entries = [(REACHED, "Within reach"), (EXTRA, "Extra prediction"), (MISSED, "Missed cell"),
               (WALL, "Wall"), (INK, "Start"), (INK, "Exit")]
    for color, label in entries:
        if label == "Start":
            draw.ellipse((x + 2, y + 4, x + 14, y + 16), fill=INK)
        elif label == "Exit":
            draw.rectangle((x + 2, y + 4, x + 14, y + 16), outline=INK, width=2)
        else:
            draw.rectangle((x, y + 2, x + 16, y + 18), fill=color)
        draw.text((x + 24, y), label, font=font(18), fill=MUTED, anchor="lt")
        x += 46 + int(draw.textlength(label, font=font(18)))


def render(archive, output, seed):
    with ZipFile(archive) as z:
        models = [json.loads(z.read(f"test/{seed}-{arm}/mechanisms.json"))
                  for arm in ("tied", "untied")]
    grid = models[0]["frame_grid"]
    index = models[0]["frame_index"]
    if models[1]["frame_grid"] != grid or models[1]["frame_index"] != index:
        raise ValueError("The frames use different boards")
    if len(grid) != 17 or any(len(row) != 17 for row in grid):
        raise ValueError("Expected original 17×17 archived frames")
    floors = {(r, c) for r, row in enumerate(grid) for c, val in enumerate(row) if val == 1}
    dist = distances(grid)
    xs = (116, 408, 700)
    image = Image.new("RGB", (1000, 1430), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((40, 30), "Maze reachability across depth", font=font(42, True), fill=INK)
    draw.text((40, 92), "After d blocks, each probe predicts which floor cells lie within d moves of the start.",
              font=font(22), fill=MUTED)
    legend(draw, 40, 140)
    draw.line((40, 181, 959, 181), fill=WALL)
    for x, title, subtitle in zip(xs, ("True reach", "Looped", "Regular"),
                                  ("Shortest distances", "Two blocks repeated", "Eight distinct layers")):
        mid = x + 17 * CELL // 2
        draw.text((mid, 203), title, font=font(28, True), fill=INK, anchor="mt")
        draw.text((mid, 243), subtitle, font=font(20), fill=MUTED, anchor="mt")
    for i, depth in enumerate((2, 4, 6, 8)):
        y = 284 + i * 271
        target = {p for p in floors if p in dist and dist[p] <= depth}
        draw.text((52, y + 100), str(depth), font=font(34, True), fill=INK, anchor="mt")
        draw.text((52, y + 145), "blocks", font=font(17), fill=MUTED, anchor="mt")
        map_panel(draw, xs[0], y, grid, target, target)
        measures = []
        for x, model in zip(xs[1:], models):
            frame = model["frontier_frames"][model["depths"].index(depth)]
            positive = {p for p in floors if frame[p[0]][p[1]]}
            map_panel(draw, x, y, grid, target, positive)
            measures.append(dict(extra=len(positive - target), missed=len(target - positive)))
        print(json.dumps(dict(seed=seed, index=index, depth=depth, target=len(target),
                              looped=measures[0], regular=measures[1])))
    draw.line((40, 1362, 959, 1362), fill=WALL)
    draw.text((40, 1381), f"Probe-test maze {index}  ·  Training seed {seed}  ·  Separate probes fit at each depth",
              font=font(20), fill=MUTED)
    image.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE.parent / "maze/evidence/maze-results.zip")
    parser.add_argument("--output", type=Path, default=HERE / "frontier-frames.png")
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    render(args.archive, args.output, args.seed)
