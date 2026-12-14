"""Render the registered comparison, paired-seed contrasts and exact-solve reach."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PAPER = '#FCFBF7'
INK = '#182C33'
TEXT = '#4C6063'
GRID = '#D9E0DC'
TEAL = '#00766B'
SLATE = '#425A7A'
OCHRE = '#AE5D20'
PLUM = '#984959'
LOSS = '#B15B4B'
COLORS = dict(random_all=TEAL, fixed4=SLATE, fixed5=OCHRE, regular8=PLUM, regular32=INK)
SHAPES = dict(random_all='circle', fixed4='square', fixed5='triangle', regular8='circle', regular32='diamond')
NATIVE = dict(random_all=8, fixed4=4, fixed5=5, regular8=4)
TASKS = ('maze', 'carry')
EXITS = (4, 5, 8, 16)
PANELS = ((168, 744), (948, 1524))


@lru_cache(maxsize=None)
def face(size, style='normal'):
    serif = style == 'title'
    name = 'Georgia' if serif else 'Arial'
    suffix = ' Bold' if style == 'bold' else ''
    fallback = 'DejaVuSerif' if serif else 'DejaVuSans'
    fallback += '-Bold' if style == 'bold' else ''
    for path in (Path('/System/Library/Fonts/Supplemental') / f'{name}{suffix}.ttf', f'{fallback}.ttf'):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    raise OSError('Install Arial and Georgia, or DejaVu Sans and DejaVu Serif')


class Canvas:
    def __init__(self, height, title, subtitle):
        self.image = Image.new('RGB', (1600, height), PAPER)
        self.d = ImageDraw.Draw(self.image)
        self.label(68, 43, title, 56, 'title')
        self.label(71, 124, subtitle, 27, color=TEXT)
        self.line(69, 183, 1531, 183, GRID, 2)

    def label(self, x, y, value, size=24, style='normal', color=INK, anchor='lt'):
        self.d.text((x, y), str(value), fill=color, font=face(size, style), anchor=anchor)

    def line(self, x1, y1, x2, y2, color=GRID, width=2):
        self.d.line((x1, y1, x2, y2), fill=color, width=width)

    def mark(self, x, y, color, shape='circle', radius=8, ring=False):
        r = radius
        if ring:
            self.d.ellipse((x-r-6, y-r-6, x+r+6, y+r+6), fill=PAPER, outline=color, width=3)
        if shape == 'circle':
            self.d.ellipse((x-r, y-r, x+r, y+r), fill=color)
        elif shape == 'square':
            self.d.rectangle((x-r, y-r, x+r, y+r), fill=color)
        elif shape == 'triangle':
            self.d.polygon([(x, y-r-2), (x+r+2, y+r), (x-r-2, y+r)], fill=color)
        elif shape == 'diamond':
            self.d.polygon([(x, y-r-2), (x+r+2, y), (x, y+r+2), (x-r-2, y)], fill=PAPER, outline=color, width=4)

    def key(self, x, y, recipe, label, size=26):
        color = COLORS[recipe]
        if recipe != 'regular32':
            self.line(x, y, x+44, y, color, 4)
        self.mark(x+22, y, color, SHAPES[recipe], 7)
        self.label(x+58, y, label, size, color=INK, anchor='lm')

    def save(self, path):
        self.image.save(path, dpi=(160, 160), optimize=True)


def grid(chart, x1, x2, top, bottom, is_percent):
    def y(value):
        return bottom - value * (bottom - top)
    for i in range(5):
        val = i / 4
        chart.line(x1, y(val), x2, y(val))
        label = f'{val:.0%}' if is_percent else f'{val:.2f}'
        chart.label(x1-20, y(val), label, 22, color=TEXT, anchor='rm')
    return y


def pick(summary, collection, **filters):
    hits = [r for r in summary[collection] if all(r[k] == v for k, v in filters.items())]
    if len(hits) != 1:
        raise ValueError(f'Expected one {collection} row for {filters}, found {len(hits)}')
    return hits[0]


def score(summary, task, tier, recipe, metric, loops):
    return pick(summary, 'scores', task=task, tier=tier, recipe=recipe, metric=metric, loops=loops)['mean']


def main_chart(summary, output):
    chart = Canvas(1248, 'Extra loops lose less accuracy than repeating layer 5',
                   'Each line follows the same checkpoints across four test depths. Points average 12 paired training seeds.')
    chart.label(70, 216, 'Looped Transformer', 39, 'bold')
    chart.label(852, 216, 'Regular Transformer', 39, 'bold')
    chart.key(72, 294, 'random_all', 'Train 2–8 loops, loss at every loop')
    chart.key(72, 337, 'fixed4', 'Train 4 loops, loss at the final loop')
    chart.key(72, 380, 'fixed5', 'Train 5 loops, loss at the final loop')
    chart.key(852, 294, 'regular8', 'Train 8 layers, then repeat layer 5')
    chart.key(852, 337, 'regular32', 'Separate model trained at 32 layers')
    chart.line(802, 217, 802, 1165)
    for task, label, y0 in [('maze', '17×17 maze  ·  path overlap (F1)', 426),
                            ('carry', '24-bit sums  ·  exact accuracy  ·  four-column carry', 802)]:
        chart.label(70, y0, label, 29, 'bold')
        for (x1, x2), recipes in zip(((168, 700), (948, 1480)), [('fixed4', 'fixed5', 'random_all'), ('regular8', 'regular32')]):
            y = grid(chart, x1, x2, y0+71, y0+272, task == 'carry')
            def x(loop):
                return x1 + (loop-4) / 12 * (x2-x1)
            for loop in EXITS:
                chart.label(x(loop), y0+294, 2*loop, 24, color=TEXT, anchor='mt')
            endpoints = []
            for recipe in recipes:
                depths = (16,) if recipe == 'regular32' else EXITS
                values = [score(summary, task, 'transfer', recipe, 'quality', loop) for loop in depths]
                points = [(x(loop), y(value)) for loop, value in zip(depths, values)]
                if len(points) > 1:
                    chart.d.line(points, fill=COLORS[recipe], width=5, joint='curve')
                for loop, (px, py) in zip(depths, points):
                    chart.mark(px, py, COLORS[recipe], SHAPES[recipe], 12 if recipe == 'regular32' else 7,
                               ring=(loop == NATIVE.get(recipe)))
                endpoints.append((points[-1][1], values[-1], recipe))
            # Keep the three tied scores legible when their endpoints cluster.
            endpoints.sort()
            positions = []
            for py, _, _ in endpoints:
                positions.append(max(py, positions[-1]+29) if positions else py)
            shift = sum(py-p for (py, _, _), p in zip(endpoints, positions)) / len(positions)
            shift = max(y0+69-positions[0], min(shift, y0+274-positions[-1]))
            for (py, value, recipe), pos in zip(endpoints, positions):
                ly = pos + shift
                if abs(ly-py) > 3:
                    chart.line(x2+9, py, x2+24, ly, COLORS[recipe], 2)
                chart.label(x2+29, ly, f'{value:.1%}' if task == 'carry' else f'{value:.3f}',
                            23, 'bold', COLORS[recipe], anchor='lm')
            if task == 'carry':
                chart.label((x1+x2)/2, y0+332, 'Block calls at test time', 25, 'bold', anchor='mt')
    chart.line(69, 1180, 1531, 1180)
    chart.label(70, 1200, 'One loop calls two blocks. Rings mark each line’s deepest training exit. Diamonds mark separately trained 32-layer stacks.', 24, color=TEXT)
    chart.save(output)


def nice_span(amount):
    # Identical scales on both tasks; five labeled ticks including zero.
    amount = max(10, amount * 1.06)
    step = 5 if amount < 30 else 10
    return step * math.ceil(amount / step)


def signed(value):
    return '0' if not value else f'{value:+g}'.replace('-', '−')


def horizontal_grid(chart, x1, x2, top, bottom, span, tick_y):
    def x(val):
        return x1 + ((val + span)/(2*span)) * (x2-x1)
    for v in (-span, -span/2, 0, span/2, span):
        chart.line(x(v), top, x(v), bottom, TEXT if v == 0 else GRID, 3 if v == 0 else 2)
        chart.label(x(v), tick_y, signed(v), 22, color=TEXT, anchor='mt')
    return x


def whisker(chart, x, y, record, color):
    lo, hi = x(100*record['lo']), x(100*record['hi'])
    chart.line(lo, y, hi, y, color, 3)
    chart.line(lo, y-5, lo, y+5, color, 2)
    chart.line(hi, y-5, hi, y+5, color, 2)
    chart.mark(x(100*record['mean']), y, color, radius=7)


def seed_chart(summary, output):
    chart = Canvas(1084, 'The recipe effect across twelve paired seeds',
                   'For each seed, subtract the fixed-five model’s 4→16-loop change from the random-depth model’s change.')
    rows = [pick(summary, 'contrasts', task=task, tier='transfer', recipe='random_all', control='fixed5',
                 start=4, end=16, metric='quality') for task in TASKS]
    span = nice_span(100 * max(abs(r[key]) for row in rows for r in [row] + row['per_seed'] for key in ('lo', 'hi')))
    for ((x1, x2), row, label, unit) in zip(PANELS, rows, ('17×17 maze', '24-bit addition, four-column carry'),
                                             ('Path F1 change × 100', 'Exact-sum change (percentage points)')):
        chart.label(x1-95, 217, label, 33, 'bold')
        chart.label(x1-95, 270, unit, 25, color=TEXT)
        axis_x = horizontal_grid(chart, x1, x2, 325, 858, span, 879)
        values = sorted(row['per_seed'], key=lambda r: r['seed'])
        if [r['seed'] for r in values] != list(range(1729, 1741)):
            raise ValueError('Incomplete paired seed contrast')
        for i, item in enumerate(values):
            y = 342 + 39*i
            chart.label(x1-25, y, item['seed'], 24, color=TEXT, anchor='rm')
            whisker(chart, axis_x, y, item, SLATE)
        chart.line(x1-92, 806, x2, 806)
        chart.label(x1-25, 837, 'Mean', 24, 'bold', anchor='rm')
        whisker(chart, axis_x, 837, row, TEAL)
        mean, lo, hi = [f'{100*row[key]:+.1f}'.replace('-', '−') for key in ('mean', 'lo', 'hi')]
        chart.label((x1+x2)/2, 928, f'Mean {mean} points   [{lo}, {hi}]', 23, 'bold', TEAL, anchor='mm')
    chart.line(69, 958, 1531, 958)
    chart.label(70, 981, 'Positive values favor random depth. Seed bars show paired 95% bootstrap intervals over boards or carry pairs.', 24, color=TEXT)
    chart.label(70, 1022, 'The mean bar shows the 95% t interval across training seeds.', 24, color=TEXT)
    chart.save(output)


def reach_chart(summary, output):
    chart = Canvas(1108, 'Eight loops solve more large instances than four',
                   'Exact answers on 128 large instances per task. Each depth reuses the same 12 checkpoints for that recipe.')
    chart.key(72, 229, 'random_all', 'Train 2–8 loops, loss at every loop')
    chart.key(821, 229, 'fixed5', 'Train 5 loops, loss at the final loop')
    pairs = [(4, 8), (8, 16), (4, 16)]
    changes = {(task, start, end, metric): pick(summary, 'changes', task=task, tier='large', recipe='random_all',
                                                start=start, end=end, metric=metric)
               for task in TASKS for start, end in pairs for metric in ('exact', 'newly_solved', 'formerly_solved')}
    maximum = max(max(abs(r['mean']), abs(r['lo']), abs(r['hi'])) for r in changes.values())
    span = nice_span(100 * maximum)
    for ((x1, x2), task, label) in zip(PANELS, TASKS, ('25×25 maze', '24-bit addition, 12-column carry')):
        chart.label(x1-95, 289, label, 33, 'bold')
        chart.label(x1-95, 343, 'Complete answers correct', 25, color=TEXT)
        y = grid(chart, x1, x2, 407, 591, True)
        xs = {loops: x1 + (loops-4)/12*(x2-x1) for loops in (4, 8, 16)}
        for loops, px in xs.items():
            chart.label(px, 610, f'{loops} loops', 23, color=TEXT, anchor='mt')
        highest = dict.fromkeys(xs, 0.0)
        for recipe in ('fixed5', 'random_all'):
            vals = {loops: score(summary, task, 'large', recipe, 'exact', loops) for loops in xs}
            points = [(xs[loops], y(val)) for loops, val in vals.items()]
            chart.d.line(points, fill=COLORS[recipe], width=5)
            for px, py in points:
                chart.mark(px, py, COLORS[recipe], SHAPES[recipe], radius=7)
            for loops, val in vals.items():
                highest[loops] = max(highest[loops], val)
                if recipe == 'random_all':
                    chart.label(xs[loops], y(highest[loops])-15, f'{val:.1%}', 23, 'bold', TEAL,
                                anchor='lb' if loops == 4 else 'mb')
    chart.line(69, 668, 1531, 668)
    chart.label(70, 695, 'Exact answers gained and lost with random-depth training', 32, 'bold')
    chart.label(72, 752, '← Became wrong', 24, 'bold', LOSS)
    chart.label(398, 752, 'Became correct →', 24, 'bold', TEAL)
    chart.mark(865, 763, INK, radius=7)
    chart.label(887, 751, 'Net change with 95% interval across seeds', 24)
    for (x1, x2), task in zip(PANELS, TASKS):
        axis_x = horizontal_grid(chart, x1, x2, 810, 982, span, 999)
        for j, (start, end) in enumerate(pairs):
            py = 835 + j*57
            chart.label(x1-20, py, f'{start}→{end}', 22, 'bold', anchor='rm')
            key = (task, start, end)
            lost = changes[(*key, 'formerly_solved')]['mean']
            gained = changes[(*key, 'newly_solved')]['mean']
            chart.line(axis_x(-100*lost), py-5, axis_x(0), py-5, LOSS, 11)
            chart.line(axis_x(0), py-5, axis_x(100*gained), py-5, TEAL, 11)
            whisker(chart, axis_x, py+10, changes[(*key, 'exact')], INK)
    chart.label(800, 1053, 'Change as a percentage of all large instances', 25, anchor='mt')
    chart.save(output)


def render(summary, directory):
    directory.mkdir(parents=True, exist_ok=True)
    main_chart(summary, directory/'recipe-robustness.png')
    seed_chart(summary, directory/'paired-seed-effects.png')
    reach_chart(summary, directory/'larger-instances.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output_directory', type=Path)
    args = parser.parse_args()
    render(json.loads(args.summary.read_text()), args.output_directory)
