"""Alternate compositions, regenerated alongside the selected figures."""
from figures import Canvas, INK, MUTED, PAD, PLUM, TEAL, W


def slope_study(data, path):
    c = Canvas(514)
    c.text(PAD, 32, "Performance after extra passes", 38, bold=True)
    maze, lang = data["maze"], data["language"]
    c.text(PAD, 91, "Each line joins the trained setting and the extended setting.", 23, MUTED)
    maze_lines, prompt_lines = [], []
    for key, label, color in (("looped", "Looped", TEAL), ("regular", "Regular", PLUM)):
        m = maze[key]
        maze_lines.append((label, m["native"], m["extended"], f"{m['extended']:.3f}", color))
    for key, label, color in (("ouro", "Ouro", TEAL), ("qwen", "Qwen", PLUM)):
        m, total = lang[key], lang["n_prompts"]
        prompt_lines.append((label, m["native_correct"]/total, m["extended_correct"]/total,
                             f"{m['extended_correct']}/{total}", color))
    panels = [("Maze path F1", maze_lines), ("Fraction of prompts correct", prompt_lines)]
    for x, (title, models) in zip((62, 540), panels):
        c.text(x, 157, title, 24, bold=True)
        for tick in (0, 1):
            c.line(x, 392-170*tick, x+204, 392-170*tick)
        for name, start, end, endpoint_label, color in models:
            a, b = 392-170*start, 392-170*end
            c.line(x, a, x+204, b, color, 3)
            c.dot(x, a, 5, color)
            c.dot(x+204, b, 5, color)
            c.text(x+217, b, f"{name}  {endpoint_label}", 21, color, anchor="lm")
        c.text(x, 425, "Trained", 20)
        c.text(x+204, 425, "Extended", 20, anchor="mt")
    c.line(PAD, 463, W-PAD, 463)
    c.text(PAD, 477, "The regular models had never trained with layer repetition.", 21, MUTED)
    c.save(path)


def seed_matrix(data, path):
    c = Canvas(571)
    c.text(PAD, 32, "Early agreement within each passage panel", 37, bold=True)
    c.text(PAD, 90, "Early top token matches the final top token, averaged by passage.", 22, MUTED)
    for i, seed in enumerate(data["seeds"]):
        c.text(340+144*i, 163, f"Seed {seed}", 21, anchor="mt")
    for j, key in enumerate(("retro", "dense", "ouro", "qwen")):
        row, y = data["models"][key], 214+72*j
        c.text(PAD, y+17, row["label"], 24, bold=True)
        for i, seed in enumerate(data["seeds"]):
            rate = row["by_seed"][str(seed)]
            # Sequential intensity shows the rate independently of the architecture label.
            shade = tuple(round(246-v*rate) for v in (184, 139, 125))
            x = 340+144*i
            c.rect(x-65, y, 130, 58, shade)
            c.text(x, y+29, f"{rate:.1%}", 24, "#ffffff" if rate > 0.65 else INK,
                   bold=True, anchor="mm")
    c.line(PAD, 508, W-PAD, 508)
    c.text(PAD, 527, "Readouts differ. The regular models skip the layers after the measured state.", 21, MUTED)
    c.save(path)


def alternatives(data, directory):
    slope_study(data, directory / "depth-slope-study.png")
    seed_matrix(data["readouts"], directory / "agreement-seed-study.png")
