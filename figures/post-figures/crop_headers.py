"""Copy experiment figures into the post without their drawn title and subtitle.

The experiment figures keep their headers for the walkthrough. The post says in prose what each
figure shows, so its copies start at the first content below the header.

    ~/.venvs/loop-mac/bin/python experiments/loop-transformer/post-figures/crop_headers.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent.parent / "posts" / "2026" / "images" / "40_loop_transformers"
MARGIN = 36  # pixels of background above the first content row

# post name: (source figure, last pixel row of the header in the source)
FIGURES = {
    "13_layer_choice.png": ("regular-layer-choice/layer-choice.png", 150),
    "14_repeat_control.png": ("repeat-control/repeat-control.png", 185),
    "19_nanbeige_depth_limit.png": ("nanbeige-passes/results/depth-limit.png", 192),
    "24_reread_growth.png": ("reread-intervention/growth.png", 118),
    "26_life_fair.gif": ("life-fair/life-fair.gif", 132),
    "31_life_seed_analysis.png": ("life-seed-analysis/life-seed-analysis.png", 38),
    "32_tracing_attention.png": ("tracing-inside/tracing-attention.png", 70),
    "23_question_swap.png": ("post-figures/question-swap.png", 134),
    "39_moe_settle.png": ("post-figures/moe-settle.png", 135),
    "40_moe_freeze.png": ("post-figures/moe-freeze.png", 139),
}



def strip_header(frame, header_end):
    """Cut everything through header_end, then keep MARGIN pixels of background above the content."""
    frame = frame.convert("RGB")
    body = frame.crop((0, header_end + 1, frame.width, frame.height))
    rgb = np.asarray(body).astype(int)
    background = tuple(int(v) for v in rgb[0, 0])
    content = (np.abs(rgb - rgb[0, 0]).max(axis=2) > 12).any(axis=1)
    first = int(np.argmax(content)) if content.any() else 0
    out = Image.new("RGB", (body.width, body.height - first + MARGIN), background)
    out.paste(body.crop((0, first, body.width, body.height)), (0, MARGIN))
    return out


def main():
    for name, (source, header_end) in FIGURES.items():
        image = Image.open(ROOT / source)
        if name.endswith(".gif"):
            frames, durations = [], []
            for frame in ImageSequence.Iterator(image):
                durations.append(frame.info.get("duration", 100))
                frames.append(strip_header(frame, header_end))
            frames[0].save(OUT / name, save_all=True, append_images=frames[1:], duration=durations,
                           loop=image.info.get("loop", 0), optimize=False)
        else:
            strip_header(image, header_end).save(OUT / name)
        print(f"{name}: header through row {header_end} removed from {source}")


if __name__ == "__main__":
    main()
