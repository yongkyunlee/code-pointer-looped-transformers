"""Pilot the answer format, lock the protocol, then run the paired Kaggle sweep."""

import hashlib
import json
from pathlib import Path
import shutil

from report import write_report
from runtime import prepare_runtime, reply, server, request_payload
from scoring import make_boards, score_route


OUT = Path("/kaggle/working/inkling-sweep")
CACHE = Path("/kaggle/temp/inkling-runtime")
KAGGLE_URL = "https://www.kaggle.com/code/yongkyunlee/frozen-inkling-maze-depth-sweep"
TOKEN_BUDGET = 768
PROMPTS = (
    "Solve the last maze. Move one square per letter: U up, D down, L left, R right. "
    "S is the start, G is the goal, # is a wall, and . is open. Use the fewest moves. "
    "Return just the uppercase letters of the route as one string.\n\n"
    "Example maze:\n#####\n#S#.#\n#.#G#\n#...#\n#####\n"
    "Example answer:\nDDRRU\n\nMaze to solve:\n{ascii}\n\nAnswer:",
    "Find the shortest route from S to G in this maze. # is a wall and . is open. "
    "Move one cell at a time: U = up the page, D = down, L = left, R = right. "
    "Reply with only one unbroken string of uppercase move letters, with no spaces, "
    "punctuation or explanation.\n\n{ascii}",
    "Maze:\n{ascii}\n\nWalk from S to G using the fewest moves. You may cross . cells "
    "but never # walls. U means one row up, D one row down, L one column left, and "
    "R one column right. Return the move sequence alone, e.g. UURD. Use only U, D, L, R.",
)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def collect(url, depth, template, board, stream):
    prompt = template.format(ascii=board["ascii"])
    response = reply(url, prompt, max_tokens=TOKEN_BUDGET)
    row = {key: board[key] for key in ("size", "split", "index")}
    row.update(depth=depth, prompt=prompt, prompt_sha256=digest(prompt), response=response)
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()
    return response["choices"][0]["message"]["content"]


def pilot(runtime):
    boards = make_boards("pilot")
    candidates = []
    with server(runtime, 3, OUT / "logs" / "pilot") as url, (OUT / "pilot.jsonl").open("x") as stream:
        for number, template in enumerate(PROMPTS, 1):
            passed = 0
            for board in boards:
                answer = collect(url, 3, template, board, stream)
                status = score_route(board, answer)["status"]
                passed += status != "malformed"
                print(f"Pilot prompt {number}, size {board['size']}: {status}, reply={answer!r}", flush=True)
            candidates.append(passed)
            if passed == len(boards):
                break
    selected = candidates.index(max(candidates))
    if candidates[selected] == 0:
        raise RuntimeError("Neither pilot prompt produced any response in the required format.")
    return PROMPTS[selected], candidates, selected


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # The initial format pilot spent its entire budget in the thinking channel.
    # Keep the earlier replies if this is the original Kaggle session.
    for previous, name in (("inkling", "pilot-initial"), ("inkling-final", "pilot-prefill")):
        previous_pilot = OUT.parent / previous / "pilot.jsonl"
        if previous_pilot.exists():
            shutil.copyfile(previous_pilot, OUT / f"{name}.jsonl")
    runtime = prepare_runtime(CACHE)
    write_json(OUT / "runtime.json", runtime)
    template, passes, selected = pilot(runtime)
    protocol = {
        "model": "ggml-org/TML-d24-varloop-research-GGUF:IQ4_NL",
        "prompt_template": template, "prompt_sha256": digest(template),
        "request_with_prompt_placeholder": request_payload("{rendered_prompt}", TOKEN_BUDGET),
        "pilot": {"split": "pilot", "indices": [0], "sizes": [9, 17], "depth": 3,
                  "candidates": list(PROMPTS), "format_passes": passes, "selected": selected + 1,
                  "rule": "First prompt with 2/2 well-formed replies; otherwise highest format count, first on ties. Stop if no candidate gives a well-formed reply. Ignore route accuracy."},
        "test": {"split": "test", "indices": list(range(16)), "sizes": [9, 17], "seed": 0,
                 "depths": [1, 2, 3, 4, 5]},
        "data_sha256": digest(Path(__file__).with_name("data.py").read_text()),
        "invalid": "After trimming outer whitespace the final answer must match [UDLR]+. A wall or out-of-bounds move anywhere invalidates the entire route.",
        "f1": "Unique visited cells including start vs reference cells, macro-averaged. Invalid outputs receive zero. Legal off-goal walks get their observed F1.",
    }
    write_json(OUT / "protocol.json", protocol)
    print("FROZEN", json.dumps(protocol), flush=True)
    boards = make_boards("test")
    if {b["ascii"] for b in boards} & {b["ascii"] for b in make_boards("pilot")}:
        raise RuntimeError("Pilot board appeared in the held-out split.")
    write_json(OUT / "boards.json", boards)
    with (OUT / "replies.jsonl").open("x") as stream:
        for depth in protocol["test"]["depths"]:
            with server(runtime, depth, OUT / "logs" / "test") as url:
                for board in boards:
                    collect(url, depth, template, board, stream)
            print(f"Finished depth {depth}: {len(boards)} replies", flush=True)
    summary = write_report(OUT / "replies.jsonl", OUT)
    (OUT / "kaggle.md").write_text(f"[Private Kaggle notebook]({KAGGLE_URL})\n")
    print(json.dumps(summary, indent=2), flush=True)
    shutil.make_archive("/kaggle/working/inkling-results", "zip", OUT)
    print("Saved /kaggle/working/inkling-results.zip", flush=True)


if __name__ == "__main__":
    main()
