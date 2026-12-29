"""Write corpus.jsonl, the questions of ../stopping-rule with one space after "Answer:"."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "stopping-rule" / "corpus.jsonl"


def build():
    rows = [json.loads(line) for line in FIRST.read_text().splitlines()]
    assert all(row["prompt"].endswith("\nAnswer:") for row in rows)
    return "".join(json.dumps({**row, "prompt": row["prompt"] + " "}) + "\n" for row in rows)


if __name__ == "__main__":
    (HERE / "corpus.jsonl").write_text(build())
