"""Fixed maze fixtures and strict scoring for the Inkling loop-depth comparison."""

import re
import sys
from pathlib import Path

# In the checkout data.py lives one directory above this file. The standalone
# notebook embeds the same file alongside scoring.py.
if (Path(__file__).resolve().parents[1] / "data.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import FLOOR, GOAL, START, WALL, make_maze


MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
SYMBOLS = {WALL: "#", FLOOR: ".", START: "S", GOAL: "G"}


def make_boards(split):
    """Return the original test IDs 0..15, or the separate pilot ID 0, per size."""
    count = {"test": 16, "pilot": 1}[split]
    boards = []
    for size in (9, 17):
        for index in range(count):
            maze = make_maze(size, split, index, seed=0)
            point = maze.start
            route = []
            path = [list(point)]
            while point != maze.goal:
                y, x = point
                for move, (dy, dx) in MOVES.items():
                    neighbor = (y + dy, x + dx)
                    if maze.path[neighbor] and maze.distance[neighbor] == len(route) + 1:
                        point = neighbor
                        route.append(move)
                        path.append(list(point))
                        break
                else:
                    raise ValueError("Reference path mask and distances disagree")
            boards.append({
                "size": size, "index": index, "split": split,
                "ascii": "\n".join("".join(SYMBOLS[cell] for cell in row) for row in maze.grid),
                "start": list(maze.start), "goal": list(maze.goal),
                "shortest_route": "".join(route), "path": path,
            })
    return boards


def score_route(board, content):
    """Replay the full final-answer string. Score unique visited cells, including S."""
    route = content.strip() if isinstance(content, str) else ""
    y, x = board["start"]
    visited = [[y, x]]
    result = {
        "status": "malformed", "route": None, "exact": 0, "f1": 0.0, "invalid": 1,
        "visited": visited, "legal_prefix_steps": 0, "illegal_step": None, "illegal_target": None,
    }
    if not re.fullmatch("[UDLR]+", route):
        return result

    result["route"] = route
    grid = board["ascii"].splitlines()
    for step, move in enumerate(route, 1):
        dy, dx = MOVES[move]
        y, x = y + dy, x + dx
        if not (0 <= y < len(grid) and 0 <= x < len(grid[y])) or grid[y][x] == "#":
            result.update(status="illegal", illegal_step=step, illegal_target=[y, x])
            return result
        visited.append([y, x])
        result["legal_prefix_steps"] = step

    truth = {tuple(point) for point in board["path"]}
    cells = {tuple(point) for point in visited}
    exact = [y, x] == board["goal"] and len(route) == len(board["shortest_route"])
    if exact:
        status = "exact"
    elif [y, x] == board["goal"]:
        status = "detour"
    else:
        status = "off_goal"
    result.update(status=status, exact=int(exact), invalid=0,
                  f1=2 * len(truth & cells) / (len(truth) + len(cells)))
    return result
