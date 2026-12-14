"""Reproducible four-neighbor maze, intervention and island test sets."""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import random

import numpy as np


WALL, FLOOR, START, GOAL = range(4)
STEPS = ((-1, 0), (0, -1), (0, 1), (1, 0))


@dataclass
class Maze:
    grid: np.ndarray
    path: np.ndarray
    distance: np.ndarray
    start: tuple
    goal: tuple
    neck_length: int = 0


def _rng(task, size, split, index, seed):
    key = json.dumps([task, size, split, index, seed], separators=(",", ":"))
    digest = hashlib.blake2b(key.encode(), digest_size=16).digest()
    return random.Random(int.from_bytes(digest, "little"))


def _distance(grid, start):
    distance = np.full(grid.shape, -1, dtype=np.int32)
    distance[start] = 0
    queue = deque([start])
    # Every fixture has a closed outer border. Reachable cells are interior.
    while queue:
        row, col = queue.popleft()
        next_distance = int(distance[row, col]) + 1
        for dy, dx in STEPS:
            point = (row + dy, col + dx)
            if grid[point] and distance[point] == -1:
                distance[point] = next_distance
                queue.append(point)
    return distance


def _solve(grid, start, goal, neck_length=0):
    distance = _distance(grid, start)
    path = np.zeros(grid.shape, dtype=bool)
    point = goal
    if distance[goal] >= 0:
        path[point] = True
        while point != start:
            row, col = point
            previous = int(distance[point]) - 1
            point = next((row + y, col + x) for y, x in STEPS
                         if distance[row + y, col + x] == previous)
            path[point] = True
    return Maze(grid, path, distance, start, goal, neck_length)


def _tree(size, rng):
    if size < 5 or size % 2 == 0:
        raise ValueError("Maze size must be odd and at least 5.")
    side = (size - 1) // 2
    grid = np.zeros((size, size), dtype=np.int64)
    grid[1:-1:2, 1:-1:2] = FLOOR
    edges = []
    for i in range(side * side):
        row, col = divmod(i, side)
        if row:
            edges.append((i, i - side, 2 * row, 2 * col + 1))
        if col:
            edges.append((i, i - 1, 2 * row + 1, 2 * col))
    rng.shuffle(edges)
    parent = list(range(side * side))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, row, col in edges:
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
            grid[row, col] = FLOOR
    points = [(2 * row + 1, 2 * col + 1)
              for row in range(side) for col in range(side)]
    start, goal = rng.sample(points, 2)
    grid[start], grid[goal] = START, GOAL
    return _solve(grid, start, goal)


def make_maze(size, split, index, seed=0):
    """Randomized Kruskal spanning tree, with distinct uniformly sampled rooms."""
    return _tree(size, _rng("maze-v1", size, split, index, seed))


def batch(size, split, start, count, seed=0):
    mazes = [make_maze(size, split, i, seed) for i in range(start, start + count)]
    return np.stack([maze.grid for maze in mazes]), np.stack([maze.path for maze in mazes])


def make_wall_drop(size, split, index, seed=0):
    """Close one shortcut, leaving a longer, unique route between the same markers."""
    rng = _rng("wall-drop-v1", size, split, index, seed)
    # Draw a fresh tree if the endpoints have no shortcut with a strict gain.
    while True:
        after = _tree(size, rng)
        from_goal = _distance(after.grid, after.goal)
        candidates = []
        for y in range(1, size - 1):
            for x in range(1, size - 1):
                if after.grid[y, x] or y % 2 == x % 2:
                    continue
                dy, dx = (1, 0) if y % 2 == 0 else (0, 1)
                a, b = (y - dy, x - dx), (y + dy, x + dx)
                shortcut = min(after.distance[a] + from_goal[b],
                               after.distance[b] + from_goal[a]) + 2
                if shortcut < after.distance[after.goal]:
                    candidates.append((y, x))
        if candidates:
            drop = rng.choice(candidates)
            grid = after.grid.copy()
            grid[drop] = FLOOR
            return _solve(grid, after.start, after.goal), after, drop


def make_island(size, split, index, seed=0):
    """Paired irregular islands joined by a one-cell-wide neck, cut on odd IDs.

    neck_length counts the corridor cells between the edges of the two rooms
    before the cut. Each pair uses the same islands, endpoints and orientation.
    """
    if size < 9:
        raise ValueError("Island size must be at least 9.")
    rng = _rng("islands-v1", size, split, index // 2, seed)
    left = rng.randint(2, (size - 3) // 2)
    right = rng.randint((size + 1) // 2, size - 3)
    row = rng.randint(2, size - 3)
    grid = np.zeros((size, size), dtype=np.int64)
    for x in list(range(1, left + 1)) + list(range(right, size - 1)):
        top = rng.randint(1, row - 1)
        bottom = rng.randint(row + 1, size - 2)
        grid[top:bottom + 1, x] = FLOOR
    grid[row, left + 1:right] = FLOOR
    cut = rng.randint(left + 1, right - 1)
    if index % 2:
        grid[row, cut] = WALL
    start_y, start_x = rng.choice(np.argwhere(grid[:, 1:left + 1]).tolist())
    goal_y, goal_x = rng.choice(np.argwhere(grid[:, right:-1]).tolist())
    grid[start_y, start_x + 1] = START
    grid[goal_y, goal_x + right] = GOAL
    grid = np.rot90(grid, rng.randrange(4))
    if rng.randrange(2):
        grid = np.fliplr(grid)
    grid = grid.copy()
    start = tuple(np.argwhere(grid == START)[0])
    goal = tuple(np.argwhere(grid == GOAL)[0])
    return _solve(grid, start, goal, right - left - 1)
