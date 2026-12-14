"""Frozen interventions. Layer bounds are zero-based, with the stop excluded."""
RULES = {
    "middle6": (6, 12),
    "last2": (14, 16),
    "last6": (10, 16),
    "middle1": (8, 9),
    "middle2": (8, 10),
    "llama4": (4, 10),
}
PASSES = (1, 2, 4, 8, 16, 32, 64, 128)
BUDGETS = tuple(6 * (depth - 1) for depth in PASSES)


def added_calls(rule, depth):
    start, stop = RULES[rule]
    return (stop - start) * (depth - 1)


def depths(rule):
    start, stop = RULES[rule]
    width = stop - start
    assert all(budget % width == 0 for budget in BUDGETS)
    return tuple(sorted(set(PASSES) | {1 + budget // width for budget in BUDGETS}))
