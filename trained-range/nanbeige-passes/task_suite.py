"""Matched courier prompts. w6_tasks.py is the byte-identical W6 source at
7cb82d88cf4f63c2363052391268596e94a42a95 (tasks.py). Hard tasks: CC0-1.0.

One scored action per provided tool transcript. All input actions and replies
are observations. The assistant chooses only the final booking.
"""
import itertools
import random
import re

import w6_tasks
from w6_tasks import compact, score  # Re-export the original scorer for the audit.


SEEDS = (1729, 1730, 1731, 1732)
ITEMS = 2
HARD_TASKS = ("label_swap", "ticket_join", "reservation")

RULES = {
    "label_swap": {
        "direct": "Track the requested label through both swaps in the order shown. Each swap exchanges the two labels. Read the parcel and depot from the manifest under the final label.",
        "manual": "1. Start with the label on the request.\n2. Apply each exchange in sequence. If the current label is in the pair, switch it to the other label.\n3. Find the resulting label in the manifest and take both booking IDs.",
    },
    "ticket_join": {
        "direct": "Look up the ticket's seal. Use the seal register to identify its parcel, then use the parcel map to find that parcel's depot.",
        "manual": "1. Find the requested ticket and read its seal.\n2. Find that seal and read its parcel.\n3. Find that parcel and read its depot.",
    },
    "reservation": {
        "direct": "Select the working carrier. From the offers for that carrier, keep those with enough slots for the requested load. Take the lowest numbered rank among these offers and book its parcel and depot.",
        "manual": "1. Determine the carrier to book.\n2. Discard offers for other carriers or with fewer slots than the requested load.\n3. Among the remaining offers, use the parcel and depot of the one with the smallest rank.",
    },
}

OUTPUT = {
    "direct": 'Use the checked carrier if the service check succeeds, or the other carrier if it fails. The tools are book_air(parcel, depot) and book_rail(parcel, depot). Write one JSON call on one line: {"name":"TOOL","arguments":{"parcel":INTEGER,"depot":INTEGER}}.',
    "manual": 'Carrier policy: an OK check selects the checked carrier. An error selects the alternate carrier.\nBooking tools: book_air and book_rail. Reply with a single line of JSON. Use keys "name" and "arguments". The arguments are integers named "parcel" and "depot".',
}


def turn(name, reply, **arguments):
    return {"call": {"name": name, "arguments": arguments}, "reply": reply}


def shuffled(rng, values):
    result = list(values)
    rng.shuffle(result)
    return result


def other(carrier):
    return "rail" if carrier == "air" else "air"


def hard_transcript(task, seed, item, target, error):
    """Only the service check changes between paired success/error transcripts."""
    # Only built-in integers feed the RNG, independent of hash randomization.
    rng = random.Random(64 * seed + 8 * item + HARD_TASKS.index(task))
    parcel, depot = (target["arguments"][k] for k in ("parcel", "depot"))
    carrier = target["name"].removeprefix("book_")
    # Demo IDs occupy 1..99; test IDs occupy 100..999.
    pool = range(1, 100) if seed < 0 else range(100, 1000)
    values = iter(shuffled(rng, (v for v in pool if v not in (parcel, depot))))
    if task == "label_swap":
        start, mid, end = (next(values) for _ in range(3))
        swaps = [shuffled(rng, (start, mid)), shuffled(rng, (mid, end))]
        manifest = shuffled(rng, [
            {"label": start, "parcel": next(values), "depot": next(values)},
            {"label": mid, "parcel": next(values), "depot": next(values)},
            {"label": end, "parcel": parcel, "depot": depot},
        ])
        request = f"Book the shipment that started with label {start}."
        history = [turn("read_exchanges", {"swaps": swaps}), turn("read_manifest", manifest)]
    elif task == "ticket_join":
        ticket, seal, second_ticket, second_seal, second_parcel, second_depot = (next(values) for _ in range(6))
        request = f"Book the shipment on ticket {ticket}."
        history = [
            turn("list_tickets", shuffled(rng, [{"ticket": ticket, "seal": seal}, {"ticket": second_ticket, "seal": second_seal}])),
            turn("lookup_seals", shuffled(rng, [{"seal": seal, "parcel": parcel}, {"seal": second_seal, "parcel": second_parcel}])),
            turn("map_parcels", shuffled(rng, [{"parcel": parcel, "depot": depot}, {"parcel": second_parcel, "depot": second_depot}])),
        ]
    else:
        # Ineligible offers can have ranks on either side of the gold offer.
        load = rng.randint(2, 8)
        # Counterbalance which ineligible offers outrank the best eligible one.
        pattern = (seed + item) % 4
        early = [name for bit, name in enumerate(("small", "wrong")) if pattern & (1 << bit)]
        late = [name for name in ("small", "wrong", "later") if name not in early]
        order = shuffled(rng, early) + ["first"] + shuffled(rng, late)
        ranks = dict(zip(order, sorted(rng.sample(range(1, 10), 4))))
        offers = [
            dict(carrier=carrier, slots=load - 1, rank=ranks["small"], parcel=next(values), depot=next(values)),
            dict(carrier=other(carrier), slots=load + 1, rank=ranks["wrong"], parcel=next(values), depot=next(values)),
            dict(carrier=carrier, slots=load + rng.randrange(2), rank=ranks["first"], parcel=parcel, depot=depot),
            dict(carrier=carrier, slots=load + 1, rank=ranks["later"], parcel=next(values), depot=next(values)),
        ]
        request = f"Reserve capacity for a load of {load}."
        history = [turn("list_offers", shuffled(rng, offers))]
    checked = other(carrier) if error else carrier
    history.append(turn("check_service", {
        "status": "error" if error else "ok", "code": "UNAVAILABLE" if error else "AVAILABLE",
    }, carrier=checked))
    return dict(case_id=f"s{seed}-i{item}-{task}-e{int(error)}", family="hard", task=task,
                seed=seed, item=item, dependencies=None, error=error,
                request=request, history=history, target=target)


def hard_oracle(case):
    """Resolve the booking independently from just the displayed observations."""
    key, = map(int, re.findall(r"\d+", case["request"]))
    history = {t["call"]["name"]: t["reply"] for t in case["history"]}
    check = case["history"][-1]
    carrier = check["call"]["arguments"]["carrier"]
    if check["reply"]["status"] == "error":
        carrier = other(carrier)
    if case["task"] == "label_swap":
        for left, right in history["read_exchanges"]["swaps"]:
            if key == left:
                key = right
            elif key == right:
                key = left
        chosen, = [r for r in history["read_manifest"] if r["label"] == key]
        parcel, depot = chosen["parcel"], chosen["depot"]
    elif case["task"] == "ticket_join":
        seal, = [r["seal"] for r in history["list_tickets"] if r["ticket"] == key]
        parcel, = [r["parcel"] for r in history["lookup_seals"] if r["seal"] == seal]
        depot, = [r["depot"] for r in history["map_parcels"] if r["parcel"] == parcel]
    else:
        eligible = [r for r in history["list_offers"] if r["carrier"] == carrier and r["slots"] >= key]
        chosen = min(eligible, key=lambda r: r["rank"])
        parcel, depot = chosen["parcel"], chosen["depot"]
    return {"name": "book_" + carrier, "arguments": {"parcel": parcel, "depot": depot}}


def hard_prompt(case, demos, wording, shots):
    task = case["task"]
    header = "Book a shipment. " if wording == "direct" else "Dispatch manual\n"
    sections = [header + RULES[task][wording] + "\n" + OUTPUT[wording]]
    for demo in demos[:shots]:
        sections.append(w6_tasks._transcript(demo) + " " + compact(demo["target"]))
    sections.append(w6_tasks._transcript(case))
    return "\n\n".join(sections)


def build_cases():
    """Build all 384 unique inputs in fixed order, with an oracle consistency check."""
    demos = {task: [
        hard_transcript(task, -1, item, demo["target"], demo["error"])
        for item, demo in enumerate(w6_tasks._EXAMPLES)
    ] for task in HARD_TASKS}
    for demo in itertools.chain.from_iterable(demos.values()):
        if hard_oracle(demo) != demo["target"]:
            raise ValueError("Demonstration answer disagrees with displayed observations")
    rows = []
    for seed in SEEDS:
        w6 = [dict(c, family="w6", task="courier") for c in w6_tasks.make_cases(seed, ITEMS)]
        gold = {c["item"]: c["target"] for c in w6}
        hard = [
            hard_transcript(task, seed, item, target, error)
            for item, target in gold.items() for task in HARD_TASKS for error in (False, True)
        ]
        for c in w6 + hard:
            if c["family"] == "hard" and hard_oracle(c) != c["target"]:
                raise ValueError("Hard-case answer disagrees with displayed observations")
            for wording, shots in itertools.product(w6_tasks.WORDINGS, w6_tasks.SHOTS):
                if c["family"] == "w6":
                    prompt = w6_tasks.make_prompt(c, wording, shots)
                else:
                    prompt = hard_prompt(c, demos[c["task"]], wording, shots)
                rows.append(dict(c, prompt_id=f'{c["case_id"]}-{wording}-{shots}',
                                 wording=wording, shots=shots, prompt=prompt))
    if len(rows) != 384 or len({r["prompt_id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected or duplicate courier inputs")
    return rows
