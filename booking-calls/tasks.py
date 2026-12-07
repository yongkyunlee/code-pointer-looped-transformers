"""Original synthetic courier-dispatch cases. Prompt text and generated cases: CC0-1.0."""

import json
import random


WORDINGS = ("direct", "manual")
SHOTS = (0, 2)
CARRIERS = ("air", "rail")
FIELDS = ("parcel", "depot")
INSTRUCTIONS = {
    "direct": (
        "Book a shipment. For each ID, use the number in the request if supplied; "
        "otherwise use that lookup's result. Use the checked carrier if its service "
        "check succeeds. If the check returns an error, book with the other carrier. "
        "The tools are book_air(parcel, depot) and book_rail(parcel, depot). "
        'Write one JSON call on one line: {"name":"TOOL","arguments":{"parcel":INTEGER,"depot":INTEGER}}.'
    ),
    "manual": (
        "Dispatch manual\n"
        "1. Fill parcel and depot from the customer's request. A dash means to take "
        "that ID from the corresponding lookup.\n"
        "2. Select book_air or book_rail. A successful service check selects the "
        "carrier checked; a failed service check selects the alternate carrier.\n"
        '3. Reply with a single line of JSON. Use keys "name" and "arguments". '
        'The arguments are integers named "parcel" and "depot".'
    ),
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _case(seed, item, dependencies, error, numbers, carrier, first_field):
    # Every dependency/error/wording/shot arm has the same gold object for this item.
    target_ids = dict(zip(FIELDS, numbers[:2]))
    distractors = dict(zip(FIELDS, numbers[2:]))
    from_tools = (first_field, FIELDS[1 - FIELDS.index(first_field)])[:dependencies]
    request_values = {k: "-" if k in from_tools else target_ids[k] for k in FIELDS}
    target = {"name": "book_" + carrier, "arguments": target_ids}
    request = "Book shipment. Parcel: {parcel}. Depot: {depot}.".format(**request_values)
    history = []
    for field in FIELDS:
        history.append({
            "call": {"name": "lookup_" + field, "arguments": {}},
            "reply": {field: target_ids[field] if field in from_tools else distractors[field]},
        })
    checked = CARRIERS[1 - CARRIERS.index(carrier)] if error else carrier
    history.append({
        "call": {"name": "check_service", "arguments": {"carrier": checked}},
        "reply": {"status": "error", "code": "UNAVAILABLE"} if error else {"status": "ok", "code": "AVAILABLE"},
    })
    return {
        "case_id": f"s{seed}-i{item}-d{dependencies}-e{int(error)}",
        "seed": seed, "item": item, "dependencies": dependencies, "error": error,
        "request": request, "history": history, "target": target,
    }


def make_cases(seed, n_items=1):
    """Return matched 3 × 2 cells per item. IDs are random; carriers alternate."""
    rng = random.Random(seed)
    cases = []
    for item in range(n_items):
        numbers = rng.sample(range(100, 1000), 4)
        carrier = CARRIERS[(seed + item) % 2]
        first_field = FIELDS[(seed // 2 + item) % 2]
        cases.extend(
            _case(seed, item, dependencies, error, numbers, carrier, first_field)
            for dependencies in range(3) for error in (False, True)
        )
    return cases


# Two fixed demonstrations. Single-digit IDs cannot occur in the test set.
_EXAMPLES = (
    _case(-1, 0, 1, False, [2, 4, 5, 7], "air", "parcel"),
    _case(-1, 1, 2, True, [3, 6, 1, 8], "rail", "depot"),
)


def _transcript(case):
    lines = ["Request: " + case["request"]]
    for turn in case["history"]:
        call = turn["call"]
        lines.append(f'{call["name"]}({compact(call["arguments"])}) -> {compact(turn["reply"])}')
    lines.append("Call:")
    return "\n".join(lines)


def make_prompt(case, wording="direct", shots=2):
    if shots not in SHOTS:
        raise ValueError(f"unsupported number of examples: {shots}")
    sections = [INSTRUCTIONS[wording]]
    for example in _EXAMPLES[:shots]:
        sections.append(_transcript(example) + " " + compact(example["target"]))
    sections.append(_transcript(case))
    return "\n\n".join(sections)


def score(response, target):
    """Score the complete response, ignoring only surrounding JSON whitespace."""
    duplicate_key = False

    def build_object(pairs):
        nonlocal duplicate_key
        obj = dict(pairs)
        if len(obj) != len(pairs):
            duplicate_key = True
        return obj

    def reject_constant(token):
        raise ValueError(token)

    scores = dict.fromkeys(("valid_json", "tool_name", "arguments", "exact"), False)
    try:
        call = json.loads(response, object_pairs_hook=build_object, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return scores
    scores["valid_json"] = True
    if not isinstance(call, dict) or duplicate_key:
        return scores
    args = call.get("arguments")
    scores["tool_name"] = call.get("name") == target["name"]
    scores["arguments"] = (
        isinstance(args, dict)
        and args == target["arguments"]
        and all(type(v) is int for v in args.values())
    )
    scores["exact"] = scores["tool_name"] and scores["arguments"] and call.keys() == target.keys()
    return scores
