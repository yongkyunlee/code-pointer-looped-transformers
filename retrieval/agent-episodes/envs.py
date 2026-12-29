"""The deterministic tool environment for A1. Pure Python, no model code.

An episode exposes this protocol:
  ep.prompt              text the model reads first; it ends right before the first call
  ep.candidates()        list of (call_text, call) legal now; call is a tuple (tool, *args)
  ep.step(call)          executes the call, returns (result_text, done)
  ep.summary()           dict of outcome measures
A turn in the transcript is "Call: <call_text>\nResult: <result_text>\n". The model is scored on
the call it picks after "Call:" from the candidate list (grammar-constrained decoding).
"""
import json
import random

CALL = "Call:"
A1_DISTRACTORS = (0, 4)     # distractor records returned beside the true one


def js(obj):
    return json.dumps(obj, ensure_ascii=False)


def fmt(tool, *args):
    return f"{tool}({', '.join(json.dumps(a, ensure_ascii=False) if isinstance(a, str) else str(a) for a in args)})"


class Episode:
    """Shared bookkeeping: transcript text, call log, call budget."""
    budget = 4

    def __init__(self):
        self.calls, self.results, self.done, self.success = [], [], False, False

    def turn_text(self, call, result):
        return f" {fmt(*call)}\nResult: {result}\n"

    def step(self, call):
        assert not self.done
        result, done = self.execute(call)
        self.calls.append(call)
        self.results.append(result)
        if not done and len(self.calls) >= self.budget:
            done = True
        self.done = done
        return result, done

    def transcript(self):
        return self.prompt + "".join(f"{self.turn_text(c, r)}{CALL}" for c, r in zip(self.calls, self.results))


# --------------------------------------------------------------------------- A1: search agent
A1_HEADER = """You are a research agent. Answer the task by calling one tool per line.
Tools:
search_person(name): returns matching person records
search_country(name): returns matching country records
search_year(year): returns matching year records
answer(text): gives the final answer and ends the task

"""


def norm(s):
    return " ".join(str(s).lower().replace(".", "").split())


class A1KB:
    def __init__(self, data):
        self.persons, self.countries, self.years = data["persons"], data["countries"], data["years"]

    def table(self, tool):
        return {"search_person": self.persons, "search_country": self.countries, "search_year": self.years}[tool]


class A1Episode(Episode):
    budget = 4

    def __init__(self, kb, item, d, seed, history=(), person_override=None, extra=()):
        super().__init__()
        self.kb, self.item, self.d, self.rng = kb, item, d, random.Random(seed)
        self.person_override = person_override
        self.extra_entities = list(extra)
        self.prompt = A1_HEADER + item["demo"] + f"Task: {item['question']}\n{CALL}"
        for call, result in history:            # gold history for scored decision points
            self.calls.append(call)
            self.results.append(result)

    def record(self, tool, key):
        if tool == "search_person" and key == self.item["person"] and self.person_override is not None:
            return self.person_override
        rec = dict(self.kb.table(tool)[key])
        return rec

    def search(self, tool, key):
        table = self.kb.table(tool)
        if key not in table:
            return js({"error": f"no match for {key}"})
        pool = sorted(k for k in table if k != key)
        others = self.rng.sample(pool, self.d)
        recs = [self.record(tool, key)] + [dict(table[k]) for k in others]
        self.rng.shuffle(recs)
        return js(recs)

    def execute(self, call):
        tool, arg = call
        if tool == "answer":
            self.success = norm(arg) in {norm(a) for a in self.item["answers"]}
            return js({"status": "submitted"}), True
        return self.search(tool, arg), False

    def entities(self):
        ents = [self.item["person"], *self.extra_entities]
        for res in self.results:
            try:
                obj = json.loads(res)
            except json.JSONDecodeError:
                continue
            for rec in obj if isinstance(obj, list) else [obj]:
                for k, v in rec.items():
                    if k != "error":
                        ents.append(str(v))
        for call in self.calls:
            ents.append(str(call[1]))
        seen, out = set(), []
        for e in ents:
            if e and e not in seen:
                seen.add(e)
                out.append(e)
        return out

    def candidates(self):
        ents = self.entities()
        return [(fmt(t, e), (t, e)) for t in ("search_person", "search_country", "search_year", "answer")
                for e in ents]

    def summary(self):
        return dict(success=self.success, calls=len(self.calls), tools=[c[0] for c in self.calls])


def a1_points(kb, item, d, seed):
    """Scored decision points with gold histories. Returns list of dicts (name, episode, gold, extra)."""
    rng = random.Random(seed)
    person, bridge, btool = item["person"], item["bridge"], item["bridge_tool"]
    table = kb.table(btool)
    rand_bridges = rng.sample(sorted(k for k in table if k != bridge), 2)
    extra = [bridge, *rand_bridges]
    pts = []

    def ep(history=(), override=None, ex=extra):
        return A1Episode(kb, item, d, seed, history=history, person_override=override, extra=ex)

    # D0: first call
    pts.append(dict(name="D0", ep=ep(), gold=("search_person", person)))
    # D1: follow-up after the person record
    probe = ep()
    r1 = probe.search("search_person", person)
    pts.append(dict(name="D1", ep=ep([(("search_person", person), r1)]), gold=(btool, bridge)))
    # D2: person record already holds the answer
    rec = dict(kb.persons[person])
    rec[f"{item['bridge_field']}_{item['field']}"] = item["answer"]
    probe = ep(override=rec)
    r2 = probe.search("search_person", person)
    pts.append(dict(name="D2", ep=ep([(("search_person", person), r2)], override=rec), gold=("answer", item["answer"])))
    # D3: final answer after the bridge record
    probe = ep()
    r3 = probe.search(btool, bridge)
    pts.append(dict(name="D3", ep=ep([(("search_person", person), r1), ((btool, bridge), r3)]),
                    gold=("answer", item["answer"])))
    # E: recover from a misspelled first search
    miss = item["misspelled"]
    pts.append(dict(name="E", ep=ep([(("search_person", miss), js({"error": f"no match for {miss}"}))]),
                    gold=("search_person", person)))
    # CF: counterfactual bridge in the person record; the true bridge stays a candidate
    cf = item["cf_bridge"]
    rec = dict(kb.persons[person])
    rec[item["bridge_field"]] = cf
    probe = ep(override=rec)
    rcf = probe.search("search_person", person)
    pts.append(dict(name="CF", ep=ep([(("search_person", person), rcf)], override=rec), gold=(btool, cf),
                    memory=(btool, bridge)))
    return pts


# --------------------------------------------------------------------------- shortcut policies
def random_policy(ep, rng):
    return rng.choice(ep.candidates())[1]


def run_policy(ep, policy, rng):
    while not ep.done:
        ep.step(policy(ep, rng))
    return ep.summary()
