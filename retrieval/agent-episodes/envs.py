"""Three deterministic tool environments for A1-A3. Pure Python, no model code.

Every environment exposes the same episode protocol:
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


# --------------------------------------------------------------------------- A2: lookup chains
A2_TYPES = ["customer", "account", "region", "zone", "site"]
A2_EXTRA = {"order": ("sku", ["K-12", "M-40", "T-07", "R-55", "B-31", "V-18"]),
            "customer": ("name", ["Lena", "Omar", "Ruth", "Ivan", "Mei", "Tomas", "Ada", "Kofi"]),
            "account": ("tier", ["gold", "silver", "basic", "trial"]),
            "region": ("name", ["Tasman", "Prairie", "Delta", "Coast", "Uplands", "Basin"]),
            "zone": ("label", ["Z-north", "Z-south", "Z-east", "Z-west", "Z-core"]),
            "site": ("city", ["Leeds", "Porto", "Brno", "Graz", "Lyon", "Turku"])}
A2_HEADER = """You are a shipping agent. Book the requested shipment. Call one tool per line.
Tools:
get_order(order_id), get_customer(customer_id), get_account(account_id), get_region(region_id),
get_zone(zone_id), get_site(site_id): return the record with that id
book_shipment(order_id, depot_id): books the order from a depot; the depot must be the one its record chain leads to
escalate(): gives up

"""


def a2_chain(rng, ids, h):
    """Records order -> t1 -> ... -> depot. Returns (order_id, depot_id, records list in chain order)."""
    types = ["order"] + A2_TYPES[:h - 1]
    keys = [ids.pop() for _ in types] + [ids.pop()]
    recs = []
    for i, t in enumerate(types):
        f, pool = A2_EXTRA[t]
        rec = {f"{t}_id": keys[i], f: rng.choice(pool)}
        nxt = types[i + 1] if i + 1 < len(types) else "depot"
        rec[f"{nxt}_id"] = keys[i + 1]
        recs.append((t, rec))
    return keys[0], keys[-1], recs


def a2_records_text(recs):
    return "Known records:\n" + ("".join(js(r) + "\n" for _, r in recs) if recs else "(none)\n")


class A2Episode(Episode):
    def __init__(self, h, m, seed, chains=4, demo=True):
        super().__init__()
        rng = random.Random(seed)
        self.h, self.m = h, m
        ids = rng.sample(range(100, 1000), chains * (h + 1) + 10)
        self.db, known, self.target_chain = {}, [], None
        for c in range(chains):
            order, depot, recs = a2_chain(rng, ids, h)
            for t, r in recs:
                self.db[(t, r[f"{t}_id"])] = r
            known += recs[:h - m]
            if c == 0:
                self.order, self.depot, self.target_chain = order, depot, recs
        rng.shuffle(known)
        self.known_keys = {(t, r[f"{t}_id"]) for t, r in known}
        self.budget = h + 3
        self.prompt = A2_HEADER + (A2_DEMO if demo else "") + a2_records_text(known) + \
            f"Task: Book a shipment for order {self.order}.\n{CALL}"
        self.booked_first = None
        self.redundant = self.premature = 0

    def execute(self, call):
        tool = call[0]
        if tool == "escalate":
            return js({"status": "escalated"}), True
        if tool == "book_shipment":
            o, dep = call[1], call[2]
            have_last = (self.target_chain[-1][0], self.target_chain[-1][1][f"{self.target_chain[-1][0]}_id"]) in \
                self.known_keys
            if not have_last:
                self.premature += 1
            ok = o == self.order and dep == self.depot
            if self.booked_first is None:
                self.booked_first = ok
            if ok:
                self.success = True
                return js({"status": "booked"}), True
            return js({"error": "rejected: depot does not serve this order"}), False
        t = tool[4:]
        key = (t, call[1])
        if key in self.known_keys:
            self.redundant += 1
        if key not in self.db:
            return js({"error": f"no {t} {call[1]}"}), False
        self.known_keys.add(key)
        return js(self.db[key]), False

    def seen_ids(self):
        text = self.transcript()
        out = {}
        for t in ["order"] + A2_TYPES + ["depot"]:
            vals = set()
            for (tt, k), r in self.db.items():
                for f, v in r.items():
                    if f == f"{t}_id" and f'"{f}": {v}' in text:
                        vals.add(v)
            out[t] = sorted(vals)
        out["order"] = sorted(set(out["order"]) | {self.order})
        return out

    def candidates(self):
        ids = self.seen_ids()
        cands = [(fmt(f"get_{t}", i), (f"get_{t}", i)) for t in ["order"] + A2_TYPES for i in ids[t]]
        cands += [(fmt("book_shipment", o, d), ("book_shipment", o, d)) for o in ids["order"] for d in ids["depot"]]
        cands.append((fmt("escalate"), ("escalate",)))
        return cands

    def summary(self):
        return dict(success=self.success, first_booking=self.booked_first, calls=len(self.calls),
                    redundant=self.redundant, premature=self.premature, h=self.h, m=self.m,
                    min_calls=self.m + 1)


def _a2_demo():
    ep = A2Episode(2, 1, seed=99991, chains=2, demo=False)
    lines = a2_records_text([(t, r) for t, r in ep.target_chain[:1]]) + f"Task: Book a shipment for order {ep.order}.\n"
    t, r = ep.target_chain[1]
    lines += f"Call: {fmt('get_' + t, r[t + '_id'])}\nResult: {js(r)}\n"
    lines += f"Call: {fmt('book_shipment', ep.order, ep.depot)}\nResult: {js({'status': 'booked'})}\n\n"
    return "Example:\n" + lines


A2_DEMO = ""
A2_DEMO = _a2_demo()


# --------------------------------------------------------------------------- A3: warehouse
A3_DEPOTS = ["north", "south", "east", "west"]
A3_SKUS = ["bolt", "gear", "valve", "hinge", "cable", "pump", "fan", "lamp"]
A3_HEADER = """You are a warehouse agent. Ship every open order, then call done(). Call one tool per line.
Depots: north, south, east, west. Stock goes down after every shipment.
Tools:
list_orders(): returns the open order ids
get_order(order_id): returns the order's sku and quantity
get_stock(sku): returns the current stock of the sku at each depot
ship(order_id, depot): ships the whole order from one depot
done(): ends the task

"""


class A3Episode(Episode):
    def __init__(self, T, seed, demo=True, thinking=False):
        super().__init__()
        rng = random.Random(seed)
        self.T, self.thinking = T, thinking
        ids = rng.sample(range(100, 1000), T)
        skus = rng.sample(A3_SKUS, (T + 1) // 2)
        self.orders, self.stock = {}, {s: {} for s in skus}
        for i in range(0, T, 2):
            s = skus[i // 2]
            pair = ids[i:i + 2]
            qs = [rng.randint(2, 6) for _ in pair]
            for o, q in zip(pair, qs):
                self.orders[o] = dict(order_id=o, sku=s, qty=q)
            depots = rng.sample(A3_DEPOTS, 4)
            top = max(qs)
            levels = [top + 1, top, 1, 0] if len(pair) == 2 else [qs[0] + 2, qs[0], 1, 0]
            self.stock[s] = {dep: lvl for dep, lvl in zip(depots, levels)}
        self.stock = {s: {d: v[d] for d in A3_DEPOTS} for s, v in self.stock.items()}
        self.open = list(ids)
        self.budget = 4 * T + 4
        self.errors, self.recovered, self.error_steps = 0, 0, []
        demo_text = (A3_DEMO_THINK if thinking else A3_DEMO) if demo else ""
        self.prompt = A3_HEADER + demo_text + f"Task: Ship all open orders.\n{'Thought:' if thinking else CALL}"
        self.shipped = []

    def execute(self, call):
        tool = call[0]
        if tool == "done":
            self.success = not self.open and self.errors_unresolved() == 0
            return js({"status": "ended", "open_orders": len(self.open)}), True
        if tool == "list_orders":
            return js({"open_orders": list(self.open)}), False
        if tool == "get_order":
            o = self.orders.get(call[1])
            return (js(o) if o else js({"error": f"no order {call[1]}"})), False
        if tool == "get_stock":
            s = self.stock.get(call[1])
            return (js({"sku": call[1], **s}) if s else js({"error": f"no sku {call[1]}"})), False
        if tool == "ship":
            o, dep = call[1], call[2]
            if o not in self.open:
                self._err()
                return js({"error": f"order {o} is not open"}), False
            rec = self.orders[o]
            if self.stock[rec["sku"]][dep] < rec["qty"]:
                self._err()
                return js({"error": f"not enough {rec['sku']} at {dep}"}), False
            self.stock[rec["sku"]][dep] -= rec["qty"]
            self.open.remove(o)
            self.shipped.append(o)
            return js({"status": "shipped", "order_id": o}), False
        raise ValueError(call)

    def errors_unresolved(self):
        return 0

    def _err(self):
        self.errors += 1
        self.error_steps.append(len(self.calls))

    def seen(self):
        text = self.transcript()
        orders = [o for o in self.orders if str(o) in text]
        skus = [s for s in self.stock if f'"{s}"' in text]
        return orders, skus

    def candidates(self):
        orders, skus = self.seen()
        c = [(fmt("list_orders"), ("list_orders",))]
        c += [(fmt("get_order", o), ("get_order", o)) for o in orders]
        c += [(fmt("get_stock", s), ("get_stock", s)) for s in skus]
        c += [(fmt("ship", o, d), ("ship", o, d)) for o in orders for d in A3_DEPOTS]
        c.append((fmt("done"), ("done",)))
        return c

    def summary(self):
        # recovery: the call right after an error is a stock check or a successful ship of that order
        rec = 0
        for i in self.error_steps:
            if i + 1 < len(self.calls):
                nxt, res = self.calls[i + 1], self.results[i + 1]
                if nxt[0] == "get_stock" or (nxt[0] == "ship" and '"shipped"' in res):
                    rec += 1
        return dict(success=self.success, calls=len(self.calls), T=self.T, shipped=len(self.shipped),
                    errors=self.errors, recovered_next=rec, min_calls=3 * self.T + 2,
                    stopped_early=bool(self.calls and self.calls[-1][0] == "done" and self.open),
                    no_stop=bool(not self.calls or self.calls[-1][0] != "done"))


def _a3_demo(thinking):
    ep = A3Episode(1, seed=77771, demo=False)
    o = ep.open[0]
    s = ep.orders[o]["sku"]
    best = max(A3_DEPOTS, key=lambda d: ep.stock[s][d])
    thoughts = ["I need the open orders.", f"Order {o} is open. I need its sku and quantity.",
                f"I need the stock of {s}.", f"{best} has enough {s} for order {o}.", "No orders are left."]
    steps = [("list_orders",), ("get_order", o), ("get_stock", s), ("ship", o, best), ("done",)]
    text = "Example:\nTask: Ship all open orders.\n"
    for th, call in zip(thoughts, steps):
        res, _ = ep.step(call)
        text += (f"Thought: {th}\n" if thinking else "") + f"Call: {fmt(*call)}\nResult: {res}\n"
    return text + "\n"


A3_DEMO = _a3_demo(False)
A3_DEMO_THINK = _a3_demo(True)


# --------------------------------------------------------------------------- shortcut policies
def random_policy(ep, rng):
    return rng.choice(ep.candidates())[1]


def run_policy(ep, policy, rng):
    while not ep.done:
        ep.step(policy(ep, rng))
    return ep.summary()
