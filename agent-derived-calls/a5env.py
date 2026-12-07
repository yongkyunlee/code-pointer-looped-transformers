"""A5 items: one forced call whose argument needs a set amount of computation over results already in the transcript.

Two parts, each in a hidden arm and a written arm. The written arm states every intermediate except the last
operation on a "Thought:" line, so one operation is left at the call.

chain  A2 lookup chains with every record known (m = 0). Legal calls: book_shipment(order, depot) for the target
       order and each depot in view. The depot is h hops from the order. Written: the chain up to the last record.
ops    A purchase task over fixed search results (5 offers, 5 sellers in 2 regions). Legal calls: buy(offer_id).
       k = 0 seller lookup, 1 cheapest, 2 cheapest in stock, 3 cheapest in stock in a region (join with sellers).
       The answer for each k differs, and each lower k's answer is a lure for the next (skipping a constraint).
Item protocol: dict(prompt=..., cands=[(text, call)], gold=call, lures={name: call}).
"""
import random

from envs import A2_HEADER, A2Episode, CALL, fmt, js

CHAIN_HS = (1, 2, 3, 4, 6)
OPS_KS = (0, 1, 2, 3)


# --------------------------------------------------------------------------- chain
def chain_thought(ep):
    return "Thought: " + " -> ".join(f"{t} {r[t + '_id']}" for t, r in ep.target_chain) + "\n"


def chain_body(ep, written):
    """Records, task and (written) thought, ending at 'Call:'."""
    text = ep.prompt[len(A2_HEADER):]
    assert text.endswith(CALL)
    return text[:-len(CALL)] + (chain_thought(ep) if written else "") + CALL


def chain_demo(written):
    ep = A2Episode(2, 0, seed=99992, chains=2, demo=False)
    call = fmt("book_shipment", ep.order, ep.depot)
    return "Example:\n" + chain_body(ep, written) + f" {call}\nResult: {js({'status': 'booked'})}\n\n"


def chain_prefix(written):
    return A2_HEADER + chain_demo(written)


def chain_item(h, seed, written):
    ep = A2Episode(h, 0, seed, demo=False)
    depots = sorted({r["depot_id"] for (t, _), r in ep.db.items() if "depot_id" in r})
    cands = [(fmt("book_shipment", ep.order, d), ("book_shipment", ep.order, d)) for d in depots]
    return dict(prompt=chain_prefix(written) + chain_body(ep, written), cands=cands,
                gold=("book_shipment", ep.order, ep.depot), lures={})


# --------------------------------------------------------------------------- ops
OPS_HEADER = """You are a purchasing agent. Buy what the task asks for. Call one tool per line.
Tools:
search_offers(item): lists offers for an item with seller, price and stock
list_sellers(): lists every seller and its region
buy(offer_id): buys one offer and ends the task

"""
PRODUCTS = ["desk lamp", "kettle", "drill", "backpack", "monitor", "blender", "headset", "router", "tent", "scale",
            "heater", "printer", "camera", "toaster", "jacket", "speaker"]
SELLERS = ["Arlo", "Brava", "Cendo", "Dovi", "Elka", "Fenna", "Gorm", "Hollis", "Ilse", "Jory", "Kalo", "Lumen",
           "Mird", "Nesta", "Orrin", "Pell"]
REGIONS = ["north", "south", "west"]


def ops_data(seed):
    """5 offers, 2 regions, with distinct answers for k = 0..3. Returns dict with offers, sellers, region, answers."""
    rng = random.Random(seed)
    product = rng.choice(PRODUCTS)
    sellers = rng.sample(SELLERS, 5)
    region, other = rng.sample(REGIONS, 2)
    ids = rng.sample(range(100, 1000), 5)
    prices = sorted(rng.sample(range(12, 99), 5))
    # roles in price order: a1 (cheapest, out of stock, in region), optional out-of-stock filler (other region),
    # a2 (in stock, other region), a3 (in stock, in region), then pricier rest; the first rest is in region and
    # in stock, so k = 3 needs the minimum, not the only match.
    gap = rng.random() < 0.5
    roles = ["a1"] + (["fill"] if gap else []) + ["a2", "a3"]
    roles += ["rest"] * (5 - len(roles))
    offers, reg = [], {}
    first_rest = True
    for i, (role, p) in enumerate(zip(roles, prices)):
        s = sellers[i]
        if role == "a1":
            stock, r = False, region
        elif role == "fill":
            stock, r = False, other
        elif role == "a2":
            stock, r = True, other
        elif role == "a3":
            stock, r = True, region
        elif first_rest:
            stock, r, first_rest = True, region, False
        else:
            stock, r = rng.random() < 0.5, rng.choice([region, other])
        reg[s] = r
        offers.append(dict(offer_id=ids[i], seller=s, price=p, in_stock=stock, role=role))
    lookup = rng.choice([o for o in offers if o["role"] == "rest"])
    answers = {0: lookup["offer_id"], 1: offers[0]["offer_id"],
               2: next(o["offer_id"] for o in offers if o["role"] == "a2"),
               3: next(o["offer_id"] for o in offers if o["role"] == "a3")}
    cheapest = lambda xs: min(xs, key=lambda o: o["price"])["offer_id"]
    assert answers[1] == cheapest(offers)
    assert answers[2] == cheapest([o for o in offers if o["in_stock"]])
    assert answers[3] == cheapest([o for o in offers if o["in_stock"] and reg[o["seller"]] == region])
    assert len(set(answers.values())) == 4
    rng.shuffle(offers)
    seller_list = [dict(seller=s, region=reg[s]) for s in sorted(reg, key=lambda _: rng.random())]
    return dict(product=product, offers=offers, sellers=seller_list, region=region, lookup_seller=lookup["seller"],
                answers=answers)


def ops_task(data, k):
    return {0: f"Buy the {data['product']} offer from seller {data['lookup_seller']}.",
            1: f"Buy the cheapest {data['product']} offer.",
            2: f"Buy the cheapest {data['product']} offer that is in stock.",
            3: f"Buy the cheapest {data['product']} offer that is in stock from a seller in the {data['region']} region."}[k]


def ops_thought(data, k):
    reg = {s["seller"]: s["region"] for s in data["sellers"]}
    pairs = lambda xs: ", ".join(f"{o['offer_id']} at {o['price']}" for o in xs)
    if k == 0:
        return f"Thought: offers from {data['lookup_seller']}: " + pairs(
            [o for o in data["offers"] if o["seller"] == data["lookup_seller"]]) + "\n"
    if k == 1:
        return "Thought: offers: " + pairs(data["offers"]) + "\n"
    if k == 2:
        return "Thought: in stock: " + pairs([o for o in data["offers"] if o["in_stock"]]) + "\n"
    names = [s for s, r in reg.items() if r == data["region"]]
    return (f"Thought: sellers in {data['region']}: {', '.join(names)}. In stock from them: "
            + pairs([o for o in data["offers"] if o["in_stock"] and reg[o["seller"]] == data["region"]]) + "\n")


def ops_body(data, k, written):
    offers = [{f: o[f] for f in ("offer_id", "seller", "price", "in_stock")} for o in data["offers"]]
    text = (f"Task: {ops_task(data, k)}\n"
            f"{CALL} {fmt('search_offers', data['product'])}\nResult: {js(offers)}\n"
            f"{CALL} {fmt('list_sellers')}\nResult: {js(data['sellers'])}\n")
    return text + (ops_thought(data, k) if written else "") + CALL


def ops_prefix(written):
    demos = ""
    for k, seed in zip(OPS_KS, (901, 902, 903, 904)):
        data = ops_data(seed)
        demos += "Example:\n" + ops_body(data, k, written) + \
            f" {fmt('buy', data['answers'][k])}\nResult: {js({'status': 'bought'})}\n\n"
    return OPS_HEADER + demos


def ops_item(seed, k, written):
    data = ops_data(seed)
    cands = [(fmt("buy", o["offer_id"]), ("buy", o["offer_id"])) for o in sorted(data["offers"],
                                                                               key=lambda o: o["offer_id"])]
    lures = {f"k{j}": ("buy", data["answers"][j]) for j in OPS_KS if j != k}
    return dict(prompt=ops_prefix(written) + ops_body(data, k, written), cands=cands,
                gold=("buy", data["answers"][k]), lures=lures)


if __name__ == "__main__":
    it = ops_item(5, 3, True)
    print(it["prompt"][-1400:])
    print(it["gold"], it["lures"])
    it = chain_item(3, 30005, True)
    print(it["prompt"][-700:])
    print(it["gold"], it["cands"])
    for s in range(2000):
        ops_data(s)
    print("ok")
