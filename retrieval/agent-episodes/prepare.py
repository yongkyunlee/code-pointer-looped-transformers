"""Build A1's knowledge base and 128 items from the frozen Compositional Celebrities panel in ../two-hop-facts.

Usage: python prepare.py   (reads ../two-hop-facts/items.jsonl.gz, writes a1_items.json)
"""
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from envs import A1KB, A1Episode, fmt

HERE = Path(__file__).resolve().parent
FIELDS = {"birthplace_callingcode": "calling_code", "birthplace_capital": "capital", "birthplace_ccn3": "numeric_code",
          "birthplace_currency": "currency", "birthplace_currency_short": "currency_code",
          "birthplace_currency_symbol": "currency_symbol", "birthplace_est_common_name": "estonian_name",
          "birthplace_jpn_common_name": "japanese_name", "birthplace_rounded_lat": "latitude",
          "birthplace_rounded_lng": "longitude", "birthplace_rus_common_name": "russian_name",
          "birthplace_spa_common_name": "spanish_name", "birthplace_tld": "tld",
          "birthplace_urd_common_name": "urdu_name", "birthyear_masterchamp": "masters_champion",
          "birthyear_nobelLiterature": "nobel_literature"}
PER_CATEGORY = 8
SEED = 20261205


def question(prompt):
    return prompt.rsplit("Question: ", 1)[1].split("\nAnswer:")[0].strip()


def person_of(q):
    if q.startswith("What is the birthplace (country only) of "):
        return q[len("What is the birthplace (country only) of "):-1]
    assert q.startswith("In what year was ") and q.endswith(" born?"), q
    return q[len("In what year was "):-len(" born?")]


def main():
    rows = [json.loads(line) for line in gzip.open(HERE.parent / "two-hop-facts" / "items.jsonl.gz", "rt")]
    groups = defaultdict(dict)
    for x in rows:
        if x["source"] == "compceleb" and x["category"] in FIELDS:
            groups[x["group"]][x["kind"]] = x
    persons, countries, years, items = {}, defaultdict(dict), defaultdict(dict), []
    for gid, g in sorted(groups.items()):
        if not {"hop1", "hop2", "two"} <= set(g):
            continue
        cat = g["two"]["category"]
        field = FIELDS[cat]
        is_year = cat.startswith("birthyear")
        name = person_of(question(g["hop1"]["prompt"]))
        bridge = g["two"]["bridge"].strip()
        bfield = "birth_year" if is_year else "birth_country"
        p = persons.setdefault(name, {"name": name})
        if p.get(bfield, bridge) != bridge:
            continue                              # conflicting bridge in the dataset; skip the group
        p[bfield] = bridge
        table = years if is_year else countries
        rec = table[bridge]
        rec.setdefault("year" if is_year else "name", bridge)
        if not g.get("hop2", {}).get("answers") or not g.get("two", {}).get("answers"):
            continue
        answer = g["hop2"]["answers"][0].strip()
        if rec.get(field, answer) != answer:
            continue
        rec[field] = answer
        items.append(dict(group=gid, category=cat, field=field, person=name, bridge=bridge, bridge_field=bfield,
                          bridge_tool="search_year" if is_year else "search_country", answer=answer,
                          answers=g["two"]["answers"], question=question(g["two"]["prompt"])))
    kb_data = dict(persons=persons, countries=dict(countries), years=dict(years))
    kb = A1KB(kb_data)
    rng = random.Random(SEED)
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it)
    demo_country = next(it for it in by_cat["birthplace_capital"])
    demo_year = next(it for it in by_cat["birthyear_nobelLiterature"])
    demo_people = {demo_country["person"], demo_year["person"]}
    demo = "".join(demo_text(kb, it) for it in (demo_country, demo_year))
    chosen = []
    for cat in sorted(by_cat):
        pool = [it for it in by_cat[cat] if it["person"] not in demo_people]
        chosen += rng.sample(pool, PER_CATEGORY)
    for it in chosen:
        table = kb.table(it["bridge_tool"])
        alts = sorted(k for k, v in table.items() if k != it["bridge"] and it["field"] in v)
        it["cf_bridge"] = rng.choice(alts)
        it["cf_answer"] = table[it["cf_bridge"]][it["field"]]
        it["misspelled"] = misspell(it["person"], rng, set(persons))
    out = dict(seed=SEED, kb=kb_data, items=chosen, demo=demo)
    text = json.dumps(out, ensure_ascii=False, sort_keys=True)
    (HERE / "a1_items.json").write_text(text)
    print(len(items), "usable groups;", len(chosen), "chosen;", len(persons), "persons", len(countries), "countries",
          len(years), "years; sha256", hashlib.sha256(text.encode()).hexdigest()[:16])


def misspell(name, rng, names):
    for _ in range(100):
        i = rng.randrange(1, len(name) - 1)
        if name[i].isalpha():
            cand = name[:i] + name[i + 1:]
            if cand not in names:
                return cand
    raise ValueError(name)


def demo_text(kb, it):
    ep = A1Episode(kb, dict(it, demo=""), d=1, seed=7)
    steps = [("search_person", it["person"]), (it["bridge_tool"], it["bridge"]), ("answer", it["answer"])]
    text = f"Example:\nTask: {it['question']}\n"
    for call in steps:
        res, _ = ep.step(call)
        text += f"Call: {fmt(*call)}\nResult: {res}\n"
    return text + "\n"


if __name__ == "__main__":
    main()
