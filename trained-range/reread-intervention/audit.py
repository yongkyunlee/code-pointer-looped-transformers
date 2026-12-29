"""Recalculate all endpoints from raw shards or the portable raw-data archive."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from common import ALPHAS, ARMS, BANK, DEPTH, GRID, GROWTH, SWAP, PINS, PROTOCOL, ROOT, archived_screen, model_for

sys.path.insert(0, str(DEPTH))
from prompts import PROMPTS, classify


class Evidence:
    def __init__(self, source):
        self.source = source
        self.zip = ZipFile(source) if source.is_file() else None
        self.files = set(self.zip.namelist() if self.zip else
                         (p.relative_to(source).as_posix() for p in source.rglob("*.json")))

    def read(self, key):
        return json.loads(self.zip.read(key) if self.zip else (self.source / key).read_bytes())

    def panel(self, prefix, expected):
        rows = [r for p in sorted(self.files) if p.startswith(prefix + "/") for r in self.read(p)]
        assert len(rows) == len(expected), (prefix, len(rows))
        indexed = {r["id"]: r for r in rows}
        assert set(indexed) == set(expected), prefix
        return [indexed[i] for i in expected]


def geom(x):
    assert np.isfinite(x).all() and (x >= 0).all()
    with np.errstate(divide="ignore"):
        return np.exp(np.log(x).mean(axis=0))


def growth(rows):
    distances = np.array([r["distances"] for r in rows])
    injection = np.array([r["injection"] for r in rows])
    states = np.array([r["state_norm"] for r in rows])
    assert distances.shape == (100, 64)
    assert [r["seed"] for r in rows] == list(range(51000, 51100))
    assert np.array_equal(injection, distances[:, 0]) and (injection > 0).all()
    assert np.allclose(injection / states, .001, rtol=.01, atol=0)
    curve = geom(distances / injection[:, None])
    assert curve[0] == 1
    ratio = float(geom(distances[:, -1] / distances[:, 7])) if (distances[:, 7] > 0).all() else None
    return dict(n=len(rows), geometric_mean=curve.tolist(), g8=curve[7], g64=curve[-1],
                first_above_one=next((d for d, v in enumerate(curve[1:], 2) if v > 1), None),
                below_one_all_post_injection=bool((curve[1:] < 1).all()), post8_ratio=ratio)


def validate_gates(ev, name):
    from math import isfinite
    g = ev.read(f"{name}/growth-gate.json")
    p = ev.read(f"{name}/swap-gate.json")
    if g["passed"]:
        assert len(g["probes"]) == 2
        for r in g["probes"]:
            assert r["ref_top"] == r["manual_top"] and r["finite_logits"]
            assert 0 <= r["relative_error"] <= .001 and r["noop_max"] == 0
            assert abs(r["injected"] / r["state_norm"] - .001) <= .00001
            assert r["finite_distance"] > 0 and isfinite(r["finite_distance"])
            assert abs(r["tangent_distance"] / r["finite_distance"] - 1) <= .10
    if p["passed"]:
        q = p["parity"]
        assert q["controls_pass"] and q["native_pass"] and q["finite"] and q["elements_outside"] == 0
        assert q["native_top"] == q["manual_top"] and q["self_error"] == q["zero_error"] == 0
        if name == "ouro":
            assert [r["depth"] for r in p["depth_parity"]] == [1, 4, 5]
            assert all(r["finite"] and r["reference_top"] == r["manual_top"] and r["outside"] == 0
                       for r in p["depth_parity"])
        fresh, old = ev.read(f"{name}/p2-screen.json"), archived_screen(name)
        assert fresh["selected"] == old["selected"] and len(set(old["selected"])) == 300
        originals = {r["id"]: r for r in old["tested"]}
        for r in fresh["tested"]:
            prior = originals[r["id"]]
            assert r["ids"] == prior["ids"] and r["gold"] == prior["gold"]
            if r["id"] in fresh["selected"]:
                assert r["donor"] == prior["donor"] and r["gold"] in r["top"].values()
    return dict(growth=g, behavior=p)


def behavior(depth, wipe, screen):
    correct = {d: [] for d in GRID}
    for r in depth:
        assert len(r["top"]) == len(r["tokens_text"]) == 64
        assert set(map(int, r["generations"])) == set(GRID)
        for d in GRID:
            a = r["generations"][str(d)]
            assert 1 <= len(a["ids"]) <= 8 and a["ids"][0] == r["top"][d-1]
            assert a["stop"] in {"eos", "newline", "limit"}
            assert a["label"] == classify(r["id"], a["text"])[0]
            if a["label"] == "correct":
                correct[d].append(r["id"])
    f = next(r for r in depth if r["id"] == "F01")
    loss = next((d for d in range(4, 65) if f["tokens_text"][d-1] != " Paris"), None)
    expected = {r["id"]: r for r in screen["tested"]}
    for r in wipe:
        original = expected[r["id"]]
        assert (r["gold"], r["donor"]) == (original["gold"], original["donor"])
        assert len(r["clean"]) == 33 and len(r["wiped"]) == 25
    gold = np.array([r["gold"] for r in wipe])[:, None]
    after = np.array([r["wiped"] for r in wipe]) == gold
    clean = np.array([r["clean"][8:] for r in wipe]) == gold
    return dict(grid_n=len(depth), correct_by_depth={str(d): len(ids) for d, ids in correct.items()},
                native_correct_ids=correct[4],
                france=dict(ids=f["top"], text=f["tokens_text"], first_loss_from_4=loss,
                            last_continuous_paris=64 if loss is None else loss-1),
                wipe=dict(n=len(wipe), native_clean_correct=sum(r["clean"][4] == r["gold"] for r in wipe),
                          gold_at_offset=after.sum(0).tolist(),
                          ever_by_offset=np.logical_or.accumulate(after, axis=1).sum(0).tolist(),
                          clean_at_offset=clean.sum(0).tolist()))


def decisions(arms):
    oro = {}
    control = arms["ouro-0"]
    for key in list(ALPHAS)[1:]:
        a = arms[key]
        if "growth" not in a or "growth" not in control:
            oro[key] = None
            continue
        native, base = set(a["native_correct_ids"]), set(control["native_correct_ids"])
        last = a["france"]["last_continuous_paris"]
        components = [a["growth"]["below_one_all_post_injection"],
                      last >= 24 and last > control["france"]["last_continuous_paris"], len(native) < len(base)]
        oro[key] = dict(growth=components[0], paris=components[1], native_cost=components[2],
                        lost=sorted(base-native), gained=sorted(native-base), joint=all(components))
    complete = [v for v in oro.values() if v is not None]
    ouro_joint = True if any(v["joint"] for v in complete) else (False if len(complete) == len(oro) else None)
    intact, cut = arms["llama4-intact"], arms["llama4-cut"]
    llama = None
    if "growth" in intact and "growth" in cut:
        b, z = intact["growth"]["post8_ratio"], cut["growth"]["post8_ratio"]
        lost = None if b is None or z is None else z >= 1 and b < 1
        recovery = cut["wipe"]["gold_at_offset"][-1] < 150 <= intact["wipe"]["gold_at_offset"][-1]
        llama = dict(lost_contraction=lost, lost_wipe_recovery=recovery, joint=lost and recovery)
    return dict(ouro_by_dose=oro, ouro_joint=ouro_joint, llama=llama)


def check_decoding(cache, model, rows, tokens, wipe_rows):
    from tokenizers import Tokenizer
    spec = PINS[model]
    snapshot = cache / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"]
    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    for p in BANK:
        assert tok.encode(p["text"], add_special_tokens=False).ids == tokens[p["id"]]
    for r in rows:
        assert [tok.decode([t], skip_special_tokens=False) for t in r["top"]] == r["tokens_text"]
        for a in r["generations"].values():
            ids = a["ids"][:-1] if a["stop"] == "eos" else a["ids"]
            decoded = tok.decode(ids, skip_special_tokens=False)
            assert decoded.partition("\n")[0] == a["text"]
            assert (a["stop"] == "newline") == ("\n" in decoded)
            if a["stop"] == "limit":
                assert len(ids) == 8
    docs = {p["id"]: p for p in map(json.loads, (SWAP / "prompts.jsonl").read_text().splitlines())}
    for r in wipe_rows:
        recipient, donor = docs[r["id"]], docs[r["donor"]]
        def ids(p, suffix=""):
            return tok.encode(p["text"] + suffix, add_special_tokens=False).ids
        assert ids(recipient, recipient["answer"]) == ids(recipient) + [r["gold"]]
        assert len(ids(recipient)) == len(ids(donor)) and ids(donor, donor["answer"])[-1] != r["gold"]


def controls_against_archives(model, gr, de, wi):
    def records(z, prefix):
        return {r["id"]: r for name in z.namelist() if name.startswith(prefix) and name.endswith(".json")
                for r in json.loads(z.read(name))}
    with ZipFile(GROWTH / "growth-and-break-results.zip") as z:
        prior = records(z, f"raw/{model}/finite/")
    now = np.array([r["distances"] for r in gr])
    old = np.array([prior[r["id"]]["distances"] for r in gr])
    result = dict(equal_distances=int((now == old).sum()), distances=int(now.size),
                  max_abs_distance_difference=float(np.abs(now-old).max()))
    with ZipFile(SWAP / "question-swap-results.zip") as z:
        prior = records(z, f"raw/{model}/p2-len-")
    for kind in ("wiped", "clean"):
        old = np.array([prior[r["id"]]["wipes"]["8"]["donor_all"] if kind == "wiped"
                        else prior[r["id"]]["clean"][8:33] for r in wi])
        now = np.array([r["wiped"] if kind == "wiped" else r["clean"][8:] for r in wi])
        result[kind+"_equal_top_ids"] = int((now == old).sum())
        result[kind+"_total_top_ids"] = int(now.size)
    depth_archive = DEPTH / "ouro-depth-sweep-results.zip"
    if model == "ouro" and not depth_archive.exists():
        print(f"{depth_archive.name} is not here, so the grid_* comparison is skipped")
    elif model == "ouro":
        with ZipFile(depth_archive) as z:
            old = [r for line in z.open("ouro.jsonl") if (r := json.loads(line)).get("seed") == 17]
        prior_top = {(r["prompt_id"], r["depth"]): r["top_id"] for r in old if r["kind"] == "trace"}
        prior_gen = {(r["prompt_id"], r["depth"]): r["label"] for r in old if r["kind"] == "generation"}
        result["grid_equal_top_ids"] = sum(prior_top[r["id"],d] == r["top"][d-1] for r in de for d in range(1,65))
        result["grid_total_top_ids"] = len(de) * 64
        result["grid_equal_scored_labels"] = sum(prior_gen[r["id"],d] == r["generations"][str(d)]["label"]
                                                   for r in de for d in GRID if d < 64)
        result["grid_total_scored_labels"] = len(prior_gen)
    return result


def audit(source, token_cache=None):
    ev = Evidence(source)
    data = dict(preregistration=PROTOCOL, models={}, arms={})
    ids = [r["id"] for r in BANK]
    assert list(PROMPTS) == ids[:20]
    llama_prefix = {}
    for model in ("ouro", "llama4"):
        gates = validate_gates(ev, model)
        receipts = [ev.read(p) for p in sorted(ev.files) if p.startswith(model+"/") and p.endswith("-receipt.json")]
        for r in receipts:
            assert r["chip"] == "Apple M6" and r["memory_bytes"] == 32*2**30 and r["device"] == "mps"
            assert r["pin"] == PINS[model] and r["preregistration"] == PROTOCOL
            for name, digest in r["source_sha256"].items():
                assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
        data["models"][model] = dict(gates=gates, receipts=receipts)
        for arm in (a for a in ARMS if model_for(a) == model):
            if not all(g["passed"] for g in gates.values()):
                data["arms"][arm] = dict(status="stopped at untreated gate")
                continue
            if f"{arm}/stop.json" in ev.files:
                data["arms"][arm] = dict(status="stopped", evidence=ev.read(f"{arm}/stop.json"))
                continue
            assert {r["stage"] for r in receipts} == {"growth-gate", "swap-gate", "growth", "behavior"}
            gr = ev.panel(arm+"/growth", ids)
            de = ev.panel(arm+"/depth", ids[:20])
            screen = archived_screen(model)
            wi = ev.panel(arm+"/wipe", screen["selected"])
            tokens = ev.read(arm+"/growth-tokens.json")
            assert set(tokens) == set(ids) and all(r["ids"] == tokens[r["id"]] for r in de)
            if token_cache:
                check_decoding(token_cache, model, de, tokens, wi)
            if arm in ("ouro-0", "llama4-intact"):
                data["models"][model]["archived_control_comparison"] = controls_against_archives(model, gr, de, wi)
            if model == "llama4":
                prefix = dict(growth=[r["distances"][:8] for r in gr], top=[r["top"][:8] for r in de],
                              generations=[{d: a for d, a in r["generations"].items() if int(d) <= 8} for r in de],
                              clean=[r["clean"][:9] for r in wi], immediate=[r["wiped"][0] for r in wi])
                if llama_prefix:
                    assert prefix == llama_prefix, "Cut must match intact through the loop-8 boundary"
                llama_prefix = prefix
            data["arms"][arm] = dict(status="measured", growth=growth(gr), **behavior(de, wi, screen))
    data["decisions"] = decisions(data["arms"])
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="raw directory or archive")
    p.add_argument("summary", type=Path)
    p.add_argument("--token-cache", type=Path, help="also re-encode prompts and decode all behavioral rows")
    args = p.parse_args()
    args.summary.write_text(json.dumps(audit(args.source, args.token_cache), indent=2, allow_nan=False) + "\n")
