"""Audit Kaggle output offline and compute every table and figure from individual prompts."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from design import RULES, added_calls, depths

BASE = Path(__file__).resolve().parent
W4 = BASE.parent / 'trained-depth-sweep'
ZV = BASE.parent / 'sibling-completions'
SEEDS = (101, 202, 303, 404)
TASKS = ('arithmetic', 'lookup', 'sorting', 'indexing')
W4_DEPTHS = (1, 2, 4, 8, 16, 32, 64, 128)
ZV_DEPTHS = (1, 2, 8, 32, 128)
SHAS = {'regular': '004e96ace360c1a37c08f4555227136e845087b3',
        'llama4': 'c466903f9ab35d827438d6a3fffcca95c47a5c1e'}
CORPUS_HASH = 'fa74443d57433f5951b181526adf25b4c28009abe7443a7384c08ea700039725'
SAMPLE_HASH = 'c03da78669f8f3e0762ce0871470310ef163bc338839a72fa9609dc700a3f991'
ARCHIVE_HASHES = {'w4': '6a6fb992127f6bd865ee088c15c1e4a3de40a47d703170102da395794ca3ecd8',
                  'zv': 'a1c95d7a8b4e3a9ac2ed74c29f9a80b6131d371a2ff3112b4e1af053dc37bc42'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def rows(data):
    return [json.loads(line) for line in data.splitlines()]


def frozen_scorer():
    path = ZV / 'audit.py'
    require(digest(path.read_bytes()) == '13e43fa91b65f3c57618ad6a59511fd7f339e17e748a191daeda1ef9f1fb7ef6',
            '00zv scorer changed')
    spec = importlib.util.spec_from_file_location('frozen_sibling_audit', path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ZV))  # The pinned scorer imports its panel preparation module.
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


SCORER = frozen_scorer()


def frozen_inputs():
    archives = {'w4': W4 / 'trained-depth-sweep-results.zip', 'zv': ZV / 'sibling-completions-results.zip'}
    ref, panels = {}, {}
    for name, path in archives.items():
        require(digest(path.read_bytes()) == ARCHIVE_HASHES[name], f'Historical archive changed: {name}')
        with ZipFile(path) as z:
            panels[name] = rows(z.read('raw/corpus.jsonl' if name == 'w4' else 'source/prompts.jsonl'))
            for model in SHAS:
                items = rows(z.read(f'raw/{model}.jsonl'))
                ref[name, model] = {(r['depth'], r['id']): r for r in items}
    prompts = {p['id']: p for p in panels['w4']}
    for p in panels['zv']:
        if p['source'] == 'w4':
            require(all(p[k] == v for k, v in prompts[p['id']].items()), '00zv differs from W4')
        prompts[p['id']] = p
    require(len(prompts) == 328 and len(panels['zv']) == 88 and len(panels['w4']) == 320, 'Prompt counts')
    return prompts, panels['w4'], panels['zv'], ref


def compare_precision(package, receipt, rule):
    blob = package.read(f'raw/{rule}-reference.npz')
    require(digest(blob) == receipt['reference_sha256'], 'Reference array checksum')
    val = receipt['validation']
    anchor = 4 if rule == 'llama4' else 1
    deep = max(depths(rule))
    result = {}
    with np.load(BytesIO(blob), allow_pickle=False) as arrays:
        for d in sorted({1, max(2, anchor), deep}):
            measured, native = [arrays[f'{k}_{d}'].astype('float64') for k in ('measured', 'native16')]
            require(measured.shape == native.shape and measured.ndim == 2 and measured.shape[0] == 1
                    and measured.shape[1] > 128000 and np.isfinite(measured).all()
                    and np.isfinite(native).all(), 'Invalid reference logits')
            error = np.abs(measured - native)
            ratio = float(np.max(error / (0.025 + 0.002 * np.abs(native))))
            require(ratio <= 1.000001, f'{rule} depth {d}: FP16 reference failed')
            result[d] = dict(native_fp16_max_abs=float(error.max()), native_fp16_error_ratio=ratio,
                             native_fp16_top1_equal=bool(measured.argmax() == native.argmax()))
            if d in (anchor, deep):
                full = arrays[f'native32_{d}'].astype('float64')
                require(full.shape == measured.shape and np.isfinite(full).all(), 'Invalid FP32 logits')
                err = measured - full
                cosine = float(np.vdot(measured,full)/(np.linalg.norm(measured)*np.linalg.norm(full)))
                rmse = float(np.sqrt(np.mean(err**2)))
                result[d].update(cosine=cosine, rmse=rmse, max_abs=float(np.max(np.abs(err))),
                                 top1_equal=bool(measured.argmax() == full.argmax()),
                                 fp16_top_id=int(measured.argmax()), fp32_top_id=int(full.argmax()))
                claimed = val['deep_fp32' if d == deep else 'native_fp32']
                if d == deep:
                    digits = val['digit_ids']
                    result[d].update(fp16_top_digit=int(measured[0, digits].argmax()),
                                     fp32_top_digit=int(full[0, digits].argmax()))
                    require(all(result[d][k] == claimed[k] for k in ('fp16_top_digit','fp32_top_digit',
                                'fp16_top_id','fp32_top_id','top1_equal')), 'Deep reference decisions changed')
                require(abs(claimed['cosine'] - cosine) < .00001 and np.isclose(claimed['rmse'], rmse, rtol=.0001, atol=1e-7),
                        'FP32 metrics disagree with raw arrays')
                if d == anchor:
                    require(cosine >= .999 and rmse <= .15, f'{rule}: FP32 baseline check')
    return result


def check_run(z):
    members = z.namelist()
    require(len(members) == len(set(members)) and not any('failure.json' in s or '.partial' in s for s in members),
            'Duplicate, partial or failed archive member')
    run = json.loads(z.read('raw/run.json'))
    require(run['status'] == 'complete' and run['exit_codes'] == dict.fromkeys(RULES,0) and len(run['cards']) == 2
            and all('T4' in s for s in run['cards']), 'Incomplete dual-T4 run')
    sources = run['source_sha256']
    require({'PREREGISTRATION.md','worker.py','layer_choice.py','design.py','launch.py','corpus.jsonl',
             'prompts.jsonl','mcleish.py','sibling_worker.py'} <= set(sources), 'Missing execution source')
    paths = {'mcleish.py': W4 / 'mcleish.py', 'sibling_worker.py': ZV / 'worker.py', 'prompts.jsonl': ZV / 'prompts.jsonl'}
    for name, sha in sources.items():
        require(Path(name).name == name and digest(z.read('source/' + name)) == sha, f'Executed source mismatch: {name}')
        local = paths.get(name, BASE / name)
        if name not in ('corpus.jsonl','provenance.json'):
            require(digest(local.read_bytes()) == sha, f'Local source differs: {name}')
    require(sources['corpus.jsonl'] == CORPUS_HASH and sources['prompts.jsonl'] == SAMPLE_HASH, 'Prompt digests')
    return run


def measure(archive, prompts, sample, reference):
    sample_ids = {p['id'] for p in sample}
    data, precision, replay = {}, {}, []
    with ZipFile(archive) as z:
        run = check_run(z)
        for rule in RULES:
            model = 'llama4' if rule == 'llama4' else 'regular'
            raw = z.read(f'raw/{rule}.jsonl')
            tok = z.read(f'raw/{rule}-tokenizer.json')
            receipt = json.loads(z.read(f'raw/{rule}-checks.json'))
            env, val = receipt['environment'], receipt['validation']
            require(receipt['status'] == 'complete' and receipt['rule'] == rule and receipt['model'] == model
                    and receipt['spec']['sha'] == val['checkpoint'] == SHAS[model], f'{rule}: wrong checkpoint')
            require('T4' in env['gpu'] and env['dtype'] == val['dtype'] == 'float16' and env['use_cache'] is False
                    and env['add_special_tokens'] is False and env['transformers'] == '4.55.0', 'Wrong execution environment')
            ref = reference['w4',model][1,'101-arithmetic-00']
            require(val['input_ids'] == [ref['input_ids']] and val['seed'] == ref['seed'], 'Wrong precision prompt')
            require(receipt['depths'] == list(depths(rule)) and receipt['spec']['layer_slice'] == list(RULES[rule])
                    and env['cuda_visible_devices'] == str(run['gpu_assignments'][rule])
                    and val['digit_ids'] == ref['digit_ids'], 'Wrong layer range, GPU or candidate IDs')
            require(receipt['jsonl_sha256'] == digest(raw) and receipt['tokenizer_sha256'] == digest(tok)
                    and receipt['corpus_sha256'] == CORPUS_HASH and receipt['prompts_sha256'] == SAMPLE_HASH, 'Raw checksums')
            precision[rule] = compare_precision(z, receipt, rule)
            decode = SCORER.decoder(tok)
            eos = receipt['eos_token_id']
            expected = {(d, i) for d in depths(rule) for i in prompts}
            require(receipt['rows'] == len(expected), f'{rule}: unexpected row count')
            comparison = Counter()
            for row in rows(raw):
                d, i = row['depth'], row['id']
                require(type(d) is int and (d,i) in expected, f'{rule}: duplicate/unknown row {d} {i}')
                expected.remove((d,i))
                p = prompts[i]
                source = p.get('source', 'w4')
                require((row['model'],row['revision'],row['rule'],row['added_calls'],row['source']) ==
                        (model,SHAS[model],rule,added_calls(rule,d),source), f'{rule}: invalid labels')
                require(all(row[k] == p[k] for k in ('text','category','seed','gold')), f'{i}: manifest changed')
                hist = reference['w4' if source == 'w4' else 'zv',model][1,i]
                require(row['input_ids'] == hist['input_ids'] and row['digit_ids'] == hist['digit_ids']
                        and decode(row['input_ids']) == p['text'], f'{i}: tokenization changed')
                top = row['top_id']
                decode([top])
                obs = {'top_id': top}
                if source == 'w4':
                    digit = SCORER.rank_digit(row)
                    obs.update(ranked=digit == p['gold'], digit=digit)
                    if top in row['digit_ids']:
                        require(row['digit_logits'][row['digit_ids'].index(top)] == max(row['digit_logits']),
                                f'{i}: incompatible logits')
                else:
                    require(row['digit_ids'] == row['digit_logits'] == [], 'Plain prompt has digit candidates')
                if i in sample_ids:
                    ids = row['generated_ids']
                    require(1 <= len(ids) <= 8 and ids[0] == top and eos not in ids[:-1], f'{i}: token sequence')
                    ended = ids[-1] == eos
                    require((ended or len(ids) == 8) and row['stop_reason'] == ('eos' if ended else 'length'),
                            f'{i}: stopping rule changed')
                    completion = decode(ids[:-1] if ended else ids)
                    require(completion == row['completion'], f'{i}: decoded bytes differ')
                    parsed = SCORER.parse_answer(completion)
                    obs.update(written=parsed in p['answers'], completion=completion, ids=ids, parsed=parsed)
                else:
                    require(not any(k in row for k in ('completion','generated_ids','stop_reason')), f'{i}: extra generation')
                data[rule,d,i] = obs
                if rule in ('llama4','middle6') or d == 1:
                    if source == 'w4' and d in W4_DEPTHS:
                        prior = reference['w4',model][d,i]
                        comparison[d,'w4','n'] += 1
                        comparison[d,'w4','digit_mismatches'] += digit != SCORER.rank_digit(prior)
                        comparison[d,'w4','top1_mismatches'] += top != prior['top_id']
                    if i in sample_ids and d in ZV_DEPTHS:
                        prior = reference['zv',model][d,i]
                        comparison[d,'00zv','n'] += 1
                        comparison[d,'00zv','token_sequence_mismatches'] += ids != prior['generated_ids']
                        comparison[d,'00zv','grade_mismatches'] += obs['written'] != (SCORER.parse_answer(prior['completion']) in p['answers'])
            require(not expected, f'{rule}: missing rows')
            replay.extend(dict(rule=rule,depth=d,archive=a,metric=m,count=n) for (d,a,m),n in sorted(comparison.items()))
    for rule in set(RULES) - {'llama4','middle6'}:
        for i in prompts:
            require(data[rule,1,i] == data['middle6',1,i], f'Native regular output differs: {rule} {i}')
    return data, precision, replay, run


def selection(items, mask_name, value):
    return np.array([j for j,p in enumerate(items) if mask_name == 'all' or str(p[mask_name]) == value], dtype=int)


def wilson(k, n):
    if n == 0:
        return {'n': 0, 'k': 0, 'pct': None, 'lo': None, 'hi': None}
    z = 1.959963984540054
    p = k/n
    center = (p + z*z/(2*n)) / (1+z*z/n)
    radius = z/(1+z*z/n) * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return {'n': n, 'k': k, 'pct': 100*p, 'lo': max(0,100*(center-radius)), 'hi': min(100,100*(center+radius))}


def percentile(values, alpha):
    valid = values[np.isfinite(values)]
    if not valid.size:
        return None, None
    return [float(v) for v in np.quantile(valid,[alpha/2,1-alpha/2])]


def conditional(numer, denom):
    return np.divide(100.*numer, denom, out=np.full_like(numer,np.nan,dtype=float), where=denom>0)


def statistics(data, corpus, sample):
    estimates, gaps, france, locations = [], [], [], []
    for rule in RULES:
        for d in (8,128):
            r = data[rule,d,'plain-01']
            france.append(dict(rule=rule,depth=d,added_calls=added_calls(rule,d),completion=r['completion'],
                               correct=r['written'],parsed=r['parsed']))
    literal = []
    for p in sample:
        if p['source'] == 'plain':
            for rule in RULES:
                for d in depths(rule):
                    row = data[rule,d,p['id']]
                    literal.append(dict(rule=rule,depth=d,added_calls=added_calls(rule,d),id=p['id'],text=p['text'],
                                        gold=p['gold'],completion=row['completion'],correct=row['written']))
    panels = {'ranked': (corpus,'ranked'), 'written': ([p for p in sample if p['source']=='w4'],'written'),
              'plain': ([p for p in sample if p['source']=='plain'],'written')}
    for panel,(items,metric) in panels.items():
        vectors = {(r,d):np.array([data[r,d,p['id']][metric] for p in items], dtype=np.int16)
                   for r in RULES for d in depths(r)}
        weights = SCORER.strata_weights(items)
        groups = [('all','all'), *[('seed',str(s)) for s in SEEDS]]
        if panel != 'plain':
            groups.extend(('category',task) for task in TASKS)
        for kind,label in groups:
            idx = selection(items,kind,label)
            w = np.ascontiguousarray(weights[:,idx], dtype=np.float64)
            # Matrix multiplication reuses identical resamples across models, native denominators and exits.
            keys = list(vectors)
            ok = np.stack([vectors[r,d][idx] for r,d in keys],axis=1)
            native = np.stack([vectors[r,1][idx] for r,d in keys],axis=1)
            remains = ok * native
            denom = w @ native
            numer = w @ remains
            boot_survival = conditional(numer,denom)
            changes = 100.*(w @ (ok-native)) / len(idx)
            observed = conditional(remains.sum(axis=0),native.sum(axis=0))
            for j,(r,d) in enumerate(keys):
                n = len(idx)
                correct = int(ok[:,j].sum())
                initial = int(native[:,j].sum())
                kept = int(remains[:,j].sum())
                lo,hi = percentile(changes[:,j],.05)
                point = dict(panel=panel,rule=r,depth=d,added_calls=added_calls(r,d),group=kind,value=label,
                             n=n,correct=correct,native_correct=initial,kept=kept,gained=correct-kept,lost=initial-kept,
                             delta_pp=100.*(correct-initial)/n,delta_lo=lo,delta_hi=hi)
                for prefix,counts in [('accuracy',(correct,n)),('survival',(kept,initial))]:
                    for stat,v in wilson(*counts).items():
                        if stat in ('pct','lo','hi'):
                            point[f'{prefix}_{stat}'] = v
                estimates.append(point)
                if r != 'llama4' and point['added_calls'] in (42,762) and panel != 'plain':
                    match = keys.index(('llama4',1+point['added_calls']//6))
                    delta = observed[j] - observed[match]
                    draw = boot_survival[:,j] - boot_survival[:,match]
                    low,high = percentile(draw,.01 if kind=='all' else .05)
                    gaps.append(dict(panel=panel,rule=r,added_calls=point['added_calls'],group=kind,value=label,
                                     delta_pp=float(delta) if np.isfinite(delta) else None,lo=low,hi=high,
                                     interval_pct=99 if kind=='all' else 95,valid_draws=int(np.isfinite(draw).sum())))
            if panel == 'plain':
                continue
            # Exploratory comparisons hold width and cost fixed while changing layer location.
            for later, interior in [('last2','middle2'), ('last6','middle6')]:
                width = RULES[later][1]-RULES[later][0]
                for budget in (6,42,762):
                    d = 1+budget//width
                    diff = (vectors[later,d]-vectors[interior,d])[idx]
                    lo,hi = percentile((w @ diff)*(100/len(idx)),.05)
                    locations.append(dict(panel=panel,comparison=f'{later}_minus_{interior}',added_calls=budget,
                                          group=kind,value=label,n=len(idx),delta_pp=float(100*diff.mean()),
                                          lo=lo,hi=hi,last_only=int((diff>0).sum()),middle_only=int((diff<0).sum())))
    verdict = {}
    for rule in RULES:
        if rule == 'llama4':
            continue
        pooled = [g for g in gaps if g['rule']==rule and g['group']=='all']
        require(len(pooled)==4 and all(g['valid_draws']==SCORER.DRAWS for g in pooled), 'Undefined pooled gate')
        verdict[rule] = ('qualifies' if all(g['lo']>=-10 for g in pooled) else
                         'ruled out' if any(g['hi'] < -10 for g in pooled) else 'unresolved')
    return estimates,gaps,france,literal,verdict,locations


def save_table(path, table):
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out',type=Path,default=BASE)
    args = parser.parse_args()
    prompts,corpus,sample,ref = frozen_inputs()
    data,precision,replay,run = measure(args.archive,prompts,sample,ref)
    estimates,gaps,france,plain,verdict,locations = statistics(data,corpus,sample)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,table in [('estimates',estimates),('paired-survival',gaps),('archive-replay',replay),
                       ('plain-completions',plain),('exploratory-location',locations)]:
        save_table(args.out / f'{name}.csv',table)
    summary = dict(archive_sha256=digest(args.archive.read_bytes()), source_archives=ARCHIVE_HASHES,
                   checkpoints=SHAS, rows=len(data), run=run,precision=precision,france=france,decision=verdict,
                   bootstrap_draws=SCORER.DRAWS,bootstrap_seed=SCORER.RNG_SEED)
    (args.out / 'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(f'{len(data)} raw rows verified; {len(estimates)} estimates and {len(gaps)} paired contrasts.')


if __name__ == '__main__':
    main()
