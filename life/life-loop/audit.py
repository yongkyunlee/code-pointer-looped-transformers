"""Audit saved Life predictions and compute every score without running a model."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE_DIR = 'experiments/loop-transformer/life-loop'
SEEDS = (17, 29, 43, 71)
ARMS = ('tied_fixed', 'tied_final', 'tied_every', 'regular_final', 'regular_every')
PATTERNS = ('glider', 'blinker', 'block')
READERS = ('native', 'probe')
BOOT = np.random.default_rng(9973).integers(0,64,size=(2000,64))


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Evidence:
    """Read either a results directory or its zipped contents."""
    def __init__(self, path):
        self.path = path
        self.zip = None if path.is_dir() else ZipFile(path)
        if self.zip is None:
            self.files = {p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file()}
        else:
            members = [i.filename for i in self.zip.infolist() if not i.is_dir()]
            require(len(set(members)) == len(members), 'duplicate archive members')
            self.files = set(members)

    def read(self, name):
        return self.zip.read(name) if self.zip else (self.path/name).read_bytes()

    def json(self, name):
        return json.loads(self.read(name))

    def close(self):
        if self.zip:
            self.zip.close()


def verify_files(evidence, repo, slim):
    manifest = evidence.json('manifest.json')
    commit = manifest['source_commit']
    require(re.fullmatch('[0-9a-f]{40}', commit), 'missing full Git SHA')
    expected = set(manifest['sha256'])
    missing = expected - evidence.files
    weights = {f'jobs/{s}-{a}/checkpoint.pt' for s in SEEDS for a in ARMS}
    require(weights <= expected, 'full weight hash list missing')
    require(not missing or (slim and missing == weights), f'missing results: {sorted(missing)}')
    require(evidence.files - {'manifest.json'} == expected - missing, 'unmanifested archive members')
    for name in sorted(expected - missing):
        require(sha256(evidence.read(name)).hexdigest()==manifest['sha256'][name], f'digest differs: {name}')
    for name in ('train.py','measure.py','run.py','PREREGISTRATION.md'):
        blob = subprocess.check_output(['git','show',f'{commit}:{SOURCE_DIR}/{name}'], cwd=repo)
        require(blob == evidence.read('source/'+name), f'{name} differs from pinned Git object')
    runtime = evidence.json('runtime.json')
    require(runtime['source_commit']==commit, 'runtime and manifest SHA differ')
    require(len(runtime['gpus'])==2 and all('T4' in g for g in runtime['gpus']), 'expected two T4s')
    require(set(ARMS)<=set(runtime['arms']) and set(runtime['seeds'])==set(SEEDS), 'run grid differs')
    # The archived run also holds a gated arm, which this repository leaves out.
    jobs = {name.split('/')[1] for name in evidence.files if name.startswith('jobs/') and name.split('/')[1].split('-',1)[1] in ARMS}
    require(jobs=={f'{s}-{a}' for s in SEEDS for a in ARMS}, 'missing or unexpected fits')
    return manifest, runtime, sorted(missing)


def fixture(seed):
    return (np.random.default_rng(seed).random((64,16,16)) < .30).astype(np.uint8)


def patterns():
    initial = np.zeros((3,16,16), np.uint8)
    for y,x in ((4,5),(5,6),(6,4),(6,5),(6,6)):
        initial[0,y,x] = 1
    initial[1,7,6:9] = 1
    initial[2,7:9,7:9] = 1
    return initial


def truth(initial, depth):
    generations = [initial]
    for _ in range(depth):
        board = generations[-1]
        neighbors = sum(np.roll(board,(dy,dx),axis=(-2,-1)) for dy in (-1,0,1)
                        for dx in (-1,0,1) if (dy,dx)!=(0,0))
        generations.append(((neighbors==3) | ((board==1)&(neighbors==2))).astype(np.uint8))
    return np.stack(generations)


def rule_labels():
    bits = (np.arange(512)[:,None] >> np.arange(9)) & 1
    other = bits.sum(1)-bits[:,4]
    return (other==3) | ((bits[:,4]==1) & (other==2))


def binary(data, key, shape):
    a = data[key]
    require(a.shape==shape and np.isin(a,(0,1)).all(), f'invalid binary rows: {key}')
    return a.astype(bool)


def boards(data, key, depth, count):
    packed = data[key]
    require(packed.shape==(depth,count,32) and packed.dtype==np.uint8, f'invalid packed boards: {key}')
    return np.unpackbits(packed,axis=-1).reshape(depth,count,16,16).astype(bool)


def wilson(k,n):
    p = k/n
    z = 1.959963984540054
    denom = 1+z*z/n
    center = (p+z*z/(2*n))/denom
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [0. if k==0 else float(center-radius), 1. if k==n else float(center+radius)]


def across_seeds(values):
    a = np.asarray(values,dtype=float)
    require(a.shape[0]==4, 'expected four paired training seeds')
    mean = a.mean(axis=0)
    radius = 3.182446305284263*a.std(axis=0, ddof=1)/2
    return dict(mean=mean.tolist(),seed_t95=[(mean-radius).tolist(),(mean+radius).tolist()])


def score(prediction,target):
    p = prediction.reshape(-1,256).astype(bool)
    y = target.reshape(-1,256).astype(bool)
    require(p.shape==y.shape, 'unequal prediction and truth shapes')
    denominator = p.sum(axis=1)+y.sum(axis=1)
    f1 = np.divide(2*(p&y).sum(axis=1), denominator, out=np.ones(len(p)), where=denominator>0)
    return np.all(p==y,axis=1), f1


def curves(prediction,target):
    rows,raw = [],[]
    for t,(pred,actual) in enumerate(zip(prediction,target,strict=True),1):
        exact,f1 = score(pred,actual)
        k = int(exact.sum())
        pred_nonempty = pred.reshape(len(pred), -1).any(axis=1)
        truth_nonempty = actual.reshape(len(actual), -1).any(axis=1)
        rows.append(dict(generation=t, boards=64, cells=int(pred.size), exact_count=k, exact=k/64,
                         exact_wilson95=wilson(k,64), f1=float(f1.mean()),
                         f1_board_boot95=np.quantile(f1[BOOT].mean(1),[.025,.975]).tolist(),
                         predicted_live_cells=int(pred.sum()), predicted_live_boards=int(pred_nonempty.sum()),
                         predicted_empty_boards=int((~pred_nonempty).sum()), truth_live_cells=int(actual.sum()),
                         truth_empty_boards=int((~truth_nonempty).sum())))
        raw.append(np.stack((exact,f1)))
    return rows,np.stack(raw)


def alignment(prediction, truth):
    f1,exact = np.empty((8,8)),np.empty((8,8))
    for i in range(8):
        for j in range(8):
            e,f = score(prediction[i],truth[j+1])
            exact[i,j],f1[i,j] = e.mean(), f.mean()
    adjacent = np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])==1
    return dict(f1=f1.tolist(),exact=exact.tolist(),matched_f1=float(f1.diagonal().mean()),
                adjacent_f1=float(f1[adjacent].mean()),shifted_f1=float(f1[np.arange(8),(np.arange(8)+1)%8].mean()))


def pattern_scores(prediction, truth):
    output = {}
    for j,name in enumerate(PATTERNS):
        exact,f1 = score(prediction[:,j],truth[:,j])
        wrong = np.flatnonzero(~exact)
        prefix = int(wrong[0]) if len(wrong) else len(exact)
        output[name] = dict(horizon=len(exact),prefix=prefix,first_error=prefix+1 if len(wrong) else None,
                            exact_by_depth=exact.astype(int).tolist(),f1_by_depth=f1.tolist())
    return output


def training_hashes(seed):
    rng = np.random.default_rng(seed+10000)
    digest = sha256()
    for _ in range(1000):
        digest.update((rng.random((16,16,16),dtype=np.float32)<.30).astype(np.uint8).tobytes())
    rng = np.random.default_rng(seed+20000)
    draws = np.concatenate([rng.permutation(np.arange(1,9)) for _ in range(125)]).astype(np.uint8)
    return digest.hexdigest(),sha256(draws.tobytes()).hexdigest()


def check_train(meta, seed, arm, manifest, hashes):
    fixed = arm=='tied_fixed'
    counts = {str(i): 1000*int(i==4) if fixed else 125 for i in range(1,9)}
    require(meta['arm']==arm and meta['seed']==seed and meta['source_commit']==manifest['source_commit'], 'fit identity differs')
    require(meta['checkpoint_sha256']==manifest['sha256'][f'jobs/{seed}-{arm}/checkpoint.pt'], 'weight hash differs')
    require(meta['board_stream_sha256']==hashes[0] and meta['drawn_depth_sha256']==hashes[1], 'training streams differ')
    used_hash = sha256(bytes([4])*1000).hexdigest() if fixed else hashes[1]
    require(meta['used_depth_sha256']==used_hash, 'used-depth stream differs')
    require(meta['attempts']==1000 and meta['depth_counts']==counts, 'training budget or depth counts differ')
    require(meta['block_calls']==(4000 if fixed else 8000 if arm.startswith('regular') else 4500), 'block calls differ')
    skips = meta['skipped_steps']
    require(all(1<=s<=1000 for s in skips) and len(set(skips))==len(skips), 'invalid skipped steps')
    # Three LayerNorms, one 32x24 projection, one 8x32 projection and a 32-64-32 MLP.
    block_params = 3 * 2 * 32 + (32 + 1) * 24 + (8 + 1) * 32 + (32 + 1) * 64 + (64 + 1) * 32
    expected_params = 2 * 32 + 2 * 32 + 33 + block_params * (8 if arm.startswith('regular') else 1)
    expected_params += 32 if arm.startswith('regular') else 0
    require(meta['params'] == expected_params, 'parameter count differs from architecture')
    return {k:meta[k] for k in ('params','attempts','block_calls','skipped_steps','checkpoint_sha256','initial_shared_sha256')}


def precision(data,native):
    half,reference = data['fp16_logits'],data['fp32_logits']
    require(half.shape==reference.shape==(2,4,16,16), 'invalid reference logit shape')
    require(np.isfinite(half).all() and np.isfinite(reference).all(), 'nonfinite reference logits')
    require(np.array_equal(data['direct_fp16_logits'], half[1]), 'native and stepwise T=8 logits disagree')
    result = []
    for i,step in enumerate((1,8)):
        a,b = half[i].astype(float),reference[i].astype(float)
        # Raw logit references used a four-board batch; saved predictions used batches of 16.
        batch_agreement = float(np.mean((a>=0)==native[step-1,:4]))
        rms = float(np.sqrt(np.mean((a-b)**2)))
        limit = float(.02+.01*np.sqrt(np.mean(b*b)))
        agree = float(np.mean((a>=0)==(b>=0)))
        result.append(dict(depth=step,batch_sign_agreement=batch_agreement,rms_error=rms,rms_limit=limit,sign_agreement=agree,
                           max_abs_error=float(np.abs(a-b).max()),flagged=rms>limit or agree<.99))
    return result


def lookup_patterns(initial):
    # Ninth-bit coordinates follow the independently specified exhaustive test order.
    ids = np.zeros_like(initial, dtype=np.int32)
    for bit, (dy, dx) in enumerate((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1)):
        ids += (1 << bit) * np.roll(initial.astype(np.int32), (-dy, -dx), axis=(-2, -1))
    return ids


def rule_score(bits):
    wrong = np.flatnonzero(bits != rule_labels())
    return dict(correct=512-len(wrong),perfect=len(wrong)==0,wrong_pattern_ids=wrong.tolist())


def score_fit(data,arm,soup_truth,pattern_truth,probe_boards):
    regular = arm.startswith('regular')
    d,k = (8,8) if regular else (32,256)
    require(np.array_equal(binary(data,'soup_input',(64,16,16)),soup_truth[0]), 'test soups differ')
    require(np.array_equal(binary(data,'pattern_input',(3,16,16)),pattern_truth[0]), 'pattern fixtures differ')
    require(np.array_equal(binary(data,'probe_input',(64,16,16)),probe_boards), 'calibration soups differ')
    weights = data['probe_weights']
    require(weights.shape==(33,) and np.isfinite(weights).all(), 'invalid frozen reader weights')
    fit = dict(soup_curves={},soup_trajectory={},patterns={},generation_alignment={},rule={})
    raw = {}
    for reader in READERS:
        p = boards(data,'soup_'+reader,d,64)
        fit['soup_curves'][reader],raw[reader] = curves(p,soup_truth[1:d+1])
        fit['generation_alignment'][reader] = alignment(p,soup_truth)
        path = boards(data,'pattern_'+reader,k,3)
        fit['patterns'][reader] = pattern_scores(path,pattern_truth[1:k+1])
        rule = binary(data,'rule_'+reader,(512,))
        report = rule_score(rule)
        report['soup_cell_disagreements_with_table'] = int(np.count_nonzero(rule[lookup_patterns(soup_truth[0])] != p[0]))
        report['pattern_cell_disagreements_with_table'] = int(np.count_nonzero(rule[lookup_patterns(pattern_truth[0])] != path[0]))
        fit['rule'][reader] = report
        exact_through = raw[reader][:,0].astype(bool).cumprod(axis=0).sum(axis=1)
        fit['soup_trajectory'][reader] = [dict(generation=t,count=int(n),fraction=float(n/64),wilson95=wilson(int(n),64))
                                          for t,n in enumerate(exact_through,1)]
        if reader=='native':
            fit['precision'] = precision(data,p)
    fit['patterns']['fp32'] = pattern_scores(boards(data,'pattern_fp32',k,3),pattern_truth[1:k+1])
    if regular:
        end = boards(data,'endpoint_native',8,64)
        require(np.array_equal(end[7],boards(data,'soup_native',8,64)[7]), 'T=8 endpoints and last layer disagree')
        fit['endpoints'],raw['endpoints'] = curves(end,soup_truth[1:9])
        fit['rule']['endpoint'] = rule_score(binary(data,'rule_endpoint',(512,)))
    return fit,raw


def seed_count(flags):
    k = sum(map(int, flags))
    return dict(count=k,total=len(flags),wilson95=wilson(k,len(flags)))


def pair_summary(matrix):
    """Estimate mean paired difference across fits, preserving each seed's values."""
    return dict(per_seed={str(s):np.asarray(v).tolist() for s,v in zip(SEEDS,matrix,strict=True)},
                **across_seeds(matrix))


def summarize(fits, raw):
    agg, paired, primary = {},{},{}
    for arm in ARMS:
        trained = [fits[f'{s}-{arm}'] for s in SEEDS]
        result = dict(soup_curves={},rule={},patterns={},generation_alignment={},soup_trajectory={})
        for reader in trained[0]['rule']:
            result['rule'][reader] = seed_count([f['rule'][reader]['perfect'] for f in trained])
        for reader in (*READERS, 'fp32'):
            result['patterns'][reader] = {}
            for pattern in PATTERNS:
                rows = [f['patterns'][reader][pattern] for f in trained]
                prefix = [r['prefix'] for r in rows]
                result['patterns'][reader][pattern] = dict(per_seed=prefix,horizon=rows[0]['horizon'],
                    exact_through_horizon=seed_count([r['prefix']==r['horizon'] for r in rows]),
                    **across_seeds(prefix))
        for reader in READERS:
            result['generation_alignment'][reader] = {
                k:across_seeds([f['generation_alignment'][reader][k] for f in trained])
                for k in ('f1','exact','matched_f1','shifted_f1','adjacent_f1')}
            result['soup_trajectory'][reader] = across_seeds(
                [[row['fraction'] for row in f['soup_trajectory'][reader]] for f in trained])
        for reader in raw[(SEEDS[0],arm)]:
            scores = [raw[(s,arm)][reader].mean(axis=2) for s in SEEDS]
            result['soup_curves'][reader] = {metric:across_seeds([s[:,i] for s in scores])
                                            for i,metric in enumerate(('exact','f1'))}
        agg[arm] = result

    contrasts = (('tied_final','regular_final'), ('tied_final','tied_fixed'), ('tied_every','tied_final'),
                 ('tied_every','regular_every'))
    for a,b in contrasts:
        output = {}
        for reader in READERS:
            depth = min(len(raw[SEEDS[0],a][reader]),len(raw[SEEDS[0],b][reader]))
            differences = np.stack([raw[s,a][reader][:depth]-raw[s,b][reader][:depth] for s in SEEDS])
            output[reader] = {metric:pair_summary(differences[:,:,i,:].mean(axis=-1))
                              for i,metric in enumerate(('exact','f1'))}
            if (a,b)==('tied_final','regular_final'):
                by_board = differences[:,:7,1,:].mean(axis=1)
                primary[reader] = pair_summary(by_board.mean(axis=1))
                primary[reader]['paired_board_boot95'] = {
                    str(s):np.quantile(row[BOOT].mean(axis=1),[.025,.975]).tolist()
                    for s,row in zip(SEEDS,by_board,strict=True)}
        paired[a+'-minus-'+b] = output
    for reader in READERS:
        primary[reader]['arm_f1'] = {
            arm:pair_summary([raw[s,arm][reader][:7,1,:].mean() for s in SEEDS]) for arm in ARMS
        }
    return agg,paired,primary


def check_summary(fits):
    references = [(name, row) for name, fit in fits.items() for row in fit['precision']]
    one_step = [fit['rule'][reader] for fit in fits.values() for reader in READERS]
    return dict(
        logit_checks=len(references),
        flagged_logit_checks=[dict(fit=name, depth=row['depth']) for name,row in references if row['flagged']],
        minimum_reference_sign_agreement=min(row['sign_agreement'] for _,row in references),
        minimum_batch_sign_agreement=min(row['batch_sign_agreement'] for _,row in references),
        rule_table_soup_cell_disagreements=sum(row['soup_cell_disagreements_with_table'] for row in one_step),
        rule_table_pattern_cell_disagreements=sum(row['pattern_cell_disagreements_with_table'] for row in one_step),
        skipped_optimizer_steps=sum(len(fit['training']['skipped_steps']) for fit in fits.values()),
    )


def audit(path,repo,slim=False):
    evidence = Evidence(path)
    try:
        manifest,runtime,missing = verify_files(evidence,repo,slim)
        soup_truth = truth(fixture(481516),32)
        pattern_truth = truth(patterns(),256)
        require(np.array_equal(pattern_truth[64,0],pattern_truth[0,0]), 'glider period oracle')
        require(np.array_equal(pattern_truth[4,0],np.roll(pattern_truth[0,0],(1,1),axis=(0,1))), 'glider displacement oracle')
        require(np.array_equal(pattern_truth[0,1],pattern_truth[2,1]), 'blinker oracle')
        require(np.all(pattern_truth[:,2]==pattern_truth[0,2]), 'block oracle')
        require(rule_labels().sum()==140, 'B3/S23 truth table')
        require(np.array_equal(rule_labels()[lookup_patterns(soup_truth[0])],soup_truth[1]), 'truth-table addressing differs from oracle')
        fits,raw = {},{}
        probe_boards = fixture(481517)
        for seed in SEEDS:
            hashes = training_hashes(seed)
            for arm in ARMS:
                name = f'{seed}-{arm}'
                root = 'jobs/'+name
                meta = check_train(evidence.json(root+'/train.json'),seed,arm,manifest,hashes)
                with np.load(BytesIO(evidence.read(root+'/eval.npz')),allow_pickle=False) as data:
                    fit,scores = score_fit(data,arm,soup_truth,pattern_truth,probe_boards)
                fits[name] = dict(fit,seed=seed,arm=arm,training=meta)
                raw[seed,arm] = scores
            initial = [fits[f'{seed}-{a}']['training']['initial_shared_sha256'] for a in ARMS]
            require(len(set(initial))==1, f'unpaired initial weights at seed {seed}')
        agg,paired,primary = summarize(fits,raw)
        return dict(runtime=runtime,seed_order=list(SEEDS),primary=primary,fits=fits,aggregate=agg,paired=paired,
                    consistency_checks=check_summary(fits),
                    verified_weight_bytes=not missing,missing_weight_files=missing,
                    estimate_notes=[
                        'F1 is the arithmetic mean of per-board live-cell F1, with empty/empty scored as 1.',
                        'Primary is tied_final minus regular_final, averaging generations 1 to 7 at requested T=8.',
                        'Across-seed means and paired differences have untruncated two-sided 95% Student t intervals (df=3); four fits give limited precision.',
                        'Conditional F1 intervals resample the 64 test boards 2,000 times with identical indices across arms and depths.',
                        'Exact fractions over single-seed soups and exact counts over four seeds use 95% Wilson intervals.',
                        'Patterns are fixed fixtures. A null first_error means the complete observed prefix was exact.',
                        'Matrix row is exit 1..8, column is truth generation 1..8. Shifted F1 uses column (exit mod 8)+1.',
                    ])
    finally:
        evidence.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('output',type=Path,nargs='?',default=HERE/'summary.json')
    parser.add_argument('--repo',type=Path,default=HERE,help='Git checkout containing the pinned experiment commit')
    parser.add_argument('--slim',action='store_true',help='Allow omitted weight bytes when all 24 original hashes are retained')
    args = parser.parse_args()
    result = audit(args.results,args.repo,args.slim)
    args.output.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
    print(f"Verified {len(result['fits'])} fits. Wrote {args.output}")
