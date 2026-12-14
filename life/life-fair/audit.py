"""Audit Life predictions without importing PyTorch or running a model.

Run `python audit.py` next to life-fair-results.zip. Add --check to compare
the reconstruction to the committed summary.json. Requires NumPy and Git.
"""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE_DIR = 'experiments/loop-transformer'
TRAIN_COMMIT = '24a3843f379f525211beb8c75cfe9a063277cae2'
ARCHIVE_COMMIT = '1f9c7d507246bf8fec5a239eb03bc19e3700b270'
ARCHIVE_HASH = '6dd480ee3346dfdef040678db0e570639b837e12de01ad9a3e97b7e587ff3d50'
SEEDS = (17, 29, 43, 71)
ARMS = ('tied_every', 'regular_every')
BOARDS = ('glider', 'blinker', *(f'random_{i:02d}' for i in range(64)))
DEPTH = 32
CHECKPOINT_ARCHIVE = HERE.parent / 'life-loop/life-loop-results.zip'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def git_blob(commit, subpath):
    return subprocess.check_output(['git', 'show', f'{commit}:{SOURCE_DIR}/{subpath}'], cwd=HERE)


def members(archive):
    names = archive.namelist()
    require(len(names) == len(set(names)), 'duplicate ZIP member')
    return set(names)


def read_csv(raw, columns):
    reader = csv.DictReader(StringIO(raw.decode('utf-8')))
    require(reader.fieldnames == columns, f'unexpected columns {reader.fieldnames}')
    yield from reader


def read_hex(value):
    require(re.fullmatch('[0-9a-fA-F]{64}', value or ''), 'expected a 256-bit board')
    return np.frombuffer(bytes.fromhex(value), dtype=np.uint8)


def read_tables(result):
    board_bytes = result.read('boards.csv')
    pred_bytes = result.read('predictions.csv')
    inputs = {}
    for row in read_csv(board_bytes, ['board_id', 'input_hex']):
        key = row['board_id']
        require(key not in inputs, f'repeated input board {key}')
        inputs[key] = read_hex(row['input_hex'])
    require(set(inputs) == set(BOARDS), 'input bank differs from registration')
    indices = {b: i for i, b in enumerate(BOARDS)}
    shape = (len(ARMS), len(SEEDS), DEPTH, len(BOARDS))
    seen = np.zeros(shape, dtype=bool)
    packed = np.empty((*shape, 32), dtype=np.uint8)
    for row in read_csv(pred_bytes, ['seed', 'arm', 'board_id', 'generation', 'prediction_hex']):
        if row['arm'] not in ARMS:
            continue  # the archived run also holds a gated arm, which this repository leaves out
        step = int(row['generation'])
        require(1 <= step <= DEPTH, f'invalid generation {step}')
        key = (ARMS.index(row['arm']), SEEDS.index(int(row['seed'])), step - 1, indices[row['board_id']])
        require(not seen[key], f'duplicate prediction {key}')
        packed[key] = read_hex(row['prediction_hex'])
        seen[key] = True
    require(seen.all(), f'{(~seen).sum()} missing predictions')
    initial = np.unpackbits([inputs[b] for b in BOARDS], axis=-1).reshape(-1, 16, 16)
    hashes = {'boards.csv': digest(board_bytes), 'predictions.csv': digest(pred_bytes)}
    return initial, packed, hashes


def verify_provenance(prov, hashes, old, old_blob):
    require(prov['outputs_sha256'] == hashes, 'raw output hashes differ')
    require(prov['training_commit'] == TRAIN_COMMIT and prov['archive_commit'] == ARCHIVE_COMMIT,
            'upstream revisions differ')
    archived_path = 'life-loop/life-loop-results.zip'
    require(digest(old_blob) == ARCHIVE_HASH == prov['archive_sha256'], 'archive SHA-256 differs')
    require(old_blob == git_blob(ARCHIVE_COMMIT, archived_path), 'archive differs from pinned Git bytes')
    names = members(old)
    manifest = json.loads(old.read('manifest.json'))
    require(manifest['source_commit'] == TRAIN_COMMIT, 'archive manifest has different training revision')
    require(set(manifest['sha256']) == names - {'manifest.json'}, 'archive manifest inventory differs')
    for name, expected in manifest['sha256'].items():
        require(digest(old.read(name)) == expected, f'archive digest differs: {name}')

    commit = prov['source_commit']
    require(re.fullmatch('[0-9a-f]{40}', commit), 'evaluation commit must be a full Git revision')
    for filename in ('train.py', 'measure.py'):
        source = git_blob(TRAIN_COMMIT, f'life-loop/{filename}')
        require(source == old.read('source/' + filename), f'archived source differs: {filename}')
        require(digest(source) == prov['source_sha256'][filename], f'runtime digest differs: {filename}')
    evaluator = git_blob(commit, 'life-fair/evaluate.py')
    require(digest(evaluator) == prov['source_sha256']['evaluate.py'], 'evaluation SHA-256 differs')
    require({f'{s}-{a}' for a in ARMS for s in SEEDS} <= set(prov['jobs']), 'job grid differs')
    expected_config = {
        'seeds': list(SEEDS), 'random_board_seed': 481518,
        'random_boards': 64, 'requested_horizon': 8, 'last_generation': DEPTH,
        'regular_continuation': 'repeat layer 8 on continuous state', 'threshold': 'logit >= 0',
        'encoding': 'row-major 16x16, big bit order, hex',
    }
    require(all(prov['config'][k] == v for k, v in expected_config.items()), 'evaluation config differs')
    runtime = prov['runtime']
    require(runtime['dtype'] == 'float32' and runtime['device'] == 'cpu'
            and runtime['deterministic_algorithms'] and runtime['matmul_precision'] == 'highest',
            'arithmetic differs from registration')
    jobs = {}
    for seed in SEEDS:
        streams = set()
        for arm in ARMS:
            job = f'{seed}-{arm}'
            record = prov['jobs'][job]
            path = f'jobs/{job}/'
            fit = json.loads(old.read(path + 'train.json'))
            require(fit['seed'] == seed and fit['arm'] == arm and fit['source_commit'] == TRAIN_COMMIT,
                    f'archive fit identity differs: {job}')
            require(fit['checkpoint_sha256'] == digest(old.read(path + 'checkpoint.pt')), f'checkpoint hash: {job}')
            for key in ('seed', 'arm', 'checkpoint_sha256', 'params', 'board_stream_sha256',
                        'drawn_depth_sha256', 'used_depth_sha256', 'initial_shared_sha256'):
                require(record[key] == fit[key], f'{job} {key} differs')
            require(record['direct_native_g8_max_abs'] == 0., f'native forward mismatch in {job}')
            streams.add(tuple(fit[k] for k in ('board_stream_sha256', 'drawn_depth_sha256',
                                               'used_depth_sha256', 'initial_shared_sha256')))
            jobs[job] = {k: fit[k] for k in ('params', 'attempts', 'block_calls', 'depth_counts',
                                               'skipped_steps', 'checkpoint_sha256')}
        require(len(streams) == 1, f'training streams/initialization differ at seed {seed}')
    return jobs


def life_truth(initial):
    fixtures = np.zeros_like(initial)
    fixtures[0, (4, 5, 6, 6, 6), (5, 6, 4, 5, 6)] = 1
    fixtures[1, 7, 6:9] = 1
    fixtures[2:] = np.random.default_rng(481518).random((64, 16, 16)) < 0.30
    require(np.array_equal(initial, fixtures), 'registered starting boards differ')
    generations = []
    board = initial
    for _ in range(DEPTH):
        count = sum(np.roll(board, (dy, dx), (1, 2)) for dy in (-1, 0, 1)
                    for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
        board = ((count == 3) | ((count == 2) & (board != 0))).astype(np.uint8)
        generations.append(board)
    truth = np.stack(generations)
    require(np.array_equal(truth[3, 0], np.roll(initial[0], (1, 1), (0, 1))), 'glider oracle')
    require(np.array_equal(truth[1, 1], initial[1]), 'blinker oracle')
    return truth.reshape(DEPTH, len(BOARDS), 256)


def archived_patterns(old, packed):
    output = {}
    for i, arm in enumerate(ARMS):
        for j, seed in enumerate(SEEDS):
            job = f'{seed}-{arm}'
            with np.load(BytesIO(old.read(f'jobs/{job}/eval.npz')), allow_pickle=False) as data:
                length = 8 if arm == 'regular_every' else DEPTH
                ref = data['pattern_fp32'][:length, :2]
                current = packed[i, j, :length, :2]
                flips = np.unpackbits(ref ^ current, axis=-1).sum(axis=-1)
                output[job] = {'generations': length, 'different_cells': int(flips.sum()),
                               'cells_compared': int(flips.size * 256),
                               'different_frames': int(np.count_nonzero(flips)), 'frames_compared': flips.size}
    return output


def seed_estimate(values):
    """Seed is the unit of replication. Depth vectors are never pooled."""
    x = np.asarray(values, dtype=float)
    require(x.shape[0] == 4, 'four seed estimates required')
    mean = x.mean(axis=0)
    halfwidth = 3.182446305284263 * x.std(axis=0, ddof=1) / 2
    return {'by_seed': {str(s): v.tolist() for s, v in zip(SEEDS, x)},
            'mean': mean.tolist(), 't95': [(mean - halfwidth).tolist(), (mean + halfwidth).tolist()]}


def wilson(k, n):
    z = 1.959963984540054
    p = np.asarray(k) / n
    denom = 1 + z*z/n
    mid = (p + z*z / (2*n)) / denom
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return [np.where(p == 0, 0, mid - half).tolist(), np.where(p == 1, 1, mid + half).tolist()]


def seed_and_board_boot(by_board, indices):
    # The last axis indexes independent starting boards; all exits for
    # a given board stay together, and each condition sees the same indices.
    report = seed_estimate(by_board.mean(axis=-1))
    report['board_boot95'] = {
        str(s): np.quantile(b[indices].mean(axis=-1), [.025, .975]).tolist()
        for s, b in zip(SEEDS, by_board)}
    return report


def summarize(initial, packed, old):
    truth = life_truth(initial)
    pred = np.unpackbits(packed, axis=-1)
    exact = (pred == truth).all(axis=-1)
    through = np.logical_and.accumulate(exact, axis=2)
    tp = (pred & truth).sum(axis=-1)
    denom = pred.sum(axis=-1) + truth.sum(axis=-1)
    f1 = np.divide(2 * tp, denom, out=np.ones(tp.shape), where=denom > 0)
    metrics = {'exact': exact[..., 2:], 'exact_through': through[..., 2:], 'f1': f1[..., 2:]}
    curves = {}
    primary = {}
    pairs = {}
    changes = {}
    rng = np.random.default_rng(481519)
    indices = rng.integers(64, size=(10000, 64))
    for i, arm in enumerate(ARMS):
        curves[arm], primary[arm], changes[arm] = {}, {}, {}
        for name, rows in metrics.items():
            values = rows[i]
            curve = seed_estimate(values.mean(axis=-1))
            if name != 'f1':
                curve['by_seed_count'] = {str(seed): v.sum(axis=-1).tolist() for seed, v in zip(SEEDS, values)}
                curve['by_seed_wilson95'] = {
                    str(seed): wilson(v.sum(axis=-1), 64) for seed, v in zip(SEEDS, values)}
            curves[arm][name] = curve
            primary[arm][name] = seed_and_board_boot(values[:, :8].mean(axis=1), indices)
            delta = values[:, 31].astype(float) - values[:, 7]
            changes[arm][name] = seed_and_board_boot(delta, indices)
    for a, b in ((0, 1),):
        contrast = ARMS[a] + '-minus-' + ARMS[b]
        rows = {}
        for name, metric in metrics.items():
            diff = metric[a].astype(float) - metric[b]
            rows[name] = {'curve': seed_estimate(diff.mean(axis=-1)),
                          'average_1_to_8': seed_and_board_boot(diff[:, :8].mean(axis=1), indices),
                          'change_8_to_32': seed_and_board_boot(diff[:, 31] - diff[:, 7], indices)}
        pairs[contrast] = rows
    display, prefixes = {}, {}
    for j, board in enumerate(BOARDS[:3]):
        display[board], prefixes[board] = {}, {}
        for i, arm in enumerate(ARMS):
            at = exact[i, :, :, j].sum(axis=0)
            consecutive = through[i, :, :, j].sum(axis=0)
            display[board][arm] = {'exact_seeds': at.tolist(), 'exact_through_seeds': consecutive.tolist(),
                                   'exact_wilson95': wilson(at, 4), 'exact_through_wilson95': wilson(consecutive, 4)}
            lengths = through[i, :, :, j].sum(axis=1)
            prefixes[board][arm] = {'by_seed': dict(zip(map(str, SEEDS), map(int, lengths))),
                                    'censored_at': DEPTH, 'seeds_exact_through_32': int(consecutive[-1])}
    # Diagnose whether a wrong board is simply an empty output from the readout.
    empty_pred = ~pred[..., 2:, :].any(axis=-1)
    empty_truth = ~truth[:, 2:, :].any(axis=-1)
    empty_counts = {'truth': empty_truth.sum(axis=-1).tolist(), 'predicted': {
        arm: {str(seed): empty_pred[i, j].sum(axis=-1).tolist() for j, seed in enumerate(SEEDS)}
        for i, arm in enumerate(ARMS)}}
    archived = archived_patterns(old, packed)
    archived_totals = {key: sum(r[key] for r in archived.values()) for key in
                       ('different_cells', 'cells_compared', 'different_frames', 'frames_compared')}
    return dict(seeds=list(SEEDS), arms=list(ARMS), generations=list(range(1, DEPTH+1)), boards=len(BOARDS),
                prediction_rows=int(np.prod(packed.shape[:-1])), curves=curves, display=display, pattern_prefix=prefixes,
                average_1_to_8=primary, change_8_to_32=changes, paired=pairs,
                empty_random_boards=empty_counts, archived_fp32_patterns=archived,
                archived_fp32_pattern_totals=archived_totals)


def audit(path):
    old_blob = CHECKPOINT_ARCHIVE.read_bytes()
    with ZipFile(BytesIO(old_blob)) as old, ZipFile(path) as result:
        require(members(result) == {'boards.csv', 'predictions.csv', 'provenance.json'}, 'unexpected ZIP contents')
        initial, packed, hashes = read_tables(result)
        provenance = json.loads(result.read('provenance.json'))
        jobs = verify_provenance(provenance, hashes, old, old_blob)
        summary = summarize(initial, packed, old)
    summary.update(source_commit=provenance['source_commit'], runtime=provenance['runtime'],
                   archive_sha256=ARCHIVE_HASH, results_sha256=digest(path.read_bytes()), jobs=jobs)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('results', nargs='?', type=Path, default=HERE / 'life-fair-results.zip')
    cli.add_argument('summary', nargs='?', type=Path, default=HERE / 'summary.json')
    cli.add_argument('--check', action='store_true', help='Verify the existing summary without overwriting it.')
    args = cli.parse_args()
    summary = audit(args.results)
    if args.check:
        require(summary == json.loads(args.summary.read_text()), 'saved summary differs from reconstructed values')
    else:
        args.summary.write_text(json.dumps(summary, indent=1, allow_nan=False) + '\n')
    print(f"Verified {len(summary['jobs'])} checkpoints and {summary['prediction_rows']:,} predicted boards.")


if __name__ == '__main__':
    main()
