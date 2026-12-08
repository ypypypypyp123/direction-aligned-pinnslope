"""Observation preparation and matched training for the frozen supplement."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get('PINNSLOPE_ARCHIVE', ROOT.parent / 'archive')).resolve()
SYNTH, FIELD, MAIN = (ARCHIVE / name for name in ('phase1329', 'phase1330', 'phase1332'))
sys.path[:0] = [str(SYNTH), str(FIELD)]

import numpy as np
import torch
import audit
import classic
import data
import encoding
import field_run
import inputs
import model
import teachers
import trial

CONFIG = json.loads((ROOT / 'configs/protocol.json').read_text(encoding='utf-8'))
MASKS = {int(k): np.array(v) for k, v in CONFIG['masks'].items()}
DEFAULT = CONFIG['gabor']['default']
ARMS = ('original', 'direction')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix('.tmp').write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    path.with_suffix('.tmp').replace(path)


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    field_run.write_array(path, **arrays)


def verify_sources():
    for folder, names in (
        (SYNTH, ('data.py', 'encoding.py', 'trial.py', 'model.py', 'inputs.py', 'classic.py',
                 'reference.py', 'teachers.py', 'audit.py', 'score.py', 'score_metrics.py')),
        (FIELD, ('field_run.py', 'acquire.py', 'score_field.py')),
        (MAIN, ('run_ablations.py', 'score_ablations.py', 'results.json')),
    ):
        recorded = read(folder / 'completion.json')['hashes']
        for name in names:
            if sha(folder / name) != recorded[name]:
                raise ValueError(f'Historical source differs from its archived receipt: {folder / name}')
    assert trial.TOTAL == CONFIG['adam_steps'] and data.BATCH == CONFIG['observation_samples_per_step']


def set_mask(factor, *scoring_modules):
    known = MASKS[factor]
    missing = np.setdiff1d(np.arange(len(data.X)), known)
    obs = (known[:, None] * len(data.T) + np.arange(len(data.T))).ravel()
    values = dict(KNOWN=known, MISSING=missing, OBS_ID=obs,
                  MISS_ID=np.setdiff1d(np.arange(len(data.COORD)), obs))
    for module in (data, encoding, classic, inputs, field_run, teachers, trial, *scoring_modules):
        for key, value in values.items():
            if hasattr(module, key):
                setattr(module, key, value)
    return known, missing


def gabor(params):
    """Parameterize exactly three constants of the verified historical function."""
    if params == DEFAULT:
        return encoding.features
    sx, sq, w = params
    source = inspect.getsource(encoding.features)
    replacements = {
        'np.array([.083,.113])[band.ravel()]': f'(np.array([.083,.113])*{sq!r})[band.ravel()]',
        'sx = .29': f'sx = {sx!r}',
        'w = 2*np.pi*6': f'w = np.pi*{w!r}',
    }
    for before, after in replacements.items():
        assert source.count(before) == 1
        source = source.replace(before, after)
    namespace = vars(encoding).copy()
    exec(compile(source, '<verified Gabor parameter substitution>', 'exec'), namespace)
    return namespace['features']


def synth_observed(group, known):
    rows = []
    for k in range(data.COUNT):
        strong, weak = data.fields(data.scenario(group, k), data.X[known])[0]
        rng = np.random.default_rng(np.random.SeedSequence((132972, group, k, 0)))
        noise = rng.normal(0., (.022, .028, .034)[group], (len(data.X), len(data.T)))
        if group == 2:
            noise = (noise + .55*np.pad(noise[:, :-1], ((0, 0), (1, 0)))
                     + .4*np.pad(noise[:-1], ((1, 0), (0, 0)))) / np.sqrt(1 + .55**2 + .4**2)
        noisy = strong + noise[known]
        rows.extend((noisy + weak, noisy))
    return np.asarray(rows, dtype=np.float32)


def field_folder(name):
    if name == 'line03':
        return FIELD
    if name == 'line04':
        return MAIN / name
    return ROOT / 'data' / name


def load_observations(name, mode, factor):
    known, _ = set_mask(factor)
    if name.startswith('s'):
        i = int(name[1:])
        if mode == 'rate':
            return synth_observed(i, known), i, []
        path = SYNTH / 'observations.npz'
        assert sha(path) == read(SYNTH / 'observation_receipt.json')['sha256']
        with np.load(path) as archive:
            return archive['from_known'][i], i, []
    folder = field_folder(name)
    meta = read(folder / 'observed_receipt.json')
    assert meta['missing_traces_decoded'] == 0
    shots = meta['shots']
    if mode != 'rate':
        path = folder / 'observations.npz'
        assert sha(path) == meta['observation_sha256']
        with np.load(path) as archive:
            return archive['y'], 0, shots
    archive = read(folder / 'acquisition.json')
    common = np.array(sorted(set.intersection(*(set(v) for v in MASKS.values()))))
    aperture = field_run.HARDWARE
    assert common.tolist() == [0, 40]
    starts = field_run.STARTS
    y, metadata = [], []
    for row in shots:
        path = folder / 'sealed' / f"{row['shot']:03}.shot"
        assert sha(path) == archive['shots'][str(row['shot'])]
        endpoints = field_run.decode(path, aperture[common])
        windows = endpoints[:, starts[:, None] + np.arange(len(data.T))]
        selection = int(np.argmax(np.median(np.mean(windows**2, axis=-1), axis=0)))
        start = int(starts[selection])
        panel = field_run.decode(path, aperture[known])[:, start:start + len(data.T)]
        peak = float(np.abs(panel).max())
        assert peak > 0
        y.append(panel / peak)
        metadata.append(dict(row, first_ms=start, known_peak=peak))
    return np.asarray(y, dtype=np.float32), 0, metadata


def path_for(name, mode, factor):
    return ROOT / 'runs' / mode / name / f'mask{factor}'


def input_bundle(name, mode, factor):
    folder = path_for(name, mode, factor)
    record = folder / 'input_receipt.json'
    array = folder / 'observations.npz'
    if not record.exists():
        y, group, metadata = load_observations(name, mode, factor)
        dirs = encoding.infer_directions(y)
        save(array, y=y, directions=dirs)
        dump(record, dict(name=name, mode=mode, factor=factor, group=group, metadata=metadata,
                          known=MASKS[factor].tolist(), missing_traces_decoded=0, sha256=sha(array)))
    receipt = read(record)
    assert receipt['missing_traces_decoded'] == 0 and sha(array) == receipt['sha256']
    with np.load(array) as rows:
        return rows['y'], rows['directions'], receipt


def run_arm(name, mode, factor, seed, arm, variant, device):
    folder = path_for(name, mode, factor)
    stem = folder / f'{seed}_{arm}_{variant}'
    record, raw = stem.with_suffix('.json'), stem.with_suffix('.npz')
    set_mask(factor)
    y, dirs, receipt = input_bundle(name, mode, factor)
    if record.exists():
        note = read(record)
        assert note['sha256'] == sha(raw) and note['input_sha256'] == receipt['sha256']
        return
    started = perf_counter()
    trial.features = gabor(CONFIG['gabor'][variant])
    try:
        draws, note, state = trial.optimize(receipt['group'], seed,
            'original' if arm == 'original' else 'no_pretrain', y, dirs,
            (None, None), None, device)
    finally:
        trial.features = encoding.features
    assert note['direct_steps'] == state['direct_steps'] == 4000 and note['prelearn_steps'] == 0
    assert state['torch_rng'].numel() and state['cuda_rng'].numel()
    audit.audit_adam(state['adam'], 4000, 16)
    pred = draws[-1].copy().reshape(len(y), len(data.X), len(data.T))
    wave, _ = trial.new_models(1, seed, torch.device('cpu'))
    wave.load_state_dict({key: value[:1].cpu() for key, value in state['wave'].items()})
    features = gabor(CONFIG['gabor'][variant])(data.COORD, dirs[:1], note['variant'])[0]
    replay = model.unpack_prediction(wave, torch.as_tensor(features, dtype=torch.float32), np.abs(y[:1]).max(axis=(1, 2)))
    original = draws[-1, :1, data.MISS_ID].ravel()
    difference = float(np.linalg.norm(replay[:, data.MISS_ID].ravel()-original)/np.linalg.norm(original))
    assert difference < 2e-5, difference
    pred[:, MASKS[factor]] = y
    save(raw, prediction=pred)
    dump(record, dict(**note, name=name, mode=mode, mask=factor, seed=seed, method=arm,
                      config=variant, gabor_parameters=CONFIG['gabor'][variant], input_sha256=receipt['sha256'],
                      sha256=sha(raw), replay_first_panel_rel_l2=difference, seconds=perf_counter()-started,
                      terminal_wave_sha256=trial.tensor_digest(wave), optimizer_steps_verified=True))
    print(f'{mode} {name} {factor}x {seed} {arm} {variant}: {note["records"][-1]["training_seconds"]:.1f}s; replay {difference:.2g}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('priority', 'sensitivity', 'expand', 'new_field', 'replicate', 'verify'))
    selected = parser.parse_args().stage
    verify_sources()
    if selected == 'verify':
        print(torch.__version__, np.__version__, torch.cuda.is_available(), flush=True)
        return
    device = model.configure()
    if device.type != 'cuda':
        raise RuntimeError('A CUDA GPU is required for the frozen matched experiment')
    lock = ROOT / 'gpu.lock'
    with lock.open('x') as file:
        file.write(f'{os.getpid()}\n')
    try:
        def pairs(names, mode, factors, seeds):
            for name in names:
                for factor in factors:
                    for seed in seeds:
                        for arm in ARMS:
                            run_arm(name, mode, factor, seed, arm, 'default', device)
        if selected == 'priority':
            names = CONFIG['priority_rate_datasets']
            pairs(names, 'legacy', (5,), CONFIG['seeds'][2:])
            pairs(names, 'rate', MASKS, CONFIG['rate_seeds'])
        elif selected == 'expand':
            names = CONFIG['additional_rate_datasets']
            pairs(names, 'legacy', (5,), CONFIG['seeds'][2:])
            pairs(names, 'rate', MASKS, CONFIG['rate_seeds'])
        elif selected == 'new_field':
            for name in CONFIG['added_field_datasets']:
                if (field_folder(name) / 'admission.json').exists():
                    pairs((name,), 'legacy', (5,), CONFIG['seeds'])
        elif selected == 'replicate':
            pairs(('line04',), 'replication', (5,), (42,))
            folder = path_for('line04', 'replication', 5)
            archived = MAIN / 'line04/predictions.npz'
            assert sha(archived) == read(archived.parent / 'replay.json')['forecast_sha256']
            with np.load(archived) as source:
                labels = source['names'].tolist()
                comparisons = {}
                for arm in ARMS:
                    with np.load(folder / f'42_{arm}_default.npz') as output:
                        actual = output['prediction']
                    baseline = source['panels'][0, labels.index(arm)]
                    error = np.linalg.norm((actual-baseline)[:, data.MISSING]) / np.linalg.norm(baseline[:, data.MISSING])
                    comparisons[arm] = dict(relative_l2=float(error), exact=bool(np.array_equal(actual, baseline)))
            out = dict(passed=all(v['relative_l2'] < 2e-5 for v in comparisons.values()),
                       dataset='line04', seed=42, observed_only=True, comparisons=comparisons)
            dump(ROOT / 'independent_training_replication.json', out)
            assert out['passed'], comparisons
        else:
            for variant in CONFIG['gabor']:
                if variant != 'default':
                    for seed in CONFIG['rate_seeds']:
                        run_arm(CONFIG['sensitivity_dataset'], 'legacy', 5, seed, 'direction', variant, device)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
