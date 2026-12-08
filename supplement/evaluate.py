"""Predict classical controls, verify historical scores, and score frozen runs."""
import argparse
import csv
from time import perf_counter

from run import (ARMS, CONFIG, MAIN, MASKS, ROOT, SYNTH, data, dump, field_folder,
                 field_run, input_bundle, np, path_for, read, save, set_mask, sha, verify_sources)
import mssa
import score
import score_field
import score_metrics

SYN_METRICS = {**score.METRICS, 'weak_lost_rate': ('weak_miss', 'weak_traces'),
               'strong_lost_rate': ('strong_miss', 'strong_traces')}
CLASSIC = ('direct_prior', 'dual_dip', 'directional_sparse', 'linear', 'mssa')


def write_csv(path, records):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, records[0])
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def original_panels(name):
    path = MAIN / name / 'predictions.npz'
    receipt = read(path.parent / 'replay.json')
    completion = read(MAIN / 'completion.json')['hashes']
    assert receipt['passed'] and receipt['forecast_sha256'] == sha(path)
    if f'{name}/predictions.npz' in completion:
        assert completion[f'{name}/predictions.npz'] == sha(path)
    with np.load(path) as archive:
        return archive['names'].tolist(), archive['panels']


def field_truth(name, receipt, known, y):
    folder = field_folder(name)
    acquisition = read(folder / 'acquisition.json')
    references = []
    for row in receipt['metadata']:
        shot = row['shot']
        path = folder / 'sealed' / f'{shot:03}.shot'
        assert sha(path) == acquisition['shots'][str(shot)]
        start = row['first_ms']
        references.append(field_run.decode(path, field_run.HARDWARE)[:, start:start+len(data.T)])
    truth = np.stack(references)
    peaks = np.array([meta['known_peak'] for meta in receipt['metadata']])
    np.testing.assert_array_equal((truth[:, known] / peaks[:, None, None]).astype(np.float32), y)
    return truth, peaks


def synthetic_pair(present, absent, source):
    # The original scorer rejected a scene with no separable weak target. For
    # sparser/different masks only, check this and retain its waveform/strong metrics.
    components, templates, location, _ = data.fields(source, data.X[data.MISSING])
    similarity = (templates[0]*templates[1]).sum(1)/np.prod(np.linalg.norm(templates, axis=-1), axis=0)
    weak_mask = (np.abs(location[0]-location[1])*95 <= 16) & (np.abs(similarity) < .95)
    if weak_mask.any():
        return score.scored_pair(present, absent, source)
    strong, weak = components
    coef = score_metrics.signed_projection(present, templates)
    lag, miss = score_metrics.event_timing(present-coef[1, :, None]*templates[1], strong)
    return dict(sse=np.sum((present-strong-weak)**2), power=np.sum((strong+weak)**2),
                strong_lag_sum=lag.sum(), strong_miss=miss.sum(), strong_traces=len(lag),
                weak_traces=0, weak_error_sum=0., false_sum=0., false_half_count=0,
                weak_lag_sum=0., gain_times_truth=0., true_weak_power=0., weak_miss=0)


def compute_scores(name, prediction, receipt, known, missing, y, truth=None, peaks=None):
    if name.startswith('s'):
        output = []
        for scene in range(data.COUNT):
            point = synthetic_pair(prediction[2*scene, missing], prediction[2*scene+1, missing],
                                   data.scenario(receipt['group'], scene))
            output.append((scene, scene, {key: (point[n], point[d]) for key, (n, d) in SYN_METRICS.items()}))
        return output
    output = []
    for i, meta in enumerate(receipt['metadata']):
        a, b, _, _ = score_field.score_panel(truth[i], prediction[i] * peaks[i])
        error = prediction[i, missing].astype(float)*peaks[i]-truth[i, missing]
        independent = sum(float(trace@trace) for trace in error)
        # Float32 archived normalized predictions are multiplied by an np scalar
        # in the reference; compare at its rounding tolerance.
        np.testing.assert_allclose(a[0], independent, rtol=3e-7, atol=1e-12)
        output.append((meta['ffid'], meta['shot'], dict(zip(score_field.NAMES, zip(a, b), strict=True))))
    return output


def predict_classic(names, mode, factors):
    for name in names:
        for factor in factors:
            folder = path_for(name, mode, factor)
            receipt = folder / 'classical.json'
            path = folder / 'classical.npz'
            if receipt.exists():
                assert sha(path) == read(receipt)['sha256']
                continue
            tick = perf_counter()
            known, _ = set_mask(factor)
            y, dirs, _ = input_bundle(name, mode, factor)
            historical = {}
            if mode == 'legacy' and (MAIN / name / 'replay.json').exists():
                labels, archived = original_panels(name)
                historical = {label: archived[0, labels.index(label)] for label in CLASSIC if label in labels}
            fitted = {}
            if len(historical) < 4:
                fields = field_run.fixed_fields(y)
                np.testing.assert_array_equal(dirs, fields[0])
                fitted = dict(zip(CLASSIC[:4], fields[3], strict=True))
            values = [historical[key] if key in historical else fitted[key] for key in CLASSIC[:4]]
            adjusted = [mssa.fit(observation.astype(float), known, len(data.X), CONFIG['mssa']) for observation in y]
            values.append(np.stack([row[0] for row in adjusted]))
            values = np.stack(values)
            np.testing.assert_array_equal(values[:, :, known], np.broadcast_to(y, values[:, :, known].shape))
            save(path, names=CLASSIC, predictions=values)
            dump(receipt, dict(sha256=sha(path), reused=list(historical), target_waveform_samples_read=0,
                               mssa=[row[1] for row in adjusted], seconds=perf_counter()-tick))
            print(f'Classical {mode}/{name}/{factor}: {perf_counter()-tick:.1f}s', flush=True)


def run_rows(name, mode, factor):
    known, missing = set_mask(factor, score, score_metrics, score_field)
    folder = path_for(name, mode, factor)
    y, _, input_note = input_bundle(name, mode, factor)
    seeds = CONFIG['rate_seeds'] if mode == 'rate' else CONFIG['seeds']
    loaded = []
    for variant in CONFIG['gabor']:
        use_seeds = seeds if variant == 'default' else CONFIG['rate_seeds']
        pair = ARMS if variant == 'default' else ('direction',)
        if variant != 'default' and (mode != 'legacy' or name != CONFIG['sensitivity_dataset']):
            continue
        if variant != 'default' and not all((folder / f'{seed}_direction_{variant}.json').exists()
                                             for seed in use_seeds):
            continue
        for seed in use_seeds:
            for arm in pair:
                path = folder / f'{seed}_{arm}_{variant}.json'
                if path.exists():
                    info = read(path)
                    a = path.with_suffix('.npz')
                    assert sha(a) == info['sha256'] and info['input_sha256'] == input_note['sha256']
                    assert info['direct_steps'] == 4000 and info['optimizer_steps_verified']
                    with np.load(a) as z:
                        panel = z['prediction']
                    loaded.append((arm, seed, variant, panel, 'new replayed'))
    if mode == 'legacy' and (MAIN / name / 'replay.json').exists():
        labels, archived = original_panels(name)
        for index, seed in enumerate(CONFIG['rate_seeds']):
            for arm in ARMS:
                loaded.append((arm, seed, 'default', archived[index, labels.index(arm)], 'archived replayed'))
    for seed in seeds:
        present = {arm for arm, s, variant, *_ in loaded if s == seed and variant == 'default'}
        if present != set(ARMS):
            return []
        network_receipts = [folder / f'{seed}_{arm}_default.json' for arm in ARMS]
        if all(path.exists() for path in network_receipts):
            a, b = map(read, network_receipts)
            assert a['initial'] == b['initial'] and a['batch_chain'] == b['batch_chain']
    for file in folder.glob('*_direction_*.json'):
        a = read(file)
        if a['config'] == 'default':
            continue
        _, chain = trial_schedule(input_note['group'], known)
        assert a['batch_chain'] == chain
    metadata = folder / 'classical.json'
    if metadata.exists():
        path = folder / 'classical.npz'
        assert read(metadata)['sha256'] == sha(path)
        with np.load(path) as a:
            loaded.extend((key, '', 'default', pred, 'classical deterministic')
                          for key, pred in zip(a['names'], a['predictions'], strict=True))
    else:
        return []
    truth, peaks = field_truth(name, input_note, known, y) if name.startswith('line') else (None, None)
    rows = []
    for arm, seed, variant, panel, source in loaded:
        np.testing.assert_array_equal(panel[:, known], y)
        for unit, position, values in compute_scores(name, panel, input_note, known, missing, y, truth, peaks):
            for metric, (u, v) in values.items():
                rows.append(dict(dataset=name, experiment=mode, mask=factor, retained=len(known),
                    missing=len(missing), fraction=len(missing)/len(data.X), method=arm, seed=seed,
                    configuration=variant, unit=unit, position=position, metric=metric,
                    numerator=float(u), denominator=float(v), value=float(u/v) if v else '', origin=source))
    return rows


def trial_schedule(group, known):
    from run import model, trial
    return model.batch_schedule(group, (len(data.COORD), len(known)*len(data.T)),
                                CONFIG['adam_steps'], trial.FINETUNE_SALT)


def historical_audit():
    verify_sources()
    known, missing = set_mask(5, score, score_metrics, score_field)
    archive_results = read(MAIN / 'results.json')['datasets']
    rows, outputs = [], {}
    for name in CONFIG['legacy_seed_datasets']:
        y, _, note = input_bundle(name, 'legacy', 5)
        forecast_names, forecast = original_panels(name)
        truth, peaks = field_truth(name, note, known, y) if name.startswith('line') else (None, None)
        errors = []
        nmetric = 'waveform_nmse' if truth is None else 'nmse'
        tmetric = 'strong_timing_mae' if truth is None else 'timing_mae_ms'
        if truth is None:
            np.testing.assert_array_equal(__import__('inputs').capture(note['group']), y)
        for method in ARMS:
            arrays = forecast[:, forecast_names.index(method)]
            np.testing.assert_array_equal(arrays[:, :, known], np.broadcast_to(y, arrays[:, :, known].shape))
            points = [compute_scores(name, panel, note, known, missing, y, truth, peaks) for panel in arrays]
            for key in (nmetric, tmetric):
                sums = np.array([v[key] for each in points for _, _, v in each]).sum(axis=0)
                actual = float(sums[0]/sums[1])
                expected = archive_results[name]['pooled'][method][key]
                np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=1e-12)
                errors.append(abs(actual-expected))
                rows.append(dict(dataset=name, method=method, metric=key, recomputed=actual,
                                 archived=expected, absolute_difference=abs(actual-expected)))
        outputs[name] = dict(units=len(forecast[0, 0])//(2 if truth is None else 1),
                             comparisons=len(errors), max_absolute_difference=max(errors))
    write_csv(ROOT / 'metrics' / 'historical_score_audit.csv', rows)
    dump(ROOT / 'historical_audit.json', dict(passed=True, datasets=outputs, reference_version='phase1332',
         fold='historical two seed scores with original frozen masks/crops',
         source_audit='Original training and scoring, audit receipts, verified terminal outputs and original observed input identity'))
    print('Historical score audit passed.', flush=True)


def fixture():
    receipt = mssa.fixture()
    from run import gabor, encoding
    coords = data.COORD[[120, 900, 1400]]
    directions = np.array([[[-.3, .38], [-.35, .4]]])
    for variant, setting in CONFIG['gabor'].items():
        feature = gabor(setting)
        f, fx, ft = feature(coords, directions, 'oriented')
        assert f.shape == fx.shape == ft.shape == (1, 3, 80)
        for i, derivative in enumerate((fx, ft)):
            step = np.eye(2)[i]*1e-6
            estimate = (feature(coords+step, directions, 'oriented')[0] -
                        feature(coords-step, directions, 'oriented')[0])/(2e-6)
            np.testing.assert_allclose(derivative, estimate, rtol=1e-6, atol=2e-7)
    dump(ROOT / 'fixture.json', dict(mssa=receipt, gabor_all_variants_width_80=True,
                                   gabor_analytic_derivatives_checked=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('classic', 'score', 'audit', 'fixture'))
    parser.add_argument('--mode', choices=('rate', 'legacy'), default='legacy')
    parser.add_argument('--sets', nargs='+', default=CONFIG['legacy_seed_datasets'])
    args = parser.parse_args()
    verify_sources()
    if args.action == 'audit':
        historical_audit()
    elif args.action == 'fixture':
        fixture()
    elif args.action == 'classic':
        predict_classic(args.sets, args.mode, MASKS if args.mode == 'rate' else (5,))
    else:
        for name in args.sets:
            for factor in (MASKS if args.mode == 'rate' else (5,)):
                rows = run_rows(name, args.mode, factor)
                if rows:
                    write_csv(ROOT / 'metrics' / f'{args.mode}_{name}_mask{factor}.csv', rows)
                    print(f'Scored {args.mode}/{name}/{factor}: {len(rows)} records', flush=True)


if __name__ == '__main__':
    main()
