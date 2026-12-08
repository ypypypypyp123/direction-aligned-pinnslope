"""Build paired block-bootstrap summaries, tables and publication figures."""
from collections import defaultdict
import csv
from pathlib import Path

from run import CONFIG, MASKS, ROOT, data, np, path_for, read, sha
from evaluate import field_truth, write_csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHOD_LABELS = dict(original='PINNslope', direction='Direction only', dual_dip='Classical two-dip fit',
    linear='Linear interpolation', mssa='Frequency–space MSSA', direct_prior='Direct event prior',
    directional_sparse='Directional sparse fit')
DATA_LABELS = dict(s0='Straight', s1='Curvature and phase', s2='Moveout and wavelet mismatch',
                  **{f'line{i:02}': f'USGS Line {i:02}' for i in range(1, 5)})
PLOT_METHODS = ('original', 'direction', 'dual_dip', 'mssa', 'linear')
STYLE = [('#2c5a88', 'o', '-'), ('#bd5005', 's', '-'), ('#007650', '^', '--'),
         ('#7c4a82', 'D', '-.'), ('#474747', 'v', ':')]
NMSE = ('nmse', 'waveform_nmse')
TIME = ('timing_mae_ms', 'strong_timing_mae')


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def quantile(values):
    good = values[np.isfinite(values)]
    return np.quantile(good, [.025, .975]).tolist() if good.size else ['', '']


def scalar(value):
    return float(value) if np.isfinite(value) else ''


def intervals(rows):
    by_metric = defaultdict(list)
    for row in rows:
        by_metric[row['metric']].append(row)
    for metric, group in by_metric.items():
        head = group[0]
        name = head['dataset']
        units = sorted({int(row['position']) for row in group})
        if name.startswith('line'):
            if name == 'line04':
                schedule = list(range(4, 115, 10))
            elif name == 'line03':
                schedule = list(range(4, 60, 5))
            else:
                schedule = CONFIG['added_field_positions']
            slot = {position: index // 2 for index, position in enumerate(schedule)}
            blocks = [np.flatnonzero(np.array([slot[k] for k in units]) == i)
                      for i in sorted({slot[k] for k in units})]
        else:
            blocks = [np.array([i]) for i in range(len(units))]
        nblocks = len(blocks)
        choose = np.random.default_rng(714195).multinomial(nblocks, np.full(nblocks, 1/nblocks),
                                                           size=CONFIG['bootstrap_draws'])
        methods = sorted({(row['method'], row['configuration']) for row in group})
        cells = defaultdict(list)
        for row in group:
            cells[row['method'], row['configuration']].append(row)
        units_by_model, draws, pool, seed_stats, seed_detail = {}, {}, {}, {}, []
        for key, subset in cells.items():
            seeds = sorted({row['seed'] for row in subset})
            value = {(int(row['position']), row['seed']): (float(row['numerator']), float(row['denominator']))
                     for row in subset}
            assert len(value) == len(subset) == len(seeds)*len(units)
            data_array = np.array([[value[unit, seed] for unit in units] for seed in seeds])
            paired = data_array.mean(axis=0)
            block_values = np.stack([paired[block].sum(axis=0) for block in blocks])
            draws[key] = ratio(*(choose @ block_values).T)
            pool[key] = float(ratio(*paired.sum(axis=0)))
            units_by_model[key] = ratio(*paired.T)
            seed_vals = ratio(*data_array.sum(axis=1).T)
            seed_stats[key] = (len(seeds) if seeds != [''] else 0,
                               np.mean(seed_vals), np.std(seed_vals, ddof=1) if len(seeds) > 1 else np.nan)
            seed_detail.extend((key, seed, score) for seed, score in zip(seeds, seed_vals, strict=True) if seed)
        common = dict(dataset=name, experiment=head['experiment'], mask=int(head['mask']),
                      retained=int(head['retained']), missing=int(head['missing']), fraction=float(head['fraction']),
                      units=len(units), bootstrap_units=nblocks, metric=metric)
        for key in methods:
            low, high = quantile(draws[key])
            nseeds, seedmean, seedsd = seed_stats[key]
            yield 'model', dict(**common, method=key[0], configuration=key[1], estimate=scalar(pool[key]),
                                low95=low, high95=high, seed_count=nseeds,
                                seed_mean=scalar(seedmean), seed_sd=scalar(seedsd))
            if key == ('direction', 'default'):
                comparisons = [candidate for candidate in methods if candidate[1] == 'default' and candidate != key]
            else:
                comparisons = [('direction', 'default')] if key[1] != 'default' else []
            for base in comparisons:
                diffs = units_by_model[key]-units_by_model[base]
                denom = pool[base]
                rel_draws = 100*(1-ratio(draws[key], draws[base]))
                delta = pool[key]-pool[base]
                dlo, dhi = quantile(draws[key]-draws[base])
                lrel, hrel = quantile(rel_draws)
                unit_win = (diffs < 0)
                unit_valid = np.isfinite(diffs)
                won_by_block = [int(unit_win[block].sum()) for block in blocks]
                valid_by_block = [int(unit_valid[block].sum()) for block in blocks]
                win_lo, win_hi = quantile(ratio(choose @ won_by_block, choose @ valid_by_block))
                yield 'pair', dict(**common, method=key[0], configuration=key[1],
                    comparator=base[0], comparator_configuration=base[1], delta=scalar(delta),
                    delta_low95=dlo, delta_high95=dhi, relative_reduction_pct=scalar(100*(1-pool[key]/denom)) if denom else '',
                    reduction_low95=lrel, reduction_high95=hrel, units_improved=int(unit_win.sum()),
                    units_defined=int(unit_valid.sum()), improvement_fraction=scalar(ratio(unit_win.sum(), unit_valid.sum())),
                    improvement_fraction_low95=win_lo, improvement_fraction_high95=win_hi)
        for (method, cfg), seed, val in seed_detail:
            yield 'seed', dict(**common, method=method, configuration=cfg, seed=int(seed), estimate=scalar(val))


def number(value, digits=4):
    return f'{value:.{digits}f}' if value != '' else '--'


def table(path, rows, keys, headings, specs=None):
    if not rows:
        return
    write_csv(path.with_suffix('.csv'), rows)
    texts = [r'\begin{tabular}{' + (specs or 'l' + 'r'*(len(keys)-1)) + '}', r'\toprule',
             ' & '.join(headings) + r' \\', r'\midrule']
    for row in rows:
        cells = [number(row[key]) if isinstance(row[key], float) else str(row[key]) for key in keys]
        texts.append(' & '.join(item.replace('_', r'\_').replace('%', r'\%').replace('–', '--') for item in cells) + r' \\')
    path.with_suffix('.tex').write_text('\n'.join(texts+[r'\bottomrule', r'\end{tabular}'])+'\n', encoding='utf-8')


def export(fig, name):
    folder = ROOT / 'figures'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f'{name}.pdf')
    fig.savefig(folder / f'{name}.png', dpi=350)
    plt.close(fig)


def plot_rates(models):
    names = [name for name in DATA_LABELS if {r['mask'] for r in models if r['experiment'] == 'rate' and r['dataset'] == name} == set(MASKS)]
    if not names:
        return
    ncols = min(len(names), 3)
    nrows = (len(names)+ncols-1)//ncols
    fig, slots = plt.subplots(nrows, ncols, figsize=(3.15*ncols, 2.75*nrows), layout='constrained', squeeze=False)
    for index, (ax, name) in enumerate(zip(slots.flat, names)):
        for method, (color, marker, style) in zip(PLOT_METHODS, STYLE, strict=True):
            group = sorted([r for r in models if r['experiment'] == 'rate' and r['dataset'] == name and
                            r['method'] == method and r['metric'] in NMSE], key=lambda r: r['mask'])
            x = [100*r['fraction'] for r in group]
            vals = [r['estimate'] for r in group]
            ax.plot(x, vals, color=color, linestyle=style, marker=marker, markersize=4, label=METHOD_LABELS[method])
            if method in ('direction', 'original'):
                ax.fill_between(x, [r['low95'] for r in group], [r['high95'] for r in group], color=color, alpha=.10)
        ax.set(title=f'({chr(97+index)}) {DATA_LABELS[name]}', xlabel='Missing receivers (%)', ylabel='Missing-trace NMSE')
        ax.grid(axis='y', color='#ddd', linewidth=.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xticks([100*(41-len(m))/41 for m in MASKS.values()], ['48.8', '63.4', '73.2', '78.0'])
    for ax in list(slots.flat)[len(names):]:
        ax.set_axis_off()
    handles, labels = slots[0, 0].get_legend_handles_labels()
    columns = {1: 2, 2: 3, 3: 5}[ncols]
    fig.legend(handles, labels, loc='outside upper center', ncol=min(len(labels), columns), frameon=False, fontsize=8)
    export(fig, 'missing_rate_nmse')


def plot_gabor(models):
    if {r['configuration'] for r in models} != set(CONFIG['gabor']):
        return
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 4.5), layout='constrained')
    branches = [(('sx_020','default','sx_038'), [.20,.29,.38], 'Spatial width'),
                (('sq_075','default','sq_125'), [.75,1.,1.25], 'Transverse width scale'),
                (('w_08pi','default','w_16pi'), [8,12,16], 'Carrier frequency / π')]
    for i, metric in enumerate((NMSE, TIME)):
        combined = [r for r in models if r['metric'] in metric]
        lookup = {r['configuration']: r for r in combined}
        limits = np.array([[float(r['low95']), float(r['high95'])] for r in combined])
        bottom, top = limits.min(), limits.max()
        pad = max((top-bottom)*.07, .001)
        for ax, (keys, x, label) in zip(axes[i], branches, strict=True):
            values = [float(lookup[k]['estimate']) for k in keys]
            bounds = np.array([[float(lookup[k][f]) for k in keys] for f in ('low95', 'high95')])
            ax.plot(x, values, color='#bd5005', marker='s', markersize=4)
            ax.fill_between(x, *bounds, color='#bd5005', alpha=.15)
            ax.set(xlabel=label, ylabel=('Missing-trace NMSE', 'Timing MAE (samples)')[i], ylim=(bottom-pad, top+pad), xticks=x)
            ax.grid(axis='y', color='#ddd', linewidth=.6)
            ax.spines[['top', 'right']].set_visible(False)
    export(fig, 'gabor_sensitivity')


def plot_gathers(models):
    name = 'line04'
    factors = list(MASKS)
    if {r['mask'] for r in models if r['experiment'] == 'rate' and r['dataset'] == name} != set(factors):
        return
    fig, axes = plt.subplots(len(factors), 6, figsize=(10, 7.6), layout='constrained', sharex=True, sharey=True)
    for i, factor in enumerate(factors):
        folder = path_for(name, 'rate', factor)
        known = MASKS[factor]
        receipt = read(folder / 'input_receipt.json')
        with np.load(folder / 'observations.npz') as obs:
            obs_values = obs['y']
        ref, peaks = field_truth(name, receipt, known, obs_values)
        normalized = ref[0] / np.abs(ref[0, [0,40]]).max()
        peak_scale = peaks[0] / np.abs(ref[0, [0,40]]).max()
        shown = np.full_like(normalized, np.nan)
        shown[known] = obs_values[0]*peak_scale
        prediction = []
        for method in ('original', 'direction'):
            path = folder / f'42_{method}_default.npz'
            assert sha(path) == read(path.with_suffix('.json'))['sha256']
            with np.load(path) as a:
                prediction.append(a['prediction'][0]*peak_scale)
        with np.load(folder / 'classical.npz') as a:
            n = list(a['names'])
            prediction.extend(a['predictions'][n.index(method),0]*peak_scale for method in ('dual_dip','mssa'))
        for j, (ax, panel) in enumerate(zip(axes[i], (normalized, shown, *prediction), strict=True)):
            if j == 1:
                ax.set_facecolor('#e3e3e3')
            image = ax.pcolormesh(np.arange(16,58)-.5, np.arange(97)-.5, panel.T,
                                  vmin=-.45, vmax=.45, cmap='RdBu_r', shading='flat')
            ax.set_ylim(95.5, -.5)
            ax.set_xticks([16, 36, 56])
            if i == 0:
                ax.set_title(('Recorded reference','Retained traces','PINNslope','Direction only','Two-dip fit','MSSA')[j])
            if j == 0:
                ax.set_ylabel(f'{factor}×  |  {len(known)} retained', labelpad=4)
    fig.suptitle(f"USGS Line 04 · fixed first shot (FFID {receipt['metadata'][0]['ffid']}) · seed 42", fontsize=10)
    fig.supylabel('Time (ms from window start)', fontsize=9)
    axes[-1, 2].set_xlabel('Receiver channel', x=1.06, fontsize=9)
    fig.colorbar(image, ax=axes, location='bottom', shrink=.6, label='Signed amplitude / common observed peak', extend='both')
    export(fig, 'missing_rate_reconstructions')


def load_raw(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def main():
    all_rows = defaultdict(list)
    for source in sorted((ROOT / 'metrics').glob('*_mask[2345].csv')):
        raw = load_raw(source)
        for key, row in intervals([r for r in raw if r['configuration'] == 'default']):
            all_rows[key].append(row)
        if raw[0]['dataset'] == CONFIG['sensitivity_dataset'] and raw[0]['experiment'] == 'legacy':
            matched = [r for r in raw if r['method'] == 'direction' and int(r['seed']) in CONFIG['rate_seeds']]
            for key, row in intervals(matched):
                all_rows['gabor_'+key].append(row)
    tables = ROOT / 'tables'
    tables.mkdir(exist_ok=True)
    model_rows, paired = all_rows['model'], all_rows['pair']
    write_csv(tables / 'all_models.csv', model_rows)
    write_csv(tables / 'all_paired_contrasts.csv', paired)
    write_csv(tables / 'per_seed_pooled.csv', all_rows['seed'])
    by_seed = defaultdict(dict)
    for row in all_rows['seed']:
        if row['configuration'] == 'default':
            key = tuple(row[field] for field in ('experiment','dataset','mask','metric','seed'))
            by_seed[key][row['method']] = row['estimate']
    seed_pairs = []
    for (mode, dataset, mask, metric, seed), by_method in by_seed.items():
        base, candidate = by_method['original'], by_method['direction']
        valid = base != '' and candidate != ''
        seed_pairs.append(dict(experiment=mode, dataset=dataset, mask=mask, metric=metric, seed=seed,
                               original=base, direction=candidate, delta=candidate-base if valid else '',
                               relative_reduction_pct=100*(1-candidate/base) if valid and base else ''))
    write_csv(tables / 'per_seed_paired.csv', seed_pairs)
    write_csv(tables / 'gabor_matched_contrasts.csv', all_rows['gabor_pair'])
    key = ('dataset','mask','retained','fraction','method','metric','estimate','low95','high95','seed_count','seed_sd')
    heads = ('Data','Mask','Kept','Missing fraction','Method','Metric','Estimate','2.5th','97.5th','Seeds','Seed SD')
    for stage, selection in (('rate', [r for r in model_rows if r['experiment'] == 'rate' and r['metric'] in NMSE+TIME]),
                             ('legacy', [r for r in model_rows if r['experiment'] == 'legacy' and r['configuration'] == 'default' and r['metric'] in NMSE+TIME])):
        table(tables / f'{stage}_main', selection, key, heads, 'lrrrllrrrrr')
    gabor = all_rows['gabor_model']
    table(tables / 'gabor_matched', gabor, ('configuration','metric','estimate','low95','high95','seed_sd'),
          ('Setting','Metric','Estimate','2.5th','97.5th','Seed SD'), 'llrrrr')
    plt.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42, 'font.size':8.5, 'axes.titlesize':9})
    plot_rates(model_rows)
    plot_gabor(gabor)
    plot_gathers(model_rows)
    print(f'Summarized {len(model_rows)} pooled metric rows and {len(paired)} paired comparisons.', flush=True)


if __name__ == '__main__':
    main()
