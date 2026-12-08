"""Verify the cross-mask common windows and common raw observations."""
from itertools import combinations

from run import CONFIG, MASKS, ROOT, dump, np, path_for, read, sha


def main():
    result = {}
    for name in CONFIG['priority_rate_datasets'] + CONFIG['additional_rate_datasets']:
        inputs, windows, masks = {}, {}, {}
        for factor, mask in MASKS.items():
            folder = path_for(name, 'rate', factor)
            note = folder / 'input_receipt.json'
            if not note.exists():
                continue
            r = read(note)
            path = folder / 'observations.npz'
            assert r['sha256'] == sha(path) and r['missing_traces_decoded'] == 0
            np.testing.assert_array_equal(r['known'], mask)
            with np.load(path) as arrays:
                y = arrays['y'].astype(float)
            if r['metadata']:
                windows[factor] = [(v['shot'], v['ffid'], v['first_ms']) for v in r['metadata']]
                y *= np.array([row['known_peak'] for row in r['metadata']])[:,None,None]
            inputs[factor] = y
            masks[factor] = mask
        maximum = 0.
        checked = 0
        for a, b in combinations(inputs, 2):
            if windows:
                assert windows[a] == windows[b]
            common = np.intersect1d(masks[a], masks[b])
            first, second = (inputs[f][:, np.searchsorted(masks[f], common)] for f in (a,b))
            if windows:
                np.testing.assert_allclose(first, second, rtol=3e-7, atol=1e-9)
            else:
                np.testing.assert_array_equal(first, second)
            maximum = max(maximum, float(np.max(np.abs(first-second))))
            checked += 1
        if checked:
            result[name] = dict(passed=True, factors=list(inputs), checked_pairs=checked,
                                identical_crop=bool(windows), max_unscaled_amplitude_difference=maximum)
    dump(ROOT / 'cross_mask_inputs_audit.json', dict(datasets=result))
    print(result, flush=True)


if __name__ == '__main__':
    main()
