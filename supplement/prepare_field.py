"""Acquire only fixed public SEG-Y byte ranges, then prepare observed windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import struct
from time import perf_counter, sleep
from urllib.request import Request, urlopen
import zlib

from run import ARCHIVE, CONFIG, ROOT, field_run, np, read, set_mask, sha, dump


BASE = 'https://cmgds.marine.usgs.gov/data-releases/media/2023/10.5066-P9R3VW5H/'
TOKENS = {'line01': 'f1e81789c7ea4c1ead0fedd8f0a3158b', 'line02': 'd88feaae5670489da5b8591317be907f'}
CHUNK = 8 * 2**20
NS, CHANNELS, RECORD = field_run.NS, field_run.CHANNELS, field_run.RECORD
SHOT_BYTES = CHANNELS * RECORD
SHOTS = CONFIG['added_field_positions']


def write_bytes(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part')
    temp.write_bytes(payload)
    temp.replace(path)


def get_range(line, url, root, part):
    start, end = part * CHUNK, (part + 1) * CHUNK - 1
    old = ARCHIVE / 'phase1322' / 'transport' / f'{part:03}.ziprange'
    if line == 'line02' and old.exists():
        receipt = read(old.with_suffix('.json'))
        if (receipt['first'], receipt['last'], sha(old)) == (start, end, receipt['sha256']):
            return old, 'phase1322 verified range'
    path = root / 'transport' / f'{part:03}.ziprange'
    receipt = path.with_suffix('.json')
    note = read(receipt) if receipt.exists() else {}
    if path.exists() and path.stat().st_size == CHUNK and note.get('sha256') == sha(path):
        return path, 'verified local range'
    errors = note.get('errors', [])
    expected = f'bytes {start}-{end}/'
    for attempt in range(4):
        resource = url + (f'?range={start}-{end}&retry={attempt}' if attempt else '')
        req = Request(resource, headers={'Range': f'bytes={start}-{end}',
            'Accept-Encoding': 'identity', 'User-Agent': 'Mozilla/5.0'})
        try:
            with urlopen(req, timeout=22) as response:
                address = response.headers.get('Content-Range', '')
                if response.status != 206 or not address.startswith(expected):
                    raise ValueError(f'Unexpected range: {response.status} {address}')
                payload = response.read(CHUNK + 1)
            if len(payload) != CHUNK:
                raise ValueError(f'Unexpected response length: {len(payload)}')
            write_bytes(path, payload)
            dump(receipt, dict(range=address, sha256=sha(path), errors=errors))
            return path, 'USGS HTTPS range'
        except (OSError, ValueError) as error:
            errors.append(str(error))
            dump(receipt, dict(range=expected, errors=errors))
            print(f'{line} {part} retry {attempt}: {error}', flush=True)
            sleep(attempt + 1)
    raise RuntimeError(f'No verifiable range for {line} bytes {start}-{end}')


def acquire(line, folder):
    filename = f'2016-018-FA_Line-{line[-2:]}.sht-raw_geom.sgy'
    url = BASE + TOKENS[line] + '/' + filename + '.zip'
    target = 3600 + (SHOTS[-1] + 1) * SHOT_BYTES
    size, shot, ranges = 0, 0, []
    carry, received = bytearray(), {}
    inflater = zlib.decompressobj(-15)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, 32, 4):
            batch = pool.map(lambda part: get_range(line, url, folder, part), range(start, start+4))
            for part, (path, source) in enumerate(batch, start):
                block = path.read_bytes()
                ranges.append(dict(part=part, source=source, sha256=sha(path)))
                if not part:
                    sig, _, flags, method, _, _, _, _, _, n, extra = struct.unpack_from('<4s5H3I2H', block)
                    assert sig == b'PK\x03\x04' and not flags & 1 and method == 8
                    assert block[30:30+n] == filename.encode('ascii')
                    block = block[30+n+extra:]
                decoded = inflater.decompress(block, target-size)
                size += len(decoded)
                carry.extend(decoded)
                if not part:
                    header = bytes(carry[:3600])
                    binary = header[3200:]
                    config = tuple(struct.unpack_from('>H', binary, offset)[0] for offset in (16, 20, 24, 304))
                    assert config == (500, NS, 5, 0), config
                    write_bytes(folder / 'segy_header.bin', header)
                    del carry[:3600]
                while len(carry) >= SHOT_BYTES:
                    if shot in SHOTS:
                        dest = folder / 'sealed' / f'{shot:03}.shot'
                        write_bytes(dest, carry[:SHOT_BYTES])
                        received[str(shot)] = sha(dest)
                    del carry[:SHOT_BYTES]
                    shot += 1
                if size == target:
                    break
            if size == target:
                break
    assert size == target and not carry and set(received) == set(map(str, SHOTS))
    dump(folder / 'acquisition.json', dict(url=url, shots=received, ranges=ranges,
         header_sha256=sha(folder / 'segy_header.bin'), samples_per_trace=NS, nominal_channels=CHANNELS,
         sample_interval_us=500, sample_format='SEG-Y big-endian IEEE binary32', waveform_samples_decoded=0))


def prepare(line):
    started = perf_counter()
    folder = ROOT / 'data' / line
    if not (folder / 'acquisition.json').exists():
        acquire(line, folder)
    acquisition = read(folder / 'acquisition.json')
    set_mask(5)
    field_run.HERE, field_run.SHOTS = folder, tuple(SHOTS)
    # The existing prepare routine verifies shot hashes and headers before reading only retained receivers.
    field_run.prepare()
    note = read(folder / 'observed_receipt.json')
    with np.load(folder / 'observations.npz') as archive:
        obs = archive['y']
        assert obs.shape == (len(note['shots']), 9, 96) and np.isfinite(obs).all()
    offsets = np.array([row['offset_m'] for row in note['shots']])
    assert np.all(np.diff(offsets, axis=1) > 0) or np.all(np.diff(offsets, axis=1) < 0)
    dump(folder / 'admission.json', dict(shots=len(note['shots']), excluded=note['excluded'],
         configuration='72 channels, 500 us, 11000 samples, IEEE float32',
         selected_aperture_channels='16–56', shape=list(obs.shape),
         min_peak=min(row['known_peak'] for row in note['shots']),
         crossing_count=sum(row['supports_crossing'] is not None for row in note['shots']),
         distinct_ffids=len({row['ffid'] for row in note['shots']}),
         median_offset_spacing_m=float(np.median(abs(np.diff(offsets, axis=1)))),
         waveform_reference_decoded=0, seconds=perf_counter()-started,
         cached_ranges=sum('verified' in row['source'] for row in acquisition['ranges'])))
    print(f'{line}: observation-only admission passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('lines', nargs='+', choices=tuple(TOKENS))
    lines = parser.parse_args().lines
    for name in lines:
        try:
            prepare(name)
        except Exception as error:
            dump(ROOT / 'data' / name / 'failure.json', dict(error=repr(error)))
            print(f'{name}: {error!r}', flush=True)
            if len(lines) == 1:
                raise
