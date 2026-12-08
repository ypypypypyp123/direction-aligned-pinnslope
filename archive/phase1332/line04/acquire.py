"""Fetch byte ranges of the fixed Line-04 prefix and seal prescribed shot records."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
import zlib

HERE = Path(__file__).resolve().parent
URL = ("https://cmgds.marine.usgs.gov/data-releases/media/2023/10.5066-P9R3VW5H/"
       "bf4898fa4d994fe8a54742fcfacf8e65/2016-018-FA_Line-04.sht-raw_geom.sgy.zip")
TOTAL = 19982874908
SHOTS = tuple(range(4, 115, 10))
NS, CHANNELS = 11000, 72
RECORD = 240 + NS * 4
SHOT_BYTES = CHANNELS * RECORD
CHUNK, MAX_PARTS = 8 * 2**20, 56
NEEDED = 3600 + (SHOTS[-1] + 1) * SHOT_BYTES


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_bytes(path, data):
    temporary = path.with_suffix(".part")
    temporary.write_bytes(data)
    temporary.replace(path)


def save_json(path, value):
    save_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def fetch(part):
    data_path = HERE / "transport" / f"{part:02}.partdata"
    receipt = data_path.with_suffix(".json")
    old = json.loads(receipt.read_text()) if receipt.exists() else {}
    if data_path.exists() and data_path.stat().st_size == CHUNK and old.get("sha256") == sha(data_path):
        return data_path
    first, last = part * CHUNK, (part + 1) * CHUNK - 1
    expected = f"bytes {first}-{last}/{TOTAL}"
    errors = old.get("failures", [])
    for retry in range(4):
        try:
            req = Request(URL if retry % 2 == 0 else f"{URL}?range={first}-{last}",
                          headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity",
                                   "User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=24) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Unexpected HTTP status or range: {response.status} {response.headers.get('Content-Range')}")
                chunk = response.read(CHUNK + 1)
            if len(chunk) != CHUNK:
                raise ValueError(f"Wrong chunk length {len(chunk)}")
            save_bytes(data_path, chunk)
            save_json(receipt, dict(range=expected, sha256=sha(data_path), failures=errors))
            return data_path
        except (ValueError, OSError) as error:
            errors.append(str(error))
            save_json(receipt, dict(range=expected, failures=errors))
            print(f"Retry range {part}: {error}", flush=True)
            time.sleep(1 + retry)
    raise RuntimeError(f"Failed byte range {expected}")


def main():
    start = time.monotonic()
    for name in ("transport", "sealed"):
        (HERE / name).mkdir(exist_ok=True)
    received = {}
    size = 0
    carry = bytearray()
    shot = 0
    header_sha = None
    inflater = zlib.decompressobj(-15)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for first in range(0, MAX_PARTS, 4):
            for part, path in zip(range(first, min(first + 4, MAX_PARTS)),
                                  pool.map(fetch, range(first, min(first + 4, MAX_PARTS))), strict=True):
                data = path.read_bytes()
                if part == 0:
                    sig, _, flags, method, _, _, _, _, _, name_len, extra_len = struct.unpack_from("<4s5H3I2H", data)
                    expected = b"2016-018-FA_Line-04.sht-raw_geom.sgy"
                    if sig != b"PK\x03\x04" or flags & 1 or method != 8 or data[30:30+name_len] != expected:
                        raise ValueError("Unexpected ZIP format or archive member")
                    data = data[30 + name_len + extra_len:]
                block = inflater.decompress(data, NEEDED - size)
                size += len(block)
                carry.extend(block)
                if part == 0:
                    file_header = bytes(carry[:3600])
                    binary = file_header[3200:]
                    config = tuple(struct.unpack_from(">H", binary, offset)[0] for offset in (16, 20, 24, 304))
                    if config != (500, NS, 5, 0):
                        raise ValueError(f"Unexpected SEG-Y interval, samples, format or extended headers: {config}")
                    save_bytes(HERE / "segy_header.bin", file_header)
                    header_sha = sha(HERE / "segy_header.bin")
                    del carry[:3600]
                while len(carry) >= SHOT_BYTES:
                    if shot in SHOTS:
                        dest = HERE / "sealed" / f"{shot:03}.shot"
                        save_bytes(dest, carry[:SHOT_BYTES])
                        received[str(shot)] = sha(dest)
                    del carry[:SHOT_BYTES]
                    shot += 1
                print(f"Range {part:02}: encountered {shot} complete shots", flush=True)
                if size == NEEDED:
                    break
            if size == NEEDED:
                break
    if set(received) != set(map(str, SHOTS)) or carry or size != NEEDED:
        raise RuntimeError("Bounded archive did not contain all required shots")
    save_json(HERE / "acquisition.json", dict(url=URL, shots=received, range_last=part,
              file_header_sha256=header_sha, seconds=time.monotonic()-start, waveform_samples_decoded=0))
    print("Acquisition complete, no waveform samples decoded.", flush=True)


if __name__ == "__main__":
    main()


