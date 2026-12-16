#!/usr/bin/env python3
"""Extract the pinned WO-B tensors from a local Blackfrost 1214 HF snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

SHA256 = '59280fabec4e237aeaf4444051675c0e207a9587c8c1f7bb847d4af19f0062de'
SIZE = 1091592192
PARTS = {'weight': ('F8_E4M3', [5120, 8192]), 'scale': ('F8_E8M0', [160, 256])}
NAMES = {f'layers.{layer}.attn.wo_b.{part}': spec
         for layer in range(14, 40) for part, spec in PARTS.items()}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_header(f):
    size, = struct.unpack('<Q', f.read(8))
    require(2 <= size <= 8_000_000, 'invalid header length')
    return 8 + size, json.loads(f.read(size))


def plan(snapshot):
    files = list((snapshot / 'DWM_RECIPE').rglob('materialized-verification.json'))
    require(len(files) == 1, 'expected one DWM verification manifest')
    ver = json.loads(files[0].read_bytes())
    require(ver['all_non_target_bytes_equal'] is True and ver['all_passed'] is True
            and len(ver['records']) == 26, 'wrong or incomplete DWM verification')
    header, pieces, offset = {}, [], 0
    for record in sorted(ver['records'], key=lambda r: r['shard']):
        shard = record['shard']
        require(Path(shard).name == shard and shard.endswith('.safetensors'), 'invalid shard')
        path = snapshot / shard  # HF snapshot files may be symlinks into the blob store.
        with path.open('rb') as src:
            start, table = read_header(src)
            for name, digest in sorted(record['patched_tensors'].items()):
                require(name in NAMES and name not in header, 'unexpected or duplicate tensor')
                dtype, shape = NAMES[name]
                entry = table[name]
                lo, hi = entry['data_offsets']
                count = shape[0] * shape[1]
                require(entry['dtype'] == dtype and entry['shape'] == shape
                        and 0 <= lo < hi and hi - lo == count
                        and start + hi <= os.fstat(src.fileno()).st_size, f'bad layout for {name}')
                header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + count])
                pieces.append((path, start + lo, count, digest))
                offset += count
    require(header.keys() == NAMES.keys(), 'incomplete 1214 tensor set')
    raw = json.dumps(header, separators=(',', ':')).encode()
    raw += b' ' * (-(8 + len(raw)) % 4096)
    require(8 + len(raw) + offset == SIZE, 'unexpected output size')
    return struct.pack('<Q', len(raw)) + raw, pieces


def verify(path):
    with path.open('rb') as f:
        require(os.fstat(f.fileno()).st_size == SIZE and
                hashlib.file_digest(f, 'sha256').hexdigest() == SHA256, 'incorrect sidecar')
        f.seek(0)
        return read_header(f)


def extract(snapshot, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    header, pieces = plan(snapshot)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent) as tmp:
        tmp.write(header)
        for path, start, size, digest in pieces:
            with path.open('rb') as src:
                src.seek(start)
                data = src.read(size)
            require(len(data) == size and hashlib.sha256(data).hexdigest() == digest,
                    f'bad tensor in {path.name}')
            tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        verify(Path(tmp.name))
        os.fchmod(tmp.fileno(), 0o444)
        os.link(tmp.name, out)  # atomically create, never replace an existing file


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('directory', type=Path, help='dedicated output directory')
    args = parser.parse_args()
    output = args.directory / 'extra.safetensors'
    extract(args.snapshot, output)
    print(SHA256, output)
