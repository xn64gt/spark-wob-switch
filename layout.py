#!/usr/bin/env python3
"""Check TP4 and candidate TP2 column splits without loading an inference runtime."""
import argparse
from pathlib import Path
from materialize import NAMES, verify, require


def pieces(row, ranks):
    require(len(row) % ranks == 0, 'incomplete partition')
    step = len(row) // ranks
    return [row[pos:pos + step] for pos in range(0, len(row), step)]


def check(path):
    start, header = verify(path)
    total = 0
    with path.open('rb') as f:
        for name, (dtype, shape) in NAMES.items():
            spec = header[name]
            require((spec['dtype'], spec['shape']) == (dtype, shape), 'bad metadata')
            f.seek(start + spec['data_offsets'][0])
            for _ in range(shape[0]):
                row = f.read(shape[1])
                require(len(row) == shape[1], 'short read')
                a, b, c, d = pieces(row, 4)
                require(pieces(row, 2) == [a + b, c + d], 'partition mismatch')
                total += len(row)
    print(f'{len(header)} tensors. TP4 {total//4:,} bytes/rank. TP2 {total//2:,} bytes/rank.')
    print('Column layout only. This does not test GPU execution or establish TP2 support.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    check(parser.parse_args().file)
