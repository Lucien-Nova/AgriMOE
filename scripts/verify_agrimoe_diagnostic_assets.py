"""Byte-only integrity audit of assets protected during bounded diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def verify_assets(root: Path, snapshot: dict) -> dict:
    assets = snapshot.get('assets', [])
    if not assets or snapshot.get('references_parsed') is not False:
        raise ValueError('Missing byte-only protected asset snapshot')
    paths = [row['path'] for row in assets]
    if len(set(paths)) != len(paths):
        raise ValueError('Duplicate protected path')
    records = []
    for row in assets:
        path = root / row['path']
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'Invalid protected asset: {row["path"]}')
        observed = digest(path)
        if observed != row['sha256'] or path.stat().st_size != row['size']:
            raise ValueError(f'Protected asset changed: {row["path"]}')
        records.append({'path': row['path'], 'sha256': observed, 'unchanged': True})
    return {'status': 'PROTECTED_ASSETS_PASS', 'references_parsed': False,
            'formal_test_forwards': 0, 'assets': records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify_assets(ROOT, json.loads(args.snapshot.read_text()))
    result['snapshot_sha256'] = digest(args.snapshot)
    if args.output.exists():
        if json.loads(args.output.read_text()) != result:
            raise ValueError('Existing integrity result differs')
    else:
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'asset_count': len(result['assets'])}))


if __name__ == '__main__':
    main()
