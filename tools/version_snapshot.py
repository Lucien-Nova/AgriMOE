"""Copy small experiment source files without changing frozen output artifacts."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES={'.py','.sh'}
SOURCE_NAMES={'config.json','protocol.md','FINDINGS.md'}
MAX_BYTES=2*1024*1024


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def candidates(root:Path):
    outputs=root/'outputs'
    if not outputs.is_dir():return
    for directory in sorted(outputs.iterdir()):
        if directory.is_symlink() or not directory.is_dir():continue
        for path in sorted(directory.iterdir()):
            if path.is_symlink() or not path.is_file():continue
            if path.suffix not in SOURCE_SUFFIXES and path.name not in SOURCE_NAMES:continue
            if path.stat().st_size>MAX_BYTES:raise ValueError(f'Oversized source candidate: {path.relative_to(root)}')
            yield path


def snapshot(root:Path)->dict:
    root=root.resolve();destination=root/'experiment_snapshots'
    entries=[]
    for source in candidates(root):
        relative=source.relative_to(root/'outputs');target=destination/relative
        digest=sha256(source)
        if target.exists():
            if sha256(target)!=digest:raise ValueError(f'Existing snapshot differs: {target.relative_to(root)}')
        else:
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        if sha256(target)!=digest or sha256(source)!=digest:raise ValueError('Source changed while copying')
        entries.append({'source':str(source.relative_to(root)),'snapshot':str(target.relative_to(root)),
                        'sha256':digest,'bytes':source.stat().st_size})
    payload={'format_version':1,'scope':'Top-level source/config/protocol files in each experiment output directory; no weights, predictions or references',
             'artifacts':entries}
    destination.mkdir(exist_ok=True)
    manifest=destination/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=payload:raise ValueError('Snapshot manifest differs; create a new versioned snapshot instead')
    else:
        with manifest.open('x') as stream:json.dump(payload,stream,indent=2,ensure_ascii=False);stream.write('\n')
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();payload=snapshot(args.root)
    print(f"SOURCE_SNAPSHOTS_VERIFIED: {len(payload['artifacts'])}")

if __name__=='__main__':main()
