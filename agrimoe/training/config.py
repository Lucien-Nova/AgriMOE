"""Load relocatable JSON command-line configurations."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path


def read_config(path: str | Path) -> dict:
    text = os.path.expandvars(Path(path).read_text())
    if '${' in text:
        raise ValueError(f'Unresolved environment variable in {path}')
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('Configuration must be a JSON object')
    return value


def parse_config_arguments(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Expand JSON arguments before CLI overrides and apply argparse validation."""
    parser.add_argument('--config', type=Path, help='JSON containing an arguments object')
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument('--config', type=Path)
    known, _ = probe.parse_known_args()
    expanded = []
    if known.config:
        arguments = read_config(known.config)['arguments']
        valid = {a.dest for a in parser._actions}
        if set(arguments) - valid:
            raise ValueError(f'Unknown configuration keys: {sorted(set(arguments) - valid)}')
        for name, value in arguments.items():
            flag = '--' + name.replace('_', '-')
            if value is True:
                expanded.append(flag)
            elif value is not False and value is not None:
                values = value if isinstance(value, list) else [value]
                expanded.extend([flag, *[str(item) for item in values]])
    return parser.parse_args([*expanded, *sys.argv[1:]])
