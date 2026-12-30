"""Frozen, local development inputs for the paired comparison."""
from hashlib import sha256
import json

from ..catalog import ROOT

FOLDER = ROOT/'benchmarks/calibration'
PLAN = json.loads((FOLDER/'plan.json').read_text())


def fixtures():
    for name, digest in PLAN['inputs'].items():
        if sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError('changed calibration input '+name)
    rows = [json.loads(line) for line in
            (ROOT/'benchmarks/uncertainty-trials.jsonl').read_text().splitlines()]
    return [r for r in rows if r['design'] in PLAN['designs']]
