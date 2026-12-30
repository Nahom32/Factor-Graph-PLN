"""Matched warm query times and single-process peak RSS in fresh PeTTa hosts."""
import csv
import platform
import re
from statistics import median
import subprocess
import sys

from ..workloads import timed


def peak_kib(log, system):
    if system == 'darwin':
        return int(re.search(r'(\d+)\s+maximum resident set size', log)[1]) / 1024
    return int(re.search(r'peak_kib=(\d+)', log)[1])


def batch(home, source, expressions, timeout=180):
    peaks = []
    def execute(name, program, extended):
        path = home/'cost.metta'
        path.write_text(source + '\n' + program + '\n')
        opts = ['-l'] if sys.platform == 'darwin' else ['-f', 'peak_kib=%M']
        result = subprocess.run(['/usr/bin/time', *opts, 'swipl', '--stack_limit=8g',
                                 '-q', '-s', 'src/main.pl', '--', path.name, '-s'],
                                cwd=home, capture_output=True, text=True, timeout=timeout)
        if result.returncode or "ERROR:" in result.stderr:
            raise ValueError(result.stderr[-500:])
        peaks.append(peak_kib(result.stderr, sys.platform))
        return result.stdout

    return timed(execute, expressions, True), peaks[0]


def measure(home, source, expression):
    rows, peak = batch(home, source, [expression]*6)
    if any(answer != rows[0][1] for _, answer in rows):
        raise ValueError('unstable result')
    answer = rows[0][1]
    if answer[0] == 'SOLBP':
        answer = answer[-1]
    if not answer or answer[0] != 'Posterior' or answer[4] != 'Ok':
        raise ValueError('failed query')
    return median(ms for ms, _ in rows[1:]), peak


def jobs():
    from .network import Network, Node
    from .parameters import Parameter
    from .comparison import sobp
    from .loopy import controls, OPTIONS
    for name, _, model, target, obs in controls():
        if name not in ('product', 'diamond-wide', 'parallel-1'):
            continue
        scalar = sobp(model, target, obs, OPTIONS)
        joint = sobp(model, target, obs).replace('SOBP.run', 'Dep.run')
        yield name, scalar, joint
        if name == 'product':
            yield 'shared-product', scalar, joint.replace('Row q ', 'Row p ')
    chain = Network([Node('A', (), ('p',)), Node('B', ('A',), (0, 'q')),
                     Node('C', ('B',), (0, 'r')), Node('D', ('C',), (0, 's'))],
                    {k: Parameter('prior', (1, 1)) for k in 'pqrs'})
    yield 'four-product', sobp(chain, 'D', {}, OPTIONS), sobp(chain, 'D', {}).replace('SOBP.run', 'Dep.run')


def collect(home, source, output):
    rows = []
    for name, scalar, joint in jobs():
        commands = [('SOLBP', scalar), ('joint', joint)]
        for repeat in range(4):
            for method, expr in commands[::1 if repeat % 2 == 0 else -1]:
                ms, rss = measure(home, source, expr)
                rows.append(dict(case=name, repeat=repeat, method=method, warm_ms=ms,
                                 peak_kib=rss, host=platform.system(), arch=platform.machine()))
                print(name, repeat, method, ms, rss, flush=True)
    output.mkdir(exist_ok=True, parents=True)
    with (output/'dependence-cost.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
