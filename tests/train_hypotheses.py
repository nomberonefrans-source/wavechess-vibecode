#!/usr/bin/env python3
"""Farm hypotheses with in-engine self-play: parallel shards, then one safe merge."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', default='target/release/wavechess')
    p.add_argument('--hypotheses', type=Path, default=Path('hypotheses.json'))
    p.add_argument('--games', type=int, default=1000)
    p.add_argument('--batch', type=int, default=100)
    p.add_argument('--nodes', type=int, default=384)
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    p.add_argument('--time-budget', type=float, default=0, help='seconds; 0 = no limit')
    a = p.parse_args()
    if min(a.games, a.batch, a.nodes, a.workers) < 1:
        p.error('games, batch, nodes and workers must be positive')
    engine = str(Path(a.engine).resolve(strict=True))
    start, done, previous = time.monotonic(), 0, None
    seed = stored_games(a.hypotheses) + 1
    while done < a.games:
        if a.time_budget and time.monotonic() - start >= a.time_budget:
            break
        size = min(a.batch, a.games - done)
        with tempfile.TemporaryDirectory(prefix='shards-') as folder:
            jobs, shards = [], []
            for i in range(min(a.workers, size)):
                count = size // a.workers + (i < size % a.workers)
                shard = Path(folder) / f'worker_{i}.json'
                jobs.append(subprocess.Popen([engine, 'farm', '--games', str(count), '--seed', str(seed),
                                              '--nodes', str(a.nodes), '--hypotheses', str(a.hypotheses),
                                              '--out', str(shard)]))
                shards.append(str(shard))
                seed += count
            codes = [job.wait() for job in jobs]
            if any(codes):
                sys.exit(f'worker failed: {codes}; {a.hypotheses} keeps the last checkpoint')
            report = subprocess.run([engine, 'merge', str(a.hypotheses), *shards],
                                    check=True, capture_output=True, text=True).stdout.strip()
        shutil.copyfile(a.hypotheses, a.hypotheses.with_suffix('.checkpoint'))
        done += size
        fields = dict(x.split('=') for x in report.split())
        nps = int(fields['nps'])
        change = '' if previous is None else f' nps_change={nps - previous:+d}'
        previous = nps
        print(f'batch_games={size} total={done} {report}{change}', flush=True)


def stored_games(path):
    """Continue the deterministic game numbering of earlier runs."""
    if not path.exists():
        return 0
    import json
    return json.loads(path.read_text())['games']


if __name__ == '__main__':
    main()
