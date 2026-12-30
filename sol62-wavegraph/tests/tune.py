#!/usr/bin/env python3
"""Tune evaluation weights from game results only (SPSA), then gate them.

Each iteration plays theta+delta against theta-delta and moves theta towards the
winner. Games use a fixed time per move, so a slower setting pays for it. The
tuned weights replace weights.txt only if they beat the current ones in a match.
"""
import argparse
import json
import math
import multiprocessing
import os
import random
import time
from pathlib import Path

import chess.engine

from duel import elo, play

# name: (perturbation step, lower bound, upper bound)
SPACE = {
    'Control': (2, 0, 40), 'King': (3, 0, 60), 'Mob': (0.3, 0, 8),
    'XrayOwn': (0.12, 0, 1), 'XrayEnemy': (0.1, 0, 1), 'Flight': (7, 0, 150),
    'Pin': (4, 0, 80), 'Resonance': (2, 0, 50), 'Edge': (4, 0, 80), 'KProx': (2, 0, 50),
    'Box': (2, 0, 50), 'Region': (1.2, 0, 30), 'ReplyTau': (15, 5, 400),
    'RiskTau': (30, 0, 600), 'Counter1': (0.05, 0, 1), 'Counter2': (0.07, 0, 1),
    'Relief': (4, 0, 80), 'Cohesion': (2.5, 0, 50), 'Transport': (0.25, 0, 5),
    'KingShelter': (20, 0, 300), 'KingActivity': (8, 0, 150), 'Spectral': (4, 0, 50),
    'Chain Weight': (10, 0, 100), 'Reflect': (0.12, 0, 1), 'ReflectTau': (6, 1, 200),
}


def options(theta):
    return [f'Chain Weight={round(v)}' if name == 'Chain Weight' else f'W:{name}={v:.4g}'
            for name, v in theta.items()]


def current_weights(engine):
    """Weights the freshly built engine plays with (defaults plus weights.txt)."""
    with chess.engine.SimpleEngine.popen_uci([engine]) as e:
        return {name: float(e.options['Chain Weight' if name == 'Chain Weight' else f'W:{name}'].default)
                for name in SPACE}


def clip(name, value):
    return min(max(value, SPACE[name][1]), SPACE[name][2])


def match(pool, a, plus, minus, first_seed, pairs, movetime_ms):
    """Scores of `plus` per opening pair against `minus`."""
    job = argparse.Namespace(a=a.engine, b=a.engine, a_opt=plus, b_opt=minus, b_proto='uci',
                             b_depth=0, nodes=0, movetime_ms=movetime_ms, seed=first_seed)
    rows = sorted(pool.map(play, [(job, n) for n in range(2 * pairs)], chunksize=1))
    scores = [(rows[i][1] + rows[i + 1][1]) / 2 for i in range(0, len(rows), 2)
              if rows[i][1] is not None and rows[i + 1][1] is not None]
    if len(scores) < pairs / 2:
        raise SystemExit(f'too many broken games: {[r[2] for r in rows if r[2]][:3]}')
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', default='target/release/wavechess')
    p.add_argument('--state', type=Path, default=Path('tuning.json'))
    p.add_argument('--weights', type=Path, default=Path('weights.txt'))
    p.add_argument('--time-budget', type=float, default=7200, help='seconds of tuning')
    p.add_argument('--movetime-ms', type=int, default=40)
    p.add_argument('--batch', type=int, default=8, help='opening pairs per iteration')
    p.add_argument('--rate', type=float, default=0.3)
    p.add_argument('--gate-pairs', type=int, default=600)
    p.add_argument('--gate-movetime-ms', type=int, default=60)
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    a = p.parse_args()
    a.engine = str(Path(a.engine).resolve(strict=True))

    base = current_weights(a.engine)
    state = json.loads(a.state.read_text()) if a.state.exists() else {}
    theta = {name: clip(name, state.get('theta', {}).get(name, base[name])) for name in SPACE}
    iteration, seed = state.get('iterations', 0), state.get('next_seed', 1_000_000)

    def save(gate=None):
        history = state.get('gates', []) + ([gate] if gate else [])
        a.state.write_text(json.dumps({'iterations': iteration, 'next_seed': seed,
                                       'theta': {k: round(v, 4) for k, v in theta.items()},
                                       'gates': history[-20:]}, indent=1) + '\n')

    with multiprocessing.Pool(a.workers) as pool:
        start = time.monotonic()
        while time.monotonic() - start < a.time_budget:
            rng = random.Random(seed)
            sign = {name: rng.choice((-1, 1)) for name in SPACE}
            plus = {n: clip(n, theta[n] + SPACE[n][0] * sign[n]) for n in SPACE}
            minus = {n: clip(n, theta[n] - SPACE[n][0] * sign[n]) for n in SPACE}
            scores = match(pool, a, options(plus), options(minus), seed, a.batch, a.movetime_ms)
            result = 2 * sum(scores) / len(scores) - 1  # -1 .. 1
            rate = a.rate / (1 + iteration / 200) ** 0.6
            for n in SPACE:
                theta[n] = clip(n, theta[n] + rate * SPACE[n][0] * sign[n] * result)
            seed += a.batch
            iteration += 1
            if iteration % 20 == 0:
                save()
                print(f'iteration={iteration} elapsed={time.monotonic() - start:.0f}s', flush=True)

        scores = match(pool, a, options(theta), [], seed, a.gate_pairs, a.gate_movetime_ms)
        seed += a.gate_pairs

    mean = sum(scores) / len(scores)
    error = 1.96 * math.sqrt(sum((x - mean) ** 2 for x in scores) / (len(scores) - 1) / len(scores))
    gate = {'iterations': iteration, 'pairs': len(scores), 'elo': round(elo(mean), 1),
            'ci95': [round(elo(mean - error), 1), round(elo(mean + error), 1)],
            'accepted': mean - error > 0.5}
    if gate['accepted']:
        header = [line for line in a.weights.read_text().splitlines() if line.startswith('#')]
        lines = [f'{n} = {round(v) if n == "Chain Weight" else format(v, ".4g")}' for n, v in theta.items()]
        a.weights.write_text('\n'.join(header + lines) + '\n')
    save(gate)
    print(json.dumps(gate))


if __name__ == '__main__':
    main()
