#!/usr/bin/env python3
"""Parallel paired match. Opponent may be UCI (e.g. the V4 build) or XBoard."""
import argparse
import json
import math
import multiprocessing
import os
import random
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn


def opening(seed, plies=6):
    rng = random.Random(seed)
    while True:
        board = chess.Board()
        for _ in range(plies):
            if board.is_game_over():
                break
            quiet = [m for m in board.legal_moves
                     if not board.is_capture(m) and not board.attackers(not board.turn, m.to_square)]
            board.push(rng.choice(quiet or list(board.legal_moves)))
        if not board.is_game_over():
            return board


def open_engine(command, protocol, extra=()):
    start = chess.engine.SimpleEngine.popen_uci if protocol == 'uci' else chess.engine.SimpleEngine.popen_xboard
    engine = start(command.split(), timeout=30)
    wanted = {'Threads': 1, 'Hash': 16, 'Move Overhead': 0, 'Opening Variety': 0}
    engine.configure({k: v for k, v in wanted.items()
                      if k in engine.options and not engine.options[k].is_managed()})
    # Explicit options fail loudly: a misspelt name must not silently test the default.
    engine.configure(dict(item.split('=', 1) for item in extra))
    return engine


def play(job):
    a, number = job
    board = opening(a.seed + number // 2)
    white = number % 2 == 0
    wave = chess.engine.Limit(nodes=a.nodes) if a.nodes else chess.engine.Limit(time=a.movetime_ms / 1000)
    other = chess.engine.Limit(depth=a.b_depth) if a.b_depth else wave
    error = None
    engines = []
    nodes = [0, 0]
    seconds = [0.0, 0.0]
    counts = [0, 0]
    try:
        engines.append(open_engine(a.a, 'uci', a.a_opt))
        engines.append(open_engine(a.b, a.b_proto, a.b_opt))
        while not board.is_game_over(claim_draw=True) and len(board.move_stack) < 300:
            index = 0 if board.turn == white else 1
            start = time.perf_counter()
            result = engines[index].play(board, (wave, other)[index], game=number, info=chess.engine.INFO_BASIC)
            seconds[index] += time.perf_counter() - start
            nodes[index] += result.info.get('nodes', 0)
            counts[index] += 1
            move = result.move
            if move not in board.legal_moves:
                raise ValueError(f'illegal or missing move {move}')
            board.push(move)
    except Exception as exc:  # a broken sparring engine must not discard other games
        error = f'{type(exc).__name__}: {exc}'
    finally:
        for engine in engines:
            try:
                engine.quit()
            except Exception:
                engine.close()
    outcome = board.outcome(claim_draw=True)
    if error:
        score = None
    elif outcome is None or outcome.winner is None:
        score = 0.5
    else:
        score = float(outcome.winner == white)
    game = chess.pgn.Game.from_board(board)
    game.headers.update({'White': 'A' if white else 'B', 'Black': 'B' if white else 'A'})
    return number, score, error, str(game), nodes, seconds, counts, outcome is not None


def elo(p):
    p = min(max(p, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / p - 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a', required=True)
    p.add_argument('--b', required=True)
    p.add_argument('--a-opt', action='append', default=[], help='Name=value')
    p.add_argument('--b-opt', action='append', default=[], help='Name=value')
    p.add_argument('--b-proto', choices=('uci', 'xboard'), default='uci')
    p.add_argument('--b-depth', type=int, default=0)
    p.add_argument('--pairs', type=int, default=500)
    p.add_argument('--nodes', type=int, default=0)
    p.add_argument('--movetime-ms', type=int, default=60)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    with multiprocessing.Pool(a.workers) as pool:
        rows = []
        for row in pool.imap_unordered(play, [(a, n) for n in range(2 * a.pairs)]):
            rows.append(row)
            print(f'Completed {len(rows)}/{2*a.pairs}: score={row[1]} error={row[2]}', flush=True)
        rows.sort()
    # A pair (same opening, both colours) is one independent observation.
    pairs = [(rows[i][1] + rows[i + 1][1]) / 2 for i in range(0, len(rows), 2)
             if rows[i][1] is not None and rows[i + 1][1] is not None]
    result = {'a_options': a.a_opt, 'b_options': a.b_opt, 'errors': [r[2] for r in rows if r[2]][:10], 'pairs': len(pairs)}
    result.update(games=len(rows), wins=sum(r[1]==1 for r in rows), draws=sum(r[1]==0.5 and r[7] for r in rows), losses=sum(r[1]==0 for r in rows), ply_limit=sum(not r[7] and r[2] is None for r in rows),
                  timing={label: {'nodes': sum(r[4][i] for r in rows), 'seconds': sum(r[5][i] for r in rows), 'moves': sum(r[6][i] for r in rows), 'wall_ns_per_node': round(1e9*sum(r[5][i] for r in rows)/max(1,sum(r[4][i] for r in rows)), 1)} for i,label in enumerate(('a','b'))})
    if len(pairs) > 1:
        mean = sum(pairs) / len(pairs)
        error = 1.96 * math.sqrt(sum((x - mean) ** 2 for x in pairs) / (len(pairs) - 1) / len(pairs))
        result.update(score=round(mean, 4), elo_diff=round(elo(mean), 1),
                      ci95=[round(elo(mean - error), 1), round(elo(mean + error), 1)])
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    a.output.with_suffix('.pgn').write_text('\n\n'.join(r[3] for r in rows) + '\n')
    print(json.dumps(result))
    if not pairs:
        raise SystemExit('no complete pairs')


if __name__ == '__main__':
    main()
