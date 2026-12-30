"""Generate motif cases independently of WaveChess, label with external Stockfish.
Labels are geometric predicates, not claims that every motif is advantageous.
"""
import chess, chess.engine, random, json, sys, collections
from pathlib import Path

def motifs(b,m):
    side=b.turn
    piece=b.piece_at(m.from_square)
    before=set(b.attackers(side,b.king(not side)))
    c=b.copy(stack=False); c.push(m)
    checkers=set(c.checkers())
    out=set()
    if len(checkers)>=2: out.add('double_check')
    if checkers-{m.to_square}-before: out.add('discovered_check')
    targets=[s for s in c.attacks(m.to_square) if c.color_at(s)==not_side(side) and c.piece_type_at(s) in (chess.KING,chess.QUEEN,chess.ROOK,chess.BISHOP,chess.KNIGHT)]
    if len(targets)>=2: out.add('fork')
    if any(c.is_pinned(not side,s) and not b.is_pinned(not side,s) for s in c.pieces(chess.KNIGHT,not side)|c.pieces(chess.BISHOP,not side)|c.pieces(chess.ROOK,not side)|c.pieces(chess.QUEEN,not side)|c.pieces(chess.PAWN,not side)): out.add('pin')
    def doubled(x):
        return sum(max(0,len(x.pieces(chess.PAWN,side)&chess.SquareSet(chess.BB_FILES[f]))-1) for f in range(8))
    if doubled(c)>doubled(b): out.add('doubled_pawns')
    return out

def not_side(s): return not s

def main():
    rng=random.Random(62031)
    oracle=chess.engine.SimpleEngine.popen_uci(sys.argv[1])
    engines=[chess.engine.SimpleEngine.popen_uci(p) for p in sys.argv[2:]]
    labels=('double_check','discovered_check','fork','pin','doubled_pawns')
    counts=collections.Counter(); rows=[]; seen=set()
    try:
        oracle.configure({'Threads':1,'Hash':32})
        for e in engines: e.configure({'Threads':1,'Hash':0,'Opening Variety':0,'Move Overhead':0})
        for _ in range(350):
            b=chess.Board()
            for ply in range(rng.randrange(25,100)):
                if b.is_game_over(): break
                b.push(rng.choice(list(b.legal_moves)))
                if ply<12 or b.is_game_over() or b.epd() in seen: continue
                moves={m:motifs(b,m) for m in b.legal_moves}
                wanted={k for v in moves.values() for k in v if counts[k]<20}
                if not wanted: continue
                seen.add(b.epd())
                infos=oracle.analyse(b,chess.engine.Limit(nodes=40000),multipv=2)
                if len(infos)<2: continue
                best=infos[0]['pv'][0]
                a,z=[i['score'].pov(b.turn).score(mate_score=30000) for i in infos]
                if a-z<80: continue
                tags=moves[best]&wanted
                if 'doubled_pawns' in wanted and 'doubled_pawns' not in moves[best]:
                    bad=[m for m,v in moves.items() if 'doubled_pawns' in v]
                    if bad:
                        x=oracle.analyse(b,chess.engine.Limit(nodes=40000),root_moves=bad)
                        if a-x['score'].pov(b.turn).score(mate_score=30000)>=100: tags.add('doubled_pawns')
                if not tags: continue
                row={'fen':b.fen(),'tags':sorted(tags),'best':best.uci(),'oracle_gap':a-z,'answers':[]}
                for e in engines:
                    ans={}
                    for n in (1024,4096,16384):
                        info=e.analyse(b,chess.engine.Limit(nodes=n),game=object())
                        m=info['pv'][0]
                        ans[str(n)]={'move':m.uci(),'correct':m==best,'motifs':sorted(moves[m])}
                    row['answers'].append(ans)
                rows.append(row); counts.update(tags)
                if all(counts[k]>=20 for k in labels): break
            if all(counts[k]>=20 for k in labels): break
        Path('dependencies.json').write_text(json.dumps(rows,indent=2))
        for k in labels:
            subset=[r for r in rows if k in r['tags']]
            print(k,len(subset),[{n:sum(r['answers'][i][n]['correct'] for r in subset) for n in ('1024','4096','16384')} for i in range(len(engines))],flush=True)
        assert all(counts[k]>=5 for k in labels),counts
    finally:
        oracle.quit()
        for e in engines:e.quit()
if __name__=='__main__':main()
