//! A forward-wave prior. All coordinates are relative to the mover.
//! One linear score per move, sampled from the shared pressure field.
use crate::board::{Board, Move, MoveList, FLAG_CASTLE_K, FLAG_CASTLE_Q, FLAG_EP};
use crate::geometry::*;
use crate::params::Ps;
use crate::wave::{WaveField, MASS};

include!("policy_weights.rs");

fn distance(a: usize, b: usize) -> f32 {
    (file_of(a) - file_of(b))
        .abs()
        .max((rank_of(a) - rank_of(b)).abs()) as f32
}

fn centre(s: usize) -> f32 {
    7.0 - ((2 * file_of(s) - 7).abs() + (2 * rank_of(s) - 7).abs()) as f32 * 0.5
}

fn value(piece: i8) -> f32 {
    match piece.abs() {
        0 => 0.0,
        KING => 10.0,
        p => MASS[(p - 1) as usize] / 100.0,
    }
}

/// Conditional log-odds from geometry and pressure on the two affected squares.
/// The same field serves every legal move and every term is scalar.
fn preference(b: &Board, w: &WaveField, mv: Move, check: bool) -> f32 {
    let from = mv.from as usize;
    let to = mv.to as usize;
    let piece = b.sq[from].abs();
    let own = b.side_idx();
    let opp = 1 - own;
    let mass = if piece == KING { 4.0 } else { value(piece) };
    let captured = if mv.flag == FLAG_EP {
        1.0
    } else {
        value(b.sq[to])
    };
    let capture = (captured > 0.0) as u8 as f32;
    let pawn = (piece == PAWN) as u8 as f32;
    let minor = (piece == KNIGHT || piece == BISHOP) as u8 as f32;
    let a = w.amp[opp][from];
    let d = w.amp[own][from];
    let t = w.amp[opp][to];
    let u = w.amp[own][to];
    let advance = if b.side > 0 {
        rank_of(to)
    } else {
        7 - rank_of(to)
    } as f32;
    let centre_gain = centre(to) - centre(from);
    let their_king = b.ksq[opp] as usize;
    let step = distance(from, to);
    let check = check as u8 as f32;
    let free = (t == 0.0) as u8 as f32;
    // Each piece has an intercept and 35 coefficients. Selecting a row is
    // sufficient; there are no hidden layers or evaluations of other pieces.
    let terms = [
        1.0,
        captured,
        value(mv.promo as i8),
        matches!(mv.flag, FLAG_CASTLE_K | FLAG_CASTLE_Q) as u8 as f32,
        check,
        advance,
        ((rank_of(to) - rank_of(from)) * b.side) as f32,
        centre(to),
        centre_gain,
        distance(to, their_king),
        distance(from, their_king) - distance(to, their_king),
        distance(to, b.ksq[own] as usize),
        step,
        a,
        d,
        t,
        u,
        w.latent[opp][to],
        w.latent[own][to],
        w.hits[opp][to] as f32,
        w.hits[own][to] as f32,
        (w.pin[from] != 0) as u8 as f32,
        (w.pin[to] != 0) as u8 as f32,
        mass * a / (1.0 + d),
        mass * t / (1.0 + u),
        capture,
        captured * free,
        (captured - mass).min(0.0) * (1.0 - free),
        mass * ((a > 0.0 && d == 0.0) as u8 as f32),
        capture * free,
        pawn * advance * advance / 8.0,
        minor * centre_gain,
        (piece == KING) as u8 as f32 * centre(to),
        (piece == QUEEN) as u8 as f32 * step,
        (piece == ROOK) as u8 as f32 * advance,
        check * free,
    ];
    terms
        .iter()
        .zip(&WEIGHTS[(piece - 1) as usize])
        .map(|(x, w)| x * w)
        .sum()
}

// Sparse geometric attention, shared by all moves of a position.
// It is a scheduling hint, not a centipawn evaluation or a legality filter.
// A single field is projected per position; the fixed ray/jump geometry
// is already compiled into the engine. The mixture depends on pawn congestion
// and remaining non-pawn material.
struct Attention {
    field: [f32; 64],
}
impl Attention {
    fn new(b: &Board, w: &WaveField) -> Self {
        let own = b.side_idx();
        let opp = 1 - own;
        let mut blocked = 0.0f32;
        let mut pawns = 0.0f32;
        let mut material = 0.0f32;
        for (s, &p) in b.sq.iter().enumerate() {
            if p.abs() == PAWN {
                pawns += 1.0;
                let r = rank_of(s) + p.signum();
                if inside(file_of(s), r) && b.sq[sq_of(file_of(s), r)] != 0 {
                    blocked += 1.0;
                }
            } else if (KNIGHT..=QUEEN).contains(&p.abs()) {
                material += value(p);
            }
        }
        let closed = blocked / pawns.max(1.0);
        let phase = (material / 62.0).clamp(0.0, 1.0);
        let mut signal = [0.0f32; 64];
        for s in 0..64 {
            let pressure = w.amp[opp][s];
            let support = w.amp[own][s];
            let latent = w.latent[own][s] + w.latent[opp][s];
            // Unresolved contacts and x-rays attract attention; empty king
            // neighbourhoods still carry a signal.
            let target = if b.sq[s].signum() == -b.side {
                value(b.sq[s]).min(5.0) / 5.0
            } else { 0.0 };
            let king = 1.0 / (1.0 + distance(s, b.ksq[opp] as usize));
            signal[s] = (pressure + support + latent) / (1.0 + pressure + support + latent)
                + 0.4 * target + 0.5 * phase * king;
        }
        // Project three sparse, fixed geometric heads. Normalize each by its
        // actual support so board edges do not acquire a spurious penalty.
        let mut field = [0.0; 64];
        for s in 0..64 {
            let mut sums = [0.0f32; 3];
            let mut norm = [0.0f32; 3];
            for (d, ray) in RAYS[s].iter().enumerate() {
                let head = d % 2;
                for (i, &q) in ray.squares().iter().enumerate() {
                    let decay = 1.0 / (1.0 + i as f32);
                    sums[head] += decay * signal[q as usize];
                    norm[head] += decay;
                    // Potential pressure through a blocker is already in
                    // latent; do not count the same open ray twice.
                    if b.sq[q as usize] != 0 { break; }
                }
            }
            for jump in &JUMPS[s] {
                if let Some(&q) = jump.squares().first() {
                    sums[2] += signal[q as usize];
                    norm[2] += 1.0;
                }
            }
            let line = 1.0 - 0.65 * closed;
            let jump = 0.35 + 0.65 * closed;
            field[s] = line * (sums[0] / norm[0].max(1.0) + sums[1] / norm[1].max(1.0))
                + jump * sums[2] / norm[2].max(1.0) + 0.25 * signal[s];
        }
        Self { field }
    }

    fn priority(&self, mv: Move) -> f32 {
        // Both endpoints matter: vacating a contested line can be as
        // informative as entering one. Bounded to avoid swamping the prior.
        (0.5 * self.field[mv.to as usize] + 0.25 * self.field[mv.from as usize])
            .clamp(0.0, 1.0)
    }
}

pub(crate) struct Transition {
    pub mv: Move,
    pub board: Board,
    pub preference: f32,
    pub check: bool,
    pub attention: f32,
    protected: bool,
}

/// Generate the child board once for both the policy and the full wave evaluation.
pub(crate) fn transitions(b: &Board, game: &[u64], chain: &[u64]) -> Vec<Transition> {
    let mut pseudo = MoveList::new();
    b.gen_pseudo(&mut pseudo, false);
    let field = WaveField::compute_with(b, &Ps::load());
    let attention = Attention::new(b, &field);
    let mut moves = Vec::with_capacity(pseudo.n);
    let own = b.side_idx();
    let checks = crate::checks::CheckMap::new(b, field.raw_hits[own][b.ksq[1 - own] as usize] != 0);
    let in_check = field.raw_hits[1 - own][b.ksq[own] as usize] != 0;
    for &mv in &pseudo.m[..pseudo.n] {
        let from = mv.from as usize;
        let after = b.make(mv);
        if (in_check || from == b.ksq[own] as usize || field.pin[from] != 0 || mv.flag == FLAG_EP)
            && after.attacked(after.ksq[own] as usize, -b.side)
        {
            continue;
        }
        let check = checks.possible(b, mv) && after.in_check();
        let preference = preference(b, &field, mv, check);
        // Уход старшей фигуры из-под удара тоже форсированный импульс.
        let escape = b.sq[from].abs() >= KNIGHT
            && b.sq[from].abs() != KING
            && field.amp[1 - own][from] > 0.0
            && field.amp[1 - own][mv.to as usize] == 0.0;
        let protected = check
            || escape
            || mv.promo != 0
            || mv.flag == FLAG_EP
            || b.sq[mv.to as usize] != 0
            || game.contains(&after.hash)
            || chain.contains(&after.hash);
        moves.push(Transition {
            mv,
            board: after,
            preference,
            check,
            attention: attention.priority(mv),
            protected,
        });
    }
    moves.sort_by(|a, b| b.preference.total_cmp(&a.preference));
    let top = moves.len().min(4);
    let reference = moves[..top].iter().map(|t| t.preference).sum::<f32>() / top.max(1) as f32;
    for t in &mut moves {
        t.preference = (t.preference - reference).clamp(-4.0, 3.0);
    }
    // Preserve the original calibrated prior above. Attention changes only
    // the scheduling order, and every legal move remains available at every
    // phase (the previous five-quiet-move filter is disabled).
    moves.sort_by(|a, b| (b.preference + 0.75 * b.attention)
        .total_cmp(&(a.preference + 0.75 * a.attention)));
    moves
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_transitions_match_legal_moves_and_colour_reflection() {
        for fen in [
            Board::START_FEN,
            "r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 15",
            "k3r3/8/8/8/8/8/4N3/4K3 w - - 0 1",
        ] {
            let b = Board::from_fen(fen).unwrap();
            let mirror = b.mirrored();
            let moves = transitions(&b, &[], &[]);
            let others = transitions(&mirror, &[], &[]);
            let legal = b.legal_moves();
            assert_eq!(moves.len(), legal.n);
            for t in moves {
                assert!(legal.m[..legal.n].contains(&t.mv));
                let other = others
                    .iter()
                    .find(|o| {
                        o.mv.from == t.mv.from ^ 56
                            && o.mv.to == t.mv.to ^ 56
                            && o.mv.promo == t.mv.promo
                    })
                    .unwrap();
                assert!((t.preference - other.preference).abs() < 0.001);
                assert!((t.attention - other.attention).abs() < 0.001);
            }
        }
    }

    #[test]
    fn deep_wave_keeps_forcing_moves_and_draw_history() {
        let b = Board::from_fen("r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 15").unwrap();
        let full = transitions(&b, &[], &[]);
        let compact = transitions(&b, &[], &[b.hash]);
        assert_eq!(compact.len(), b.legal_moves().n);
        for t in full.iter().filter(|t| t.protected) {
            assert!(compact.iter().any(|c| c.mv == t.mv));
        }
        for t in &full {
            assert!(compact.iter().any(|c| c.mv == t.mv));
            assert!(t.attention.is_finite() && (0.0..=1.0).contains(&t.attention));
        }
        let checked = Board::from_fen("4k3/8/8/8/2b5/8/4r3/4K3 w - - 0 1").unwrap();
        assert_eq!(
            transitions(&checked, &[], &[checked.hash]).len(),
            checked.legal_moves().n
        );
    }
}
