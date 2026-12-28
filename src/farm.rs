//! Самоигра внутри одного процесса (без UCI) для массовой проверки гипотез.

use crate::board::{Board, Move};
use crate::hypothesis::{publish, Sample, Store};
use crate::search::{settle_value, Report, SearchLimits, Searcher, DEFAULT_DEPTH};
use crate::settings::EngineConfig;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// Случайный дебют из ходов без явной потери по локальной волне.
fn opening(seed: &mut u64, threat: i32) -> (Board, Vec<u64>) {
    let mut b = Board::startpos();
    let mut hashes = vec![b.hash];
    for _ in 0..8 {
        let legal = b.legal_moves();
        if legal.n == 0 {
            break;
        }
        let values: Vec<i32> = legal.m[..legal.n]
            .iter()
            .map(|&m| settle_value(&b.make(m), threat))
            .collect();
        let best = *values.iter().max().expect("legal");
        let good: Vec<Move> = legal.m[..legal.n]
            .iter()
            .zip(&values)
            .filter(|x| *x.1 >= best - 80)
            .map(|x| *x.0)
            .collect();
        b = b.make(good[(next(seed) % good.len() as u64) as usize]);
        hashes.push(b.hash);
    }
    (b, hashes)
}

/// Сыграть `games` партий с номерами от `seed` и вернуть только приращения.
pub fn run(base: &Store, games: u64, seed: u64, nodes: u64, max_plies: u32) -> Store {
    publish(base);
    let cfg = EngineConfig {
        threads: 1,
        cache_mb: 16,
        ..EngineConfig::default()
    };
    let mut searcher = Searcher::new(&cfg, Arc::new(AtomicBool::new(false)));
    searcher.node_limit = nodes;
    let limits = SearchLimits {
        max_depth: DEFAULT_DEPTH,
        time_ms: 0,
        variants: 1,
    };
    let mut delta = base.delta();
    // Миллисекунды на ход округлялись бы до нуля при малом числе узлов.
    let mut spent = std::time::Duration::ZERO;
    for id in seed..seed + games {
        let mut rng = id.wrapping_mul(0x9e3779b97f4a7c15) | 1;
        let (mut b, mut hashes) = opening(&mut rng, cfg.threat_pct);
        let mut trace = Vec::new();
        searcher.clear();
        for ply in 0..max_plies {
            if b.halfmove >= 100
                || b.insufficient()
                || hashes.iter().filter(|&&h| h == b.hash).count() >= 3
                || b.legal_moves().n == 0
            {
                break;
            }
            let clock = std::time::Instant::now();
            let r = searcher.think(&b, &hashes, &limits, Move::NONE, Report::Quiet);
            delta.nodes += r.nodes;
            spent += clock.elapsed();
            trace.push(Sample {
                ply,
                board: b,
                forecast: r.score * b.side as i32,
                energy: crate::wave::evaluate(&b),
            });
            b = b.make(r.best);
            hashes.push(b.hash);
        }
        delta.observe_game(id, &trace);
    }
    delta.search_ms = spent.as_millis() as u64;
    delta
}

fn flag(args: &[String], name: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

/// `farm --games N --seed S --nodes X --hypotheses F --out SHARD`
pub fn farm_cmd(args: &[String]) -> Result<(), String> {
    let number = |name: &str, default: &str| {
        flag(args, name, default)
            .parse::<u64>()
            .map_err(|_| format!("bad {name}"))
    };
    let base = Store::load(&flag(args, "--hypotheses", "hypotheses.json"))?;
    let shard = run(
        &base,
        number("--games", "50")?,
        number("--seed", "1")?,
        number("--nodes", "384")?.max(1),
        number("--max-plies", "200")? as u32,
    );
    shard.save(&flag(args, "--out", "shard.json"))
}

/// `merge BASE SHARD...`: слить шарды, вынести вердикты, сохранить BASE.
pub fn merge_cmd(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or("merge BASE SHARD...")?;
    let mut base = Store::load(path)?;
    for shard in &args[1..] {
        if !std::path::Path::new(shard).is_file() {
            return Err(format!("missing shard {shard}"));
        }
        base.merge(&Store::load(shard)?);
    }
    base.judge();
    base.save(path)?;
    println!(
        "testing={} proven={} refuted={} games={} nps={}",
        base.testing.len(),
        base.proven.len(),
        base.refuted_hashes.len(),
        base.games,
        base.nodes * 1000 / base.search_ms.max(1)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_play_is_deterministic_and_produces_a_delta() {
        let base = Store::default();
        let a = run(&base, 2, 5, 64, 30);
        let b = run(&base, 2, 5, 64, 30);
        assert_eq!(a.games, 2);
        assert!(a.nodes > 0);
        assert_eq!((a.testing, a.nodes), (b.testing, b.nodes));
    }
}
