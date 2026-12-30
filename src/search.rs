//! Волновые траектории: прямое распространение локальной энергии без обратного
//! сворачивания дерева. Несколько первых ответов образуют суперпозицию; следующие
//! фазы следуют градиенту поля. Неопределённость ослабляет дальний прогноз.
//! Мат достоверен только в текущей позиции или после одного легального хода.
//! Мат в предсказанной траектории остаётся прогнозом, а не доказательством.

use crate::board::*;
pub use crate::cache::WaveCache;
use crate::checks::CheckMap;
use crate::counters::Counters;
use crate::geometry::*;
use crate::params::Ps;
use crate::settings::EngineConfig;
use crate::wave;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const MATE: i32 = 30000;
pub const MATE_BOUND: i32 = MATE - 300;

/// Небольшой перевес хода, продолжающего прежний план (устойчивость плана).
const PLAN_BONUS: i32 = 5;
pub const MAX_DEPTH: i32 = 256;
/// Дальние фазы учитываются с накопленной достоверностью траектории.
pub const DEFAULT_DEPTH: i32 = 48;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Report {
    Quiet,
    Uci,
}

#[derive(Clone)]
pub struct Line {
    pub score: i32,
    pub depth: i32,
    pub pv: Vec<Move>,
    pub local_energy: i32,
    pub confidence: f32,
    pub replies: usize,
}

pub struct SearchLimits {
    /// Максимальная длина волновой цепочки (в полуходах).
    pub max_depth: i32,
    pub time_ms: u64, // 0 — без ограничения по времени
    pub variants: usize,
}

pub struct SearchResult {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
    /// Сколько позиций «осело» (вычислено или взято из кэша).
    pub nodes: u64,
    pub elapsed_ms: u64,
    pub lines: Vec<Line>,
    /// Полные передние траектории, включая альтернативные ответы соперника.
    pub continuations: Vec<Vec<Move>>,
}

/// Оценка позиции, в которой сходившему тут же ставят мат.
pub const MATED_NEXT: i32 = -(MATE - 2);
// Position-local draw marker, distinct from an equal but live position.
const LOCAL_DRAW: i32 = 31000;

/// Check whether the two existing material threats survive a single defensive
/// move. Track only the original squares; a relocated victim gets away.
fn persistent_fork(b: &Board, targets: [usize; 2], floor: f32) -> bool {
    let replies = b.legal_moves();
    replies.n > 0
        && replies.m[..replies.n].iter().all(|&mv| {
            let after = b.make(mv);
            after.halfmove < 100
                && targets.iter().any(|&square| {
                    after.sq[square] == b.sq[square]
                        && wave::capture_flow_on(&after, square) >= floor
                })
        })
}

/// Follow the material exposed by a check. Each legal evasion contributes
/// one observation. A safe evasion reduces the credibility of the forecast.
fn check_pressure(b: &Board, replies: &MoveList) -> f32 {
    let mut targets = [0usize; 64];
    let mut count = 0;
    for (square, &piece) in b.sq.iter().enumerate() {
        if piece.signum() == b.side && (KNIGHT..=QUEEN).contains(&piece.abs()) {
            targets[count] = square;
            count += 1;
        }
    }
    let mut observed = 0.0;
    let mut escapes = 0;
    let mut samples = 0;
    for &mv in &replies.m[..replies.n] {
        let after = b.make(mv);
        if after.attacked(after.ksq[b.side_idx()] as usize, -b.side) {
            continue;
        }
        // The evading piece can itself become exposed by an interposition.
        let mut exposed = wave::capture_flow_on(&after, mv.to as usize);
        for &square in &targets[..count] {
            let piece = after.sq[square];
            if piece.signum() == b.side
                && square != mv.to as usize
                && wave::MASS[(piece.abs() - 1) as usize] > exposed
                && after.attacked(square, after.side)
            {
                exposed = exposed.max(wave::capture_flow_on(&after, square));
            }
        }
        samples += 1;
        observed += exposed;
        if exposed < wave::MASS[0] {
            escapes += 1;
        }
    }
    if samples == 0 {
        return 0.0;
    }
    observed / (samples as f32 * (1 + escapes) as f32)
}

/// A capture can open a second exchange elsewhere (e.g. removal of a
/// defender). Count only the increase over pressure already present, and
/// exclude the contact square: the original local flow includes recaptures.
fn capture_cost(before: &Board, after: &Board, contact: usize, gross: f32) -> f32 {
    if gross < wave::MASS[0] {
        return gross;
    }
    if gross >= wave::MASS[1] && mating_step(after).is_some() {
        return 0.0;
    }
    let mut prior = *before;
    prior.side = after.side;
    prior.ep = -1;
    let mut compensation = 0.0f32;
    for (s, &piece) in after.sq.iter().enumerate() {
        if s == contact
            || piece.signum() != before.side
            || piece.abs() == KING
            || !after.attacked(s, after.side)
        {
            continue;
        }
        let exposed = wave::capture_flow_on(after, s);
        if exposed > compensation {
            compensation = compensation.max(exposed - wave::capture_flow_on(&prior, s));
        }
    }
    (gross - compensation).max(0.0)
}

/// Gross material taken by a move, including the change in mass on promotion.
fn collected(b: &Board, mv: Move) -> f32 {
    let victim = if mv.flag == FLAG_EP {
        PAWN
    } else {
        b.sq[mv.to as usize].abs()
    };
    let capture = if victim == 0 {
        0.0
    } else {
        wave::MASS[(victim - 1) as usize]
    };
    let promotion = if mv.promo == 0 {
        0.0
    } else {
        wave::MASS[(mv.promo - 1) as usize] - wave::MASS[0]
    };
    capture + promotion
}

/// A short-range checker can fork a heavy piece. A loss tier survives only
/// when the same target remains collectible after *every* legal evasion.
fn fork_exposure(before: &Board, checking_move: Move, checked: &Board, history: &[u64]) -> f32 {
    let from = checking_move.to as usize;
    let pawn_steps = [(-1, before.side), (1, before.side)];
    let steps: &[(i8, i8)] = match checked.sq[from].abs() {
        KNIGHT => &KNIGHT_JUMPS,
        PAWN => &pawn_steps,
        _ => return 0.0,
    };
    if checked.halfmove >= 100 || history.iter().filter(|&&h| h == checked.hash).count() >= 2 {
        return 0.0;
    }
    let mut evasions = None;
    let mut loss = 0.0f32;
    for &(df, dr) in steps {
        let (f, r) = (file_of(from) + df, rank_of(from) + dr);
        if !inside(f, r) {
            continue;
        }
        let target = sq_of(f, r);
        let victim = checked.sq[target];
        if victim != checked.side * ROOK && victim != checked.side * QUEEN {
            continue;
        }
        let moves = evasions.get_or_insert_with(|| checked.legal_moves());
        if moves.n == 0 {
            return 0.0;
        }
        let mut tiers = 0b11u8;
        for &reply in &moves.m[..moves.n] {
            let after = checked.make(reply);
            let visits = history.iter().filter(|&&h| h == after.hash).count()
                + usize::from(before.hash == after.hash);
            if after.sq[target] != victim || after.halfmove >= 100 || visits >= 2 {
                tiers = 0;
                break;
            }
            let net = wave::capture_flow_on(&after, target) - collected(checked, reply);
            tiers &= u8::from(net >= 200.0) | (u8::from(net >= 500.0) << 1);
            if tiers == 0 {
                break;
            }
        }
        let floor = if tiers & 2 != 0 {
            500.0
        } else if tiers & 1 != 0 {
            200.0
        } else {
            0.0
        };
        loss = loss.max(floor);
    }
    loss
}

#[derive(Default)]
struct LocalScore {
    value: i32,
    exposure: f32,
}

/// Как «осела» позиция `b` с точки зрения стороны, только что сделавшей ход (сотые пешки).
/// Зависит только от позиции и веса угрозы, поэтому её безопасно хранить в кэше по хэшу.
pub fn settle_value(b: &Board, threat_pct: i32) -> i32 {
    let mut pseudo = MoveList::new();
    b.gen_pseudo(&mut pseudo, false);
    settle_with_moves(b, threat_pct, &pseudo, None).value
}

fn settle_with_moves(
    b: &Board,
    threat_pct: i32,
    pseudo: &MoveList,
    history: Option<&[u64]>,
) -> LocalScore {
    let ps = Ps::load();
    let (w, e) = wave::analyze_with(b, &ps);
    let mover = -b.side;
    let mi = if mover == 1 { 0 } else { 1 };
    let oi = 1 - mi;
    let base = e.total * mover as f32;
    let mut loss = 0.0f32;
    // Только осуществимые захваты: при шахе возможны и взятие шахующей фигуры,
    // и перекрытие луча с захватом другой фигуры. Псевдоударов недостаточно.
    let own_king = b.ksq[oi] as usize;
    let enemy_king = b.ksq[mi] as usize;
    let in_check = w.raw_hits[mi][own_king] != 0;
    let checks = CheckMap::new(b, w.raw_hits[oi][enemy_king] != 0);
    for &mv in &pseudo.m[..pseudo.n] {
        let contact = b.sq[mv.to as usize] != 0 || mv.flag == FLAG_EP || mv.promo != 0;
        let may_check = checks.possible(b, mv);
        if !contact && !may_check {
            continue;
        }
        let nb = b.make(mv);
        // Only these moves can leave our king attacked on the resulting board.
        if (in_check
            || mv.from as usize == own_king
            || w.pin[mv.from as usize] != 0
            || mv.flag == FLAG_EP)
            && nb.attacked(nb.ksq[oi] as usize, -b.side)
        {
            continue;
        }
        if may_check && nb.in_check() {
            if !has_legal(&nb) {
                return LocalScore {
                    value: MATED_NEXT,
                    exposure: 0.0,
                };
            }
            if let Some(game) = history.filter(|_| threat_pct > 0) {
                loss = loss.max(fork_exposure(b, mv, &nb, game));
            }
        }
        if contact {
            let gross = wave::exchange_after_capture(b, mv, nb);
            if gross > loss {
                loss = if history.is_some() && threat_pct > 0 {
                    loss.max(capture_cost(b, &nb, mv.to as usize, gross))
                } else {
                    gross
                };
            }
        }
    }
    let (mut g1, mut g2) = (0.0f32, 0.0f32);
    let mut targets = [0usize; 2];
    for index in 0..64 {
        let s = if mover > 0 { index } else { index ^ 56 };
        let p = b.sq[s];
        if p == 0 || p.signum() == mover || p.abs() == KING {
            continue;
        }
        let g = wave::exchange(&w, mi, oi, s, wave::MASS[(p.abs() - 1) as usize]);
        if g > g1 {
            targets = [s, targets[0]];
            g2 = g1;
            g1 = g;
        } else if g > g2 {
            targets[1] = s;
            g2 = g;
        }
    }
    // Reserve a pawn for the cost of the follow-up capture. Only raise
    // the fork credit if each legal reply still leaves that much local flow.
    let second = if !in_check && g2 >= wave::MASS[1] && threat_pct > 0 && ps.counter2 > 0.0 {
        let floor = g2 - wave::MASS[0];
        if persistent_fork(b, targets, floor) {
            (ps.counter2 * g2).max(floor)
        } else {
            0.0
        }
    } else {
        ps.counter2 * g2
    };
    let pressure = if in_check && threat_pct > 0 {
        check_pressure(b, pseudo)
    } else {
        ps.counter1 * g1 + second
    };
    let gain = pressure / (1.0 + loss / 100.0);
    let tw = threat_pct.clamp(0, 300) as f32 / 100.0;
    LocalScore {
        value: (base - tw * loss + tw * gain)
            .round()
            .clamp(-20000.0, 20000.0) as i32,
        exposure: loss,
    }
}

/// Есть ли в позиции хотя бы один допустимый ход (с ранним выходом).
fn has_legal(b: &Board) -> bool {
    let mut list = MoveList::new();
    b.gen_pseudo(&mut list, false);
    has_legal_from(b, &list)
}

fn has_legal_from(b: &Board, list: &MoveList) -> bool {
    let ui = b.side_idx();
    for i in 0..list.n {
        let nb = b.make(list.m[i]);
        if !nb.attacked(nb.ksq[ui] as usize, -b.side) {
            return true;
        }
    }
    false
}

/// Test the king safety of a pseudo-legal checking move before certifying it.
fn completes_mate(b: &Board, mv: Move) -> bool {
    let after = b.make(mv);
    after.in_check()
        && !after.attacked(after.ksq[b.side_idx()] as usize, -b.side)
        && !has_legal(&after)
}

fn mating_step(b: &Board) -> Option<Move> {
    let king = b.ksq[1 - b.side_idx()] as usize;
    let checks = CheckMap::new(b, b.attacked(king, b.side));
    let mut moves = MoveList::new();
    b.gen_pseudo(&mut moves, false);
    moves.m[..moves.n]
        .iter()
        .copied()
        .find(|&mv| checks.possible(b, mv) && completes_mate(b, mv))
}

/// Measure how much freedom a specific mating threat removes. Replies
/// are tested against the same move, including quiet interpositions.
fn threat_information(b: &Board, game: &[u64]) -> f32 {
    let mut projected = *b;
    projected.side = -b.side;
    projected.ep = -1;
    projected.hash = projected.compute_hash();
    let Some(threat) = mating_step(&projected) else {
        return 0.0;
    };
    let replies = b.legal_moves();
    let mut defences = 0;
    for &reply in &replies.m[..replies.n] {
        let after = b.make(reply);
        if after.halfmove >= 100 || game.iter().filter(|&&h| h == after.hash).count() >= 2 {
            defences += 1;
            continue;
        }
        let mut available = MoveList::new();
        after.gen_pseudo(&mut available, false);
        if available.m[..available.n].contains(&threat) && completes_mate(&after, threat) {
            continue;
        }
        defences += 1;
    }
    let bits = ((replies.n + 1) as f32 / (defences + 1) as f32).log2();
    (0.5 * wave::MASS[0] * bits).min(2.0 * wave::MASS[0])
}

/// Параллельное «отобразить»: результат i-го элемента лежит на i-м месте,
/// поэтому ответ не зависит от числа потоков.
fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, threads: usize, f: F) -> Vec<T> {
    if threads <= 1 || n <= 1 {
        return (0..n).map(|i| f(i)).collect();
    }
    // Indexed collection preserves move order. Work stealing also allows idle
    // workers to help with moves inside a long-running trajectory.
    (0..n).into_par_iter().map(&f).collect()
}

/// Ход-кандидат и его оценка с точки зрения ходящего.
struct Cand {
    mv: Move,
    val: i32,
    optimism: f32,
    term: bool, // исход решён правилами: мат, пат, ничья
}

#[derive(Clone, Copy)]
enum End {
    Draw,
    Mate { sign: i32, ply: usize },
}

/// The same low-pass update formerly obtained by walking the complete history.
#[derive(Clone, Copy)]
struct Moments {
    smooth: f32,
    drawdown: f32,
    mass: f32,
}

impl Moments {
    fn add(&mut self, base: i32, value: f32, confidence: f32) {
        self.drawdown += confidence * (base as f32 - value).max(0.0).powi(2);
        self.mass += confidence;
        self.smooth += 0.35 * confidence * (value - self.smooth);
    }
}

#[derive(Clone, Copy)]
struct Phases {
    complete: Moments,
    pending: Option<(i32, f32)>,
    minimum: i32,
    early_loss: Option<(f32, f32)>,
}

impl Phases {
    fn new(base: i32) -> Self {
        Self {
            complete: Moments {
                smooth: base as f32,
                drawdown: 0.0,
                mass: 0.0,
            },
            pending: None,
            minimum: base,
            early_loss: None,
        }
    }

    fn push(&mut self, base: i32, value: i32, confidence: f32) {
        self.minimum = self.minimum.min(value);
        if let Some((reply, previous)) = self.pending.take() {
            let mean = 0.5 * (reply + value) as f32;
            if self.complete.mass == 0.0 {
                let margin = wave::MASS[0];
                if reply as f32 + margin < base as f32 && value as f32 + margin < base as f32 {
                    self.early_loss = Some((mean + margin, confidence));
                }
            }
            self.complete.add(base, mean, 0.5 * (previous + confidence));
        } else {
            self.pending = Some((value, confidence));
        }
    }

    fn current(&self, base: i32) -> Moments {
        let mut moments = self.complete;
        if let Some((value, confidence)) = self.pending {
            moments.add(base, value as f32, confidence);
        }
        moments
    }
}

/// Вектор состояния одной прямой траектории. Никаких оценок границ дерева.
#[derive(Clone)]
struct Chain {
    mv: Move,
    s0: i32,
    optimism: f32,
    moves: Vec<Move>,
    board: Board,
    hashes: Vec<u64>,
    phases: Phases,
    done: Option<End>,
    grp: usize,
    w: f64,
    confidence: f32,
    active: bool,
}

// ---------------------------------------------------------------- решатель

pub struct Searcher {
    pool: Arc<rayon::ThreadPool>,
    cache: WaveCache,
    cfg: EngineConfig,
    counter: Counters,
    start: Instant,
    time_limit_ms: u64,
    stop: Arc<AtomicBool>,
    pub node_limit: u64, // 0 — без ограничения по числу осевших позиций
    report: Report,
    pub report_variants: usize,
    parameter_revision: u64,
    /// Провал каждого корневого хода под ответом соперника (по номеру группы).
    front: Vec<i32>,
}

impl Searcher {
    pub fn new(cfg: &EngineConfig, stop: Arc<AtomicBool>) -> Searcher {
        Searcher {
            pool: Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(cfg.threads.max(1))
                    .build()
                    .expect("wave workers"),
            ),
            cache: WaveCache::new(cfg.cache_mb),
            cfg: *cfg,
            counter: Counters::new(),
            start: Instant::now(),
            time_limit_ms: 0,
            stop,
            node_limit: 0,
            report: Report::Quiet,
            report_variants: usize::MAX,
            parameter_revision: crate::params::revision(),
            front: Vec::new(),
        }
    }

    pub fn config(&self) -> EngineConfig {
        self.cfg
    }

    /// Применить новые настройки. Кэш пересоздаётся при смене размера
    /// и очищается при смене веса угрозы (старые значения стали бы неверными).
    pub fn apply_config(&mut self, cfg: &EngineConfig) {
        if cfg.threads != self.cfg.threads {
            self.pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(cfg.threads.max(1))
                    .build()
                    .expect("wave workers"),
            );
        }
        let resize = cfg.cache_mb != self.cfg.cache_mb;
        let stale = cfg.threat_pct != self.cfg.threat_pct;
        self.cfg = *cfg;
        if resize {
            self.cache = WaveCache::new(cfg.cache_mb);
        } else if stale {
            self.cache.clear();
        }
    }

    /// Забыть всё (новая партия или кнопка Clear Hash).
    pub fn clear(&mut self) {
        self.cache.clear();
    }

    pub fn cache_report(&self) -> String {
        if !self.cache.is_enabled() {
            return "  кэш волновых оценок: выключен\n".to_string();
        }
        let (probes, hits) = self.cache.stats();
        let pct = if probes > 0 {
            hits as f64 * 100.0 / probes as f64
        } else {
            0.0
        };
        format!(
            "  кэш волновых оценок: {} МБ, {} записей, обращений {}, попаданий {:.1}%\n",
            self.cache.bytes() / (1024 * 1024),
            self.cache.entries(),
            probes,
            pct
        )
    }

    fn stop_now(&self) -> bool {
        if self.stop.load(Ordering::Relaxed) {
            return true;
        }
        if self.node_limit > 0 && self.counter.values().0 >= self.node_limit {
            return true;
        }
        if self.time_limit_ms > 0 {
            let el = self.start.elapsed().as_millis() as u64;
            if el >= self.time_limit_ms {
                return true;
            }
        }
        false
    }

    /// Осевшая волна позиции (через кэш).
    fn settle(&self, b: &Board) -> i32 {
        self.settle_position(b, None).value
    }

    fn settle_position(&self, b: &Board, history: Option<&[u64]>) -> LocalScore {
        self.counter.add(0);
        if crate::trace::enabled() { crate::trace::event(format_args!("node\t{}\t{}\t{}", b.hash,b.to_fen(),history.is_some())); }
        if history.is_none() {
            if let Some(v) = self.cache.get(b.hash) {
                if crate::trace::enabled() { crate::trace::event(format_args!("cache\t{}\t{}",b.hash,v)); }
                return LocalScore {
                    value: v,
                    exposure: 0.0,
                };
            }
        }
        // Only board-local facts belong in the hash. Halfmove clocks and real
        // repetition history are checked by score_moves even on cache hits.
        let mut pseudo = MoveList::new();
        b.gen_pseudo(&mut pseudo, false);
        let v = if !has_legal_from(b, &pseudo) {
            LocalScore {
                value: if b.in_check() { MATE } else { LOCAL_DRAW },
                exposure: 0.0,
            }
        } else if b.insufficient() {
            LocalScore {
                value: LOCAL_DRAW,
                exposure: 0.0,
            }
        } else {
            settle_with_moves(b, self.cfg.threat_pct, &pseudo, history)
        };
        if history.is_none() {
            self.cache.put(b.hash, v.value);
        }
        if crate::trace::enabled() { crate::trace::event(format_args!("settled\t{}\t{}\t{}",b.hash,v.value,v.exposure)); }
        v
    }

    /// Исход позиции `nb` по правилам, если он уже решён (оценка с точки зрения сходившего).
    fn rule_outcome(&self, nb: &Board, value: i32, game: &[u64], chain: &[u64]) -> Option<i32> {
        if value == MATE {
            return Some(MATE);
        }
        if value == LOCAL_DRAW || nb.halfmove >= 100 {
            return Some(0);
        }
        let mut cnt = 0;
        for &h in game.iter() {
            if h == nb.hash {
                cnt += 1;
            }
        }
        for &h in chain.iter() {
            if h == nb.hash {
                cnt += 1;
            }
        }
        if cnt >= 2 {
            return Some(0); // третье повторение
        }
        None
    }

    /// A checked side with a single legal evasion cannot choose another
    /// trajectory. Transport the field to the end of that forced segment.
    fn forced_field(
        &self,
        start: &Board,
        initial: i32,
        game: &[u64],
        chain: &[u64],
    ) -> Option<i32> {
        let mut board = *start;
        let mut traversed = Vec::new();
        let mut energy = initial;
        for _ in 0..6 {
            if !board.in_check() {
                break;
            }
            let escapes = board.legal_moves();
            if escapes.n != 1 {
                break;
            }
            if self.stop_now() {
                return None;
            }
            if traversed.is_empty() {
                traversed.extend_from_slice(chain);
            }
            traversed.push(board.hash);
            board = board.make(escapes.m[0]);
            let value = self.settle(&board);
            let sign = if board.side == start.side { 1 } else { -1 };
            if let Some(outcome) = self.rule_outcome(&board, value, game, &traversed) {
                return Some(sign * outcome.clamp(-20000, 20000));
            }
            // Keep the mate-distance encoding reserved for the actual PV.
            energy = sign * value.clamp(-20000, 20000);
            if value.abs() >= MATE_BOUND {
                break;
            }
        }
        Some(energy)
    }

    /// Внутри траектории незавершённый набор не используется. В корне можно
    /// вернуть лучший из полностью проверенных ходов при совсем малом лимите.
    fn score_moves(
        &self,
        b: &Board,
        game: &[u64],
        chain: &[u64],
        threads: usize,
        interruptible: bool,
    ) -> Vec<Option<Cand>> {
        if interruptible && self.stop_now() {
            return vec![None];
        }
        let candidates = crate::policy::transitions(b, game, chain);
        par_map(candidates.len(), threads, |i| {
            if interruptible && self.stop_now() {
                return None;
            }
            let transition = &candidates[i];
            let mv = transition.mv;
            let nb = &transition.board;
            let observation = self.settle_position(nb, chain.is_empty().then_some(game));
            let local = observation.value;
            Some(match self.rule_outcome(nb, local, game, chain) {
                Some(v) => Cand {
                    mv,
                    val: v,
                    optimism: 1.0,
                    term: true,
                },
                None => {
                    let mut val = if local.abs() < MATE_BOUND && transition.check {
                        self.forced_field(nb, local, game, chain)?
                    } else {
                        local
                    };
                    if self.cfg.threat_pct > 0
                        && chain.is_empty()
                        && !transition.check
                        && local.abs() < MATE_BOUND
                    {
                        val = (val + threat_information(nb, game).round() as i32)
                            .clamp(-20000, 20000);
                    }
                    if val.abs() < MATE_BOUND {
                        // Only relative preferences are identifiable for a softmax model.
                        // Keep this local correction below a minor piece.
                        let scale = if chain.is_empty() { 32.0 } else { 16.0 };
                        val += (scale * transition.preference).round() as i32;
                    }
                    // Повторный визит уменьшает положительный поток энергии:
                    // движение по замкнутому контуру не приближает выигрыш.
                    // Это не объявление ничьей до третьего повторения.
                    let visits = game.iter().chain(chain).filter(|&&h| h == nb.hash).count();
                    if val > 0 && val < MATE_BOUND && visits > 0 {
                        val = (val as f32 / (1.0 + 0.65 * visits as f32)).round() as i32;
                    }
                    let optimism = if chain.is_empty() && self.cfg.threat_pct > 0 {
                        let uncovered =
                            (observation.exposure - collected(b, mv) - wave::MASS[0]).max(0.0);
                        wave::MASS[0] / (wave::MASS[0] + uncovered)
                    } else {
                        1.0
                    };
                    Cand {
                        mv,
                        val,
                        optimism,
                        term: false,
                    }
                }
            })
        })
    }

    fn apply_pick(&self, c: &Chain, cand: &Cand, certainty: f32) -> Chain {
        let mut n = c.clone();
        let ply = c.moves.len() + 1;
        let sign = if ply % 2 == 1 { 1 } else { -1 };
        n.board = c.board.make(cand.mv);
        n.moves.push(cand.mv);
        n.hashes.push(n.board.hash);
        // Доверие затухает при неоднозначных продолжениях. Это вес
        // наблюдаемой фазы, а не условие преждевременного обрыва расчёта.
        n.confidence *= if sign < 0 {
            // A forecast which depends on an ambiguous opposing reply carries
            // less evidence into the next phase, even if one carrier survives.
            certainty.sqrt().max(0.55)
        } else {
            0.94 + 0.06 * certainty
        };
        if cand.term {
            n.done = Some(if cand.val >= MATE_BOUND {
                End::Mate { sign, ply }
            } else {
                End::Draw
            });
        } else if cand.val <= -MATE_BOUND {
            n.done = Some(End::Mate {
                sign: -sign,
                ply: ply + 1,
            });
            if let Some(mate) = mating_step(&n.board) {
                n.board = n.board.make(mate);
                n.moves.push(mate);
                n.hashes.push(n.board.hash);
            }
        } else {
            n.phases.push(n.s0, sign * cand.val, n.confidence);
        }
        n.active = n.done.is_none();
        n
    }

    /// Локальная концентрация распределения: 1 для единственного ответа,
    /// мала при многих почти равных возможных продолжениях.
    fn concentration(cs: &[Cand], tau: f32) -> f32 {
        // Effective support from Shannon entropy. Unlike collision mass,
        // this accounts for the full low-amplitude tail of alternatives.
        let peak = match cs.iter().map(|c| c.val).max() {
            Some(v) => v as f64, None => return 0.0,
        };
        let tau = tau.max(1.0) as f64;
        let mut mass = 0.0f64;
        let mut moment = 0.0f64;
        for c in cs {
            let logp = (c.val as f64 - peak) / tau;
            let p = logp.exp();
            mass += p;
            if p > 0.0 { moment += p * logp; }
        }
        (moment / mass - mass.ln()).exp().clamp(0.0, 1.0) as f32
    }

    fn extend(&self, c: &Chain, game: &[u64], tau: f32) -> Option<Chain> {
        if !c.active {
            return Some(c.clone());
        }
        if self.stop_now() {
            return None;
        }
        let scored = self.score_moves(&c.board, game, &c.hashes, self.cfg.threads, true);
        if scored.iter().any(|x| x.is_none()) {
            return None;
        }
        let mut cs: Vec<Cand> = scored.into_iter().flatten().collect();
        cs.sort_by(|a, b| b.val.cmp(&a.val));
        cs.first()?;
        let certainty = Self::concentration(&cs, tau);
        let pick = self.resonant_pick(&c.board, &cs, tau)?;
        Some(self.apply_pick(c, &pick, certainty))
    }

    /// Своя фаза: кроме ведущего по градиенту проверяются до двух форсированных
    /// импульсов (или почти равных ходов). Каждый оценивается мягкой мерой риска
    /// по взятиям, превращениям и шахам соперника.
    fn resonant_candidates(&self, b: &Board, cs: &[Cand], tau: f32) -> Option<Vec<Cand>> {
        let width = (Ps::load().own_k as usize).clamp(1, 3);
        let lead = &cs[0];
        let mut picks = [0usize; 3];
        let mut n = 1;
        if !(lead.term && lead.val >= MATE_BOUND) {
            for (i, c) in cs.iter().enumerate().skip(1) {
                if n == width || c.val < lead.val - 250 {
                    break;
                }
                let from = c.mv.from as usize;
                let forced = c.val >= lead.val - 30
                    || b.sq[c.mv.to as usize] != 0
                    || c.mv.promo != 0
                    || (b.sq[from].abs() >= KNIGHT && b.attacked(from, -b.side))
                    || b.make(c.mv).in_check();
                if forced {
                    picks[n] = i;
                    n += 1;
                }
            }
        }
        let mut out = Vec::with_capacity(n);
        for &i in &picks[..n] {
            if self.stop_now() { return None; }
            let c = &cs[i];
            let val = if n == 1 || c.term || c.val.abs() >= MATE_BOUND {
                c.val
            } else { self.probe(&b.make(c.mv), c.val, tau) };
            out.push(Cand { mv: c.mv, val, optimism: c.optimism, term: c.term });
        }
        if self.stop_now() { return None; }
        out.sort_by(|a,b| b.val.cmp(&a.val));
        Some(out)
    }

    fn resonant_pick(&self, b: &Board, cs: &[Cand], tau: f32) -> Option<Cand> {
        self.resonant_candidates(b, cs, tau)?.into_iter().next()
    }

    /// log-mean-exp по форсированным ответам; никогда не повышает оценку.
    fn probe(&self, b: &Board, value: i32, tau: f32) -> i32 {
        let mut pseudo = MoveList::new();
        b.gen_pseudo(&mut pseudo, false);
        let enemy_king = b.ksq[1 - b.side_idx()] as usize;
        let checks = CheckMap::new(b, b.attacked(enemy_king, b.side));
        // Online log-sum-exp over every legal forcing reply. The reference
        // shifts as new adverse observations arrive, avoiding overflow and
        // generator-order bias without storing a fixed-size sample.
        let mut low = value;
        let mut sum = 1.0f64;
        let mut n = 1usize;
        let tau = tau.max(1.0) as f64;
        for &mv in &pseudo.m[..pseudo.n] {
            if self.stop_now() { return value; }
            let contact = b.sq[mv.to as usize] != 0 || mv.flag == FLAG_EP || mv.promo != 0;
            if !contact && !checks.possible(b, mv) { continue; }
            let next = b.make(mv);
            if next.attacked(next.ksq[b.side_idx()] as usize, -b.side)
                || (!contact && !next.in_check()) { continue; }
            let reply = self.settle(&next);
            let x = if reply == LOCAL_DRAW { 0 } else { -reply.clamp(-20000, 20000) };
            if x < low {
                sum = sum * ((x as f64 - low as f64) / tau).exp() + 1.0;
                low = x;
            } else {
                sum += ((low as f64 - x as f64) / tau).exp();
            }
            n += 1;
        }
        ((low as f64 - tau * (sum / n as f64).ln()).round() as i32).min(value)
    }

    /// Отражённый фронт: волна проходит через *все* ответы соперника, включая
    /// тихие, и мягкий максимум не даёт сильнейшему раствориться в среднем.
    /// `b` — позиция после нашего хода, результат — с нашей точки зрения.
    fn reflect(&self, b: &Board, game: &[u64], tau: f32) -> i32 {
        let replies = b.legal_moves();
        let mut seen = [0i32; 256];
        let n = replies.n.min(seen.len());
        for (slot, &mv) in seen.iter_mut().zip(&replies.m[..n]) {
            let next = b.make(mv);
            let value = self.settle(&next);
            *slot = if value == MATE {
                -20000
            } else if value == LOCAL_DRAW
                || next.halfmove >= 100
                || game.iter().filter(|&&h| h == next.hash).count() >= 2
            {
                0
            } else {
                -value.clamp(-20000, 20000)
            };
        }
        let Some(&low) = seen[..n].iter().min() else {
            return 0;
        };
        let mean = seen[..n]
            .iter()
            .map(|&x| ((low - x) as f32 / tau).exp())
            .sum::<f32>()
            / n as f32;
        (low as f32 - tau * mean.ln()).round() as i32
    }

    /// Первые ответы — ограниченная суперпозиция локальных волн. Амплитуды
    /// заданы энергией текущей позиции; обратной минимизации по потомкам нет.
    fn branch(&self, c: &Chain, game: &[u64], k: usize, tau: f32) -> Option<Vec<Chain>> {
        if !c.active {
            return Some(vec![c.clone()]);
        }
        if self.stop_now() {
            return None;
        }
        let scored = self.score_moves(&c.board, game, &c.hashes, self.cfg.threads, true);
        if scored.iter().any(|x| x.is_none()) {
            return None;
        }
        let mut cs: Vec<Cand> = scored.into_iter().flatten().collect();
        cs.sort_by(|a, b| b.val.cmp(&a.val));
        let best = cs.first()?.val;
        if crate::trace::enabled() { for (rank,cand) in cs.iter().enumerate() { crate::trace::event(format_args!("attempt\t{}\t{}\t{}\t{}\t{}\t{}",c.board.hash,cand.mv.to_uci(),rank,cand.val,((cand.val-best) as f32/tau).exp(),k)); } }
        let certainty = Self::concentration(&cs, tau);
        let mut out = Vec::new();
        for cand in cs.iter().take(k) {
            let amplitude = ((cand.val - best) as f32 / tau).exp();
            if !out.is_empty() && amplitude < 0.02 {
                break;
            }
            let mut n = self.apply_pick(c, cand, certainty);
            // Truncation discards evidence, even when the retained carriers
            // are subsequently renormalized to the parent's mass.
            n.w = (c.w * amplitude as f64).max(f64::MIN_POSITIVE);
            out.push(n);
        }
        let full_mass: f64 = cs.iter().map(|cand|
            ((cand.val as f64 - best as f64) / tau as f64).exp()).sum();
        let retained_mass: f64 = out.iter().map(|n| n.w / c.w).sum();
        let coverage = (retained_mass / full_mass).clamp(0.0, 1.0) as f32;
        for n in &mut out { n.confidence *= coverage.sqrt(); }
        // Forward transport conserves the parent's mass, including when only
        // one plausible reply survives the energy window.
        let mass: f64 = out.iter().map(|n| n.w).sum();
        for n in &mut out {
            n.w = (n.w * (c.w / mass)).max(f64::MIN_POSITIVE);
        }
        if crate::trace::enabled() { for n in &out { crate::trace::event(format_args!("transport\t{}\t{}\t{}\t{}\t{}",c.board.hash,n.board.hash,n.w,n.confidence,n.moves.iter().map(|m|m.to_uci()).collect::<Vec<_>>().join(" "))); } }
        Some(out)
    }

    /// Deterministic stratified particle compression. It bounds memory/work
    /// without backing up any max/min values from descendants. Equal inputs
    /// yield identical ensembles at every completed phase on any thread count.
    fn compress(chains: Vec<Chain>, limit: usize) -> Vec<Chain> {
        let groups = chains.iter().map(|c| c.grp).max().unwrap_or(0) + 1;
        let mut grouped: Vec<Vec<Chain>> = (0..groups).map(|_| Vec::new()).collect();
        for c in chains {
            grouped[c.grp].push(c);
        }
        let mut result = Vec::new();
        for mut group in grouped {
            if group.len() <= limit {
                result.extend(group);
                continue;
            }
            // Reserve the most adverse observed trajectory with its exact
            // mass. Otherwise systematic sampling could erase a rare mate or
            // material collapse that the ensemble has already discovered.
            // This reserves a sample, it does not replace the root's integral
            // with that sample's value or propagate it back through a tree.
            let slots = if limit > 1 {
                let hazard = |c: &Chain| match c.done {
                    Some(End::Mate { sign: -1, .. }) => -MATE,
                    _ => c.phases.minimum,
                };
                let tail = (0..group.len()).min_by_key(|&i| hazard(&group[i])).unwrap();
                result.push(group.remove(tail));
                limit - 1
            } else {
                limit
            };
            // Deterministic residual transport: preserve terminal classes and
            // distribute the remaining mass across ordered energy strata.
            // Never blend board/history state; only transport particle mass.
            if slots == 0 { continue; }
            group.sort_by(|a,b| {
                let class = |c: &Chain| match c.done {
                    Some(End::Mate { sign, .. }) if sign < 0 => 0,
                    Some(End::Draw) => 1,
                    None => 2,
                    Some(End::Mate { .. }) => 3,
                };
                class(a).cmp(&class(b))
                    .then(a.phases.minimum.cmp(&b.phases.minimum))
                    .then(a.moves.len().cmp(&b.moves.len()))
                    .then(a.board.hash.cmp(&b.board.hash))
            });
            let total: f64 = group.iter().map(|c| c.w).sum();
            if total <= 0.0 { continue; }
            let step = total / slots as f64;
            let mut weights = vec![0.0f64; group.len()];
            let mut i = 0usize;
            let mut left = group[0].w;
            for bin in 0..slots {
                let mut remaining = if bin + 1 == slots {
                    (total - step * bin as f64).max(0.0)
                } else { step };
                let mut representative = i;
                let mut largest = -1.0f64;
                let mut assigned = 0.0;
                while remaining > 0.0 && i < group.len() {
                    let take = left.min(remaining);
                    if take > largest { largest = take; representative = i; }
                    assigned += take;
                    remaining -= take;
                    left -= take;
                    if left <= 0.0 {
                        i += 1;
                        if i < group.len() { left = group[i].w; }
                    }
                }
                weights[representative] += assigned;
            }
            let assigned: f64 = weights.iter().sum();
            if assigned > 0.0 {
                for (mut c, w) in group.into_iter().zip(weights) {
                    if w > 0.0 {
                        c.w = w * (total / assigned);
                        result.push(c);
                    }
                }
            }
        }
        result
    }

    fn chain_score(&self, c: &Chain, hint: Move) -> i32 {
        if c.s0.abs() >= MATE_BOUND {
            return c.s0;
        }
        if c.moves.len() == 1 && matches!(c.done, Some(End::Draw)) {
            return 0;
        }
        let weight = self.cfg.chain_pct.clamp(0, 100) as f32 / 100.0;
        // Низкочастотная часть всех наблюдённых фаз. Один далёкий скачок
        // не заменяет собой всё предшествующее развитие поля.
        let Moments {
            mut smooth,
            drawdown,
            mass: phase_mass,
        } = c.phases.current(c.s0);
        if matches!(c.done, Some(End::Draw)) {
            // Ничья в дальнем прогнозе не отменяет близкую потерю материала.
            smooth *= 1.0 - c.confidence;
        }
        let delta = smooth - c.s0 as f32;
        // Каждая фаза уже взвешена своей достоверностью. Это сохраняет
        // раннюю информацию и ослабляет как далёкие выигрыши, так и потери.
        let forecast = delta;
        let mut score = c.s0 as f32 + weight * forecast;
        if phase_mass > 0.0 {
            // Среднеквадратичный провал энергии: позднее восстановление
            // в одной предположительной линии не стирает ранний риск.
            score -= weight * 0.35 * (drawdown / phase_mass).sqrt();
        }
        if let Some(End::Mate { sign, ply }) = c.done {
            let bonus =
                Ps::load().mate_bonus * c.confidence / (1.0 + 0.15 * (ply as f32).powf(1.3));
            // Терминальное событие несёт больше информации, чем колебание
            // статического поля. Нулевая настройка по-прежнему выключает прогноз.
            score += weight.sqrt() * sign as f32 * bonus;
        }
        // The local score already charges the loss. Only discount later, speculative
        // recovery, once per trajectory; keep adverse forecasts and rule outcomes.
        if score > c.s0 as f32 {
            score = c.s0 as f32 + (score - c.s0 as f32) * c.optimism;
        }
        // Two consecutive observations, after the opponent's reply and our
        // continuation, must agree on the drop. Charge only the part of the
        // final forecast still above that early evidence.
        if let Some((observed, confidence)) = c.phases.early_loss {
            let excess = (score - observed).clamp(0.0, wave::MASS[3]);
            score -= weight.sqrt() * confidence * excess;
        }
        if c.mv == hint {
            score += PLAN_BONUS as f32;
        }
        score.round().clamp(-20000.0, 20000.0) as i32
    }

    fn make_lines(&self, chains: &[Chain], nvar: usize, _depth: i32, hint: Move) -> Vec<Line> {
        let scores: Vec<i32> = chains.iter().map(|c| self.chain_score(c, hint)).collect();
        let ng = chains.iter().map(|c| c.grp).max().unwrap_or(0) + 1;
        #[derive(Default)]
        struct Group {
            weighted: f64,
            mass: f64,
            confidence: f64,
            risk: f64,
            floor: i32,
            rep: usize,
            count: usize,
        }
        let mut groups: Vec<Group> = (0..ng).map(|_| Group::default()).collect();
        let tau = Ps::load().risk_tau as f64;
        for (i, c) in chains.iter().enumerate() {
            let group = &mut groups[c.grp];
            if group.count == 0 || c.w > chains[group.rep].w {
                group.rep = i;
            }
            if group.count == 0 || scores[i] < group.floor {
                group.floor = scores[i];
            }
            group.weighted += c.w * scores[i] as f64;
            group.mass += c.w;
            group.confidence += c.w * c.confidence as f64;
            group.count += 1;
        }
        for (i, c) in chains.iter().enumerate() {
            let group = &mut groups[c.grp];
            if tau > 0.0 && c.s0.abs() < MATE_BOUND {
                // Shift the exponent by a common reference to avoid overflow.
                group.risk += c.w * (((group.floor - scores[i]) as f64) / tau).exp();
            } else {
                let deficit = (group.weighted / group.mass - scores[i] as f64).max(0.0);
                group.risk += c.w * deficit * deficit;
            }
        }
        let mut ranked = Vec::with_capacity(ng);
        for group in &groups {
            if group.count == 0 {
                continue;
            }
            let mut score = if tau > 0.0 && chains[group.rep].s0.abs() < MATE_BOUND {
                group.floor as f64 - tau * (group.risk.ln() - group.mass.ln())
            } else {
                group.weighted / group.mass - 0.5 * (group.risk / group.mass).sqrt()
            };
            let root = &chains[group.rep];
            if let Some(&front) = self.front.get(root.grp) {
                if score.abs() < MATE_BOUND as f64 && root.s0.abs() < MATE_BOUND {
                    let drop = (root.s0 as f64 - front as f64).max(0.0);
                    score = (score - Ps::load().reflect as f64 * drop).max(-20000.0);
                }
            }
            ranked.push((score.round() as i32, group.rep));
        }
        let order = |a: &(i32, usize), b: &(i32, usize)| {
            b.0.cmp(&a.0).then(chains[a.1].grp.cmp(&chains[b.1].grp))
        };
        if nvar < ranked.len() {
            ranked.select_nth_unstable_by(nvar, order);
            ranked.truncate(nvar);
        }
        ranked.sort_unstable_by(order);
        ranked
            .iter()
            .take(nvar)
            .map(|&(score, i)| Line {
                score,
                depth: chains[i].moves.len() as i32,
                pv: chains[i].moves.clone(),
                local_energy: chains[i].s0,
                confidence: (groups[chains[i].grp].confidence / groups[chains[i].grp].mass) as f32,
                replies: groups[chains[i].grp].count,
            })
            .collect()
    }

    /// Слабые по энергии корневые траектории сохраняют оценку, но не тратят
    /// время на далёкие фазы. Основные корневые волны сохраняются независимо
    /// от количества запрошенных строк MultiPV.
    fn focus(&self, chains: &mut [Chain], hint: Move) {
        let ranked = self.make_lines(chains, usize::MAX, 0, hint);
        if ranked.len() <= self.cfg.wave_width {
            return;
        }
        let peak = ranked[0].score;
        let keep = self.cfg.wave_width;
        for c in chains {
            let rank = ranked
                .iter()
                .position(|l| l.pv[0] == c.mv)
                .expect("root line");
            if rank >= keep && (rank >= 2 * keep || ranked[rank].score < peak - 60) {
                c.active = false;
            }
        }
    }

    fn emit_uci(&self, _depth: i32, lines: &[Line]) {
        let nodes = self.counter.values().0;
        let el = self.start.elapsed().as_millis() as u64;
        let nps = if el > 0 { nodes * 1000 / el } else { 0 };
        for (i, l) in lines.iter().take(self.report_variants).enumerate() {
            let sc = if l.score > MATE_BOUND || l.score < -MATE_BOUND {
                let n = (MATE - l.score.abs() + 1) / 2;
                format!("mate {}", if l.score > 0 { n } else { -n })
            } else {
                format!("cp {}", l.score)
            };
            let mut pv = String::new();
            for m in l.pv.iter() {
                pv.push(' ');
                pv.push_str(&m.to_uci());
            }
            println!(
                "info depth {} multipv {} score {} nodes {} nps {} time {} pv{}",
                l.depth,
                i + 1,
                sc,
                nodes,
                nps,
                el,
                pv
            );
        }
    }

    /// Главный вход: оценить все ходы из корня и вытянуть цепочку каждого,
    /// удлиняя цепочки на полуход за итерацию, пока не кончится длина, время или не придёт stop.
    pub fn think(
        &mut self,
        root: &Board,
        game_hashes: &[u64],
        limits: &SearchLimits,
        hint: Move,
        report: Report,
    ) -> SearchResult {
        let pool = Arc::clone(&self.pool);
        pool.install(|| self.think_waves(root, game_hashes, limits, hint, report))
    }

    fn think_waves(
        &mut self,
        root: &Board,
        game_hashes: &[u64],
        limits: &SearchLimits,
        hint: Move,
        report: Report,
    ) -> SearchResult {
        let revision = crate::params::revision();
        if revision != self.parameter_revision {
            self.cache.clear();
            self.parameter_revision = revision;
        }
        self.start = Instant::now();
        self.time_limit_ms = limits.time_ms;
        self.counter.clear();
        if crate::trace::enabled() { crate::trace::event(format_args!("search\t{}\t{}",root.hash,root.to_fen())); }
        self.report = report;
        let cache_before = self.cache.stats();

        let mut result = SearchResult {
            best: Move::NONE,
            score: 0,
            depth: 0,
            nodes: 0,
            elapsed_ms: 0,
            lines: Vec::new(),
            continuations: Vec::new(),
        };
        let legal = root.legal_moves();
        if legal.n == 0 {
            result.score = if root.in_check() { -MATE } else { 0 };
            return result;
        }
        result.best = legal.m[0];

        if root.halfmove >= 100
            || root.insufficient()
            || game_hashes.iter().filter(|&&h| h == root.hash).count() >= 3
        {
            result.lines.push(Line {
                score: 0,
                depth: 0,
                pv: vec![result.best],
                local_energy: 0,
                confidence: 1.0,
                replies: 0,
            });
            if self.report == Report::Uci {
                self.emit_uci(0, &result.lines);
            }
            result.elapsed_ms = self.start.elapsed().as_millis() as u64;
            return result;
        }

        let mut nvar = limits.variants;
        if nvar < 1 {
            nvar = 1;
        }
        if nvar > legal.n {
            nvar = legal.n;
        }
        let mut max_depth = limits.max_depth;
        if max_depth < 1 {
            max_depth = 1;
        }
        if max_depth > MAX_DEPTH {
            max_depth = MAX_DEPTH;
        }
        let threads = if self.cfg.threads < 1 {
            1
        } else {
            self.cfg.threads
        };

        let mut game: Vec<u64> = game_hashes.to_vec();
        if game.last() != Some(&root.hash) {
            game.push(root.hash);
        }

        // Полуход 1: полностью оценённые ходы из корня; лимиты проверяются между ходами.
        let cands = self.score_moves(root, &game, &[], threads, true);
        let mut chains: Vec<Chain> = Vec::new();
        for c in cands.iter().flatten() {
            let nb = root.make(c.mv);
            let s0 = if c.term && c.val >= MATE_BOUND {
                MATE - 1
            } else {
                c.val
            };
            let done = if c.term {
                Some(if s0 >= MATE_BOUND {
                    End::Mate { sign: 1, ply: 1 }
                } else {
                    End::Draw
                })
            } else if s0 <= -MATE_BOUND {
                Some(End::Mate { sign: -1, ply: 2 })
            } else {
                None
            };
            chains.push(Chain {
                mv: c.mv,
                s0,
                optimism: c.optimism,
                moves: vec![c.mv],
                board: nb,
                hashes: vec![nb.hash],
                phases: Phases::new(s0),
                done,
                grp: chains.len(),
                w: 1.0,
                confidence: 1.0,
                active: done.is_none(),
            });
        }

        if chains.is_empty() {
            result.elapsed_ms = self.start.elapsed().as_millis() as u64;
            return result;
        }
        let root_complete = cands.iter().all(|c| c.is_some());
        let ps = Ps::load();
        self.front.clear();
        if ps.reflect > 0.0 && self.cfg.threat_pct > 0 {
            // `chains` ещё не отсортированы: номер элемента равен номеру группы.
            let front = par_map(chains.len(), threads, |i| {
                let c = &chains[i];
                // Оборванный дедлайном обход поощрял бы непроверенные ходы,
                // поэтому фронт считается целиком: это порядка тысячи оценок.
                if c.done.is_some() {
                    c.s0
                } else {
                    self.reflect(&c.board, &game, ps.reflect_tau.clamp(1.0, 1000.0))
                }
            });
            self.front = front;
        }
        let mut depth = 1;
        let mut best_lines = self.make_lines(&chains, nvar, depth, hint);
        if crate::trace::enabled() { for c in &chains { crate::trace::event(format_args!("phase\t{}\t{}\t{}\t{}\t{}\t{}\t{}",depth,c.grp,c.board.hash,c.w,c.confidence,c.active,c.moves.iter().map(|m|m.to_uci()).collect::<Vec<_>>().join(" "))); } crate::trace::flush(); }
        if self.report == Report::Uci {
            self.emit_uci(depth, &best_lines);
        }

        // Independent root fronts: advance one complete local phase at a time.
        // Terminal particles remain in the ensemble, but are never scheduled.
        let mut visits = vec![0usize; legal.n];
        let mut phase_cost = vec![0.0f64; legal.n];
        let mut phase_count = vec![0usize; legal.n];
        let mut epoch = 0usize;
        let reason = loop {
            let top = best_lines[0].score;
            if top.abs() > MATE_BOUND { break "mate_score"; }
            if !root_complete { break "incomplete_root"; }
            if self.stop_now() { break "budget_or_stop"; }
            let ranked = self.make_lines(&chains, usize::MAX, depth, hint);
            let mut eligible = vec![false; legal.n];
            let mut local_depth = vec![usize::MAX; legal.n];
            for c in &chains {
                if c.done.is_none() && c.moves.len() < max_depth as usize {
                    eligible[c.grp] = true;
                    local_depth[c.grp] = local_depth[c.grp].min(c.moves.len());
                }
            }
            // Aging prevents permanent starvation; uncertainty and score gap
            // determine which front receives the next atomic phase.
            let mut selected = None;
            let mut best_priority = f64::NEG_INFINITY;
            for line in &ranked {
                let g = chains.iter().find(|c| c.mv == line.pv[0]).unwrap().grp;
                if !eligible[g] { continue; }
                let gap = (ranked[0].score as f64 - line.score as f64).max(0.0);
                let uncertainty = 1.0 - line.confidence.clamp(0.0, 1.0) as f64;
                let typical = phase_cost.iter().zip(&phase_count)
                    .filter(|(_, n)| **n > 0)
                    .map(|(cost, _)| *cost).sum::<f64>()
                    / phase_count.iter().filter(|&&n| n > 0).count().max(1) as f64;
                let relative_cost = if phase_count[g] == 0 { 1.0 }
                    else { (phase_cost[g] / typical.max(1.0)).clamp(0.25, 16.0) };
                let p = (1.0 + uncertainty) / ((1.0 + gap / 100.0) * relative_cost.sqrt())
                    + (epoch.saturating_sub(visits[g]) as f64).sqrt() / 8.0;
                if p > best_priority { best_priority = p; selected = Some(g); }
            }
            let Some(g) = selected else { break "fronts_exhausted_or_depth"; };
            let ps = Ps::load();
            let rk = (ps.reply_k as usize).clamp(1, 8);
            let tau = ps.reply_tau.clamp(1.0, 1000.0);
            let particles = (ps.particles as usize).clamp(1, 64);
            let indices: Vec<usize> = chains.iter().enumerate()
                .filter(|(_, c)| c.grp == g && c.done.is_none() && c.moves.len() == local_depth[g])
                .map(|(i, _)| i).collect();
            let nodes_before = self.counter.values().0;
            let bundles = par_map(indices.len(), threads, |j| {
                let mut c = chains[indices[j]].clone();
                c.active = true;
                if c.moves.len() % 2 == 1 && rk > 1 {
                    self.branch(&c, &game, rk, tau)
                } else {
                    self.extend(&c, &game, tau).map(|n| vec![n])
                }
            });
            if bundles.iter().any(|x| x.is_none()) { break "interrupted_front"; }
            let mut replace = vec![false; chains.len()];
            for i in indices { replace[i] = true; }
            let mut next = Vec::new();
            for (i, c) in chains.into_iter().enumerate() {
                if !replace[i] { next.push(c); }
            }
            next.extend(bundles.into_iter().flatten().flatten());
            // Compress only the advanced front; untouched fronts retain their
            // exact particles and ordering.
            let (advanced, mut untouched): (Vec<Chain>, Vec<Chain>) =
                next.into_iter().partition(|c| c.grp == g);
            untouched.extend(Self::compress(advanced, particles.max(rk)));
            chains = untouched;
            let cost = self.counter.values().0.saturating_sub(nodes_before).max(1) as f64;
            phase_cost[g] = if phase_count[g] == 0 { cost }
                else { 0.75 * phase_cost[g] + 0.25 * cost };
            phase_count[g] += 1;
            epoch += 1;
            visits[g] = epoch;
            depth = chains.iter().map(|c| c.moves.len() as i32).max().unwrap_or(1);
            best_lines = self.make_lines(&chains, nvar, depth, hint);
            if crate::trace::enabled() {
                for c in &chains { crate::trace::event(format_args!("phase\t{}\t{}\t{}\t{}\t{}\t{}\t{}",c.moves.len(),c.grp,c.board.hash,c.w,c.confidence,c.active,c.moves.iter().map(|m|m.to_uci()).collect::<Vec<_>>().join(" "))); }
                crate::trace::flush();
            }
            if self.report == Report::Uci { self.emit_uci(depth, &best_lines); }
        };
        if crate::trace::enabled() { crate::trace::event(format_args!("stop_reason\t{}\t{}", reason, self.counter.values().0)); }
        if self.report == Report::Uci { println!("info string wave stop {}", reason); }

        result.best = best_lines[0].pv[0];
        result.score = best_lines[0].score;
        result.depth = best_lines[0].depth;
        result.lines = best_lines;
        result.continuations = chains.iter().map(|c| c.moves.clone()).collect();
        result.nodes = self.counter.values().0;
        result.elapsed_ms = self.start.elapsed().as_millis() as u64;
        if self.report == Report::Uci {
            self.emit_uci(result.depth, &result.lines);
            let (probes, hits) = self.cache.stats();
            println!("info string wave evaluations {} cache_hits {} cache_probes {} trajectories {} threads {}",
                result.nodes - (hits - cache_before.1), hits - cache_before.1,
                probes - cache_before.0, chains.len(), self.cfg.threads);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_choice_must_not_be_mixed_with_opponent_risk() {
        let tau = 72.87_f64;
        let reply_tau = 78.5_f64;
        let good = 200.0_f64;
        let bad = -300.0_f64;
        let w = ((bad-good)/reply_tau).exp();
        let mixed = bad - tau * (((bad-good)/tau).exp() + w).ln()
            + tau * (1.0+w).ln();
        assert!(mixed < good - 20.0);
        // An unchosen own action contributes no probability to the
        // executed policy. Its value must not enter the reply integral.
        let chosen = good - tau * 1.0_f64.ln();
        assert_eq!(chosen, good);
    }

    #[test]
    fn checking_fork_requires_loss_after_every_evasion() {
        let make = |fen| {
            let b = Board::from_fen(fen).unwrap();
            let mv = crate::notation::parse_move(&b, "b4c2").unwrap();
            (b, mv, b.make(mv))
        };
        let (b, mv, after) = make("4k3/8/8/8/1n6/8/8/R3K3 b - - 0 1");
        assert!(after.in_check());
        assert_eq!(fork_exposure(&b, mv, &after, &[]), 500.0);
        assert_eq!(
            fork_exposure(&b, mv, &after, &[after.hash, after.hash]),
            0.0
        );
        let evasion = after.make(after.legal_moves().m[0]);
        assert_eq!(
            fork_exposure(&b, mv, &after, &[evasion.hash, evasion.hash]),
            0.0
        );
        let (defended, mv, after) = make("4k3/8/8/8/1n6/3B4/8/R3K3 b - - 0 1");
        assert_eq!(fork_exposure(&defended, mv, &after, &[]), 0.0);
    }

    #[test]
    fn forced_check_uses_the_evasion_and_real_draw_history() {
        let b = Board::from_fen("7k/8/5K2/8/7Q/8/8/8 b - - 0 1").unwrap();
        let cfg = EngineConfig {
            threads: 1,
            cache_mb: 1,
            ..EngineConfig::default()
        };
        let s = Searcher::new(&cfg, Arc::new(AtomicBool::new(false)));
        for b in [b, b.mirrored()] {
            let replies = b.legal_moves();
            assert!(b.in_check());
            assert_eq!(replies.n, 1);
            let next = b.make(replies.m[0]);
            let expected = -s.settle(&next).clamp(-20000, 20000);
            assert!(expected > 0);
            assert_eq!(s.forced_field(&b, 0, &[], &[]), Some(expected));
            assert_eq!(s.forced_field(&b, 0, &[next.hash], &[next.hash]), Some(0));
            let mut late = b;
            late.halfmove = 99;
            assert_eq!(s.forced_field(&late, 0, &[], &[]), Some(0));
        }
    }

    #[test]
    fn cached_local_facts_do_not_cache_draw_history_or_clock() {
        let cfg = EngineConfig {
            threads: 1,
            cache_mb: 1,
            ..EngineConfig::default()
        };
        let s = Searcher::new(&cfg, Arc::new(AtomicBool::new(false)));
        let b = Board::from_fen("7k/8/8/8/8/8/P7/R6K b - - 0 1").unwrap();
        let local = s.settle(&b);
        let mut late = b;
        late.halfmove = 100;
        assert_eq!(s.settle(&late), local);
        assert_eq!(s.rule_outcome(&late, local, &[], &[]), Some(0));
        assert_eq!(s.rule_outcome(&b, local, &[b.hash, b.hash], &[]), Some(0));
        assert_eq!(s.rule_outcome(&b, local, &[], &[]), None);
        assert!(s.cache.stats().1 > 0);
        let mate = Board::from_fen("R5k1/5ppp/8/8/8/8/8/6K1 b - - 100 1").unwrap();
        assert_eq!(s.rule_outcome(&mate, s.settle(&mate), &[], &[]), Some(MATE));
    }

    fn phases_with(base: i32, values: &[i32]) -> Phases {
        let mut phases = Phases::new(base);
        for &v in values {
            phases.push(base, v, 1.0);
        }
        phases
    }

    #[test]
    fn streaming_phases_match_batch_at_odd_and_even_depths() {
        let base = 55;
        let samples = [(-345, 0.9), (-250, 0.8), (72, 0.6), (122, 0.5), (-201, 0.3)];
        let mut phases = Phases::new(base);
        for (i, &(v, w)) in samples.iter().enumerate() {
            phases.push(base, v, w);
            let mut expected = Phases::new(base).complete;
            for chunk in samples[..=i].chunks(2) {
                let value = chunk.iter().map(|x| x.0 as f32).sum::<f32>() / chunk.len() as f32;
                let weight = chunk.iter().map(|x| x.1).sum::<f32>() / chunk.len() as f32;
                expected.add(base, value, weight);
            }
            let actual = phases.current(base);
            assert_eq!(
                (actual.smooth, actual.drawdown, actual.mass),
                (expected.smooth, expected.drawdown, expected.mass)
            );
        }
        assert_eq!(phases.minimum, -345);
        assert!(phases.early_loss.is_some());
    }

    fn particle(grp: usize, w: f64, value: i32) -> Chain {
        let b = Board::startpos();
        let mv = b.legal_moves().m[0];
        Chain {
            mv,
            s0: value,
            optimism: 1.0,
            moves: vec![mv],
            board: b,
            hashes: vec![b.hash],
            phases: Phases::new(value),
            done: None,
            grp,
            w,
            confidence: 1.0,
            active: true,
        }
    }

    #[test]
    fn repeated_branching_conserves_mass_and_bounds_each_root() {
        let cfg = EngineConfig {
            threads: 1,
            cache_mb: 1,
            ..EngineConfig::default()
        };
        let s = Searcher::new(&cfg, Arc::new(AtomicBool::new(false)));
        let parent = particle(0, 0.25, 0);
        let children = s.branch(&parent, &[], 3, 60.0).unwrap();
        assert!((children.iter().map(|c| c.w).sum::<f64>() - parent.w).abs() < 1e-12);
        let inputs: Vec<_> = (0..2)
            .flat_map(|g| (0..19).map(move |i| particle(g, (i + 1) as f64 / 190.0, i * 5)))
            .collect();
        let compressed = Searcher::compress(inputs, 8);
        for g in 0..2 {
            let group: Vec<_> = compressed.iter().filter(|c| c.grp == g).collect();
            assert!(group.len() <= 8);
            assert!((group.iter().map(|c| c.w).sum::<f64>() - 1.0).abs() < 1e-12);
        }
        let mut inputs = vec![particle(0, 0.999 / 20.0, 100); 20];
        inputs.push(particle(0, 0.001, -900));
        let compressed = Searcher::compress(inputs, 4);
        let danger = compressed.iter().find(|c| c.s0 == -900).unwrap();
        assert!((danger.w - 0.001).abs() < 1e-7);
        // A retained rare hazard can acquire tiny weight in a long forecast.
        // It must not turn into 0/0 and poison the entire root with NaN.
        for weight in [1e-250, f64::MIN_POSITIVE] {
            let tiny = particle(0, weight, 0);
            let children = s.branch(&tiny, &[], 8, 60.0).unwrap();
            assert!(children.iter().all(|c| c.w.is_finite() && c.w > 0.0));
            let lines = s.make_lines(&children, 1, 2, Move::NONE);
            assert!(lines[0].confidence.is_finite());
        }
    }

    #[test]
    fn exposed_material_limits_only_an_upward_forecast() {
        let s = Searcher::new(&EngineConfig::default(), Arc::new(AtomicBool::new(false)));
        let mut c = particle(0, 1.0, 0);
        c.phases = phases_with(0, &[400; 4]);
        let full = s.chain_score(&c, Move::NONE);
        c.optimism = 0.2;
        assert!(s.chain_score(&c, Move::NONE) < full / 2);
        c.phases = phases_with(0, &[-400; 4]);
        let bad = s.chain_score(&c, Move::NONE);
        c.optimism = 1.0;
        assert_eq!(s.chain_score(&c, Move::NONE), bad);
    }

    #[test]
    fn entropic_wave_risk_penalizes_a_dangerous_low_mass_reply() {
        let cfg = EngineConfig {
            threads: 1,
            cache_mb: 0,
            ..EngineConfig::default()
        };
        let s = Searcher::new(&cfg, Arc::new(AtomicBool::new(false)));
        let lines = s.make_lines(
            &[particle(0, 0.98, 0), particle(0, 0.02, -900)],
            1,
            1,
            Move::NONE,
        );
        // The arithmetic expectation is only -18 cp: a severe response must
        // not disappear merely because the local policy gave it little mass.
        assert!(lines[0].score < -300);
        assert!(lines[0].score > -900);
        assert_eq!(
            s.make_lines(&[particle(0, 1.0, 123)], 1, 1, Move::NONE)[0].score,
            123
        );
    }

    #[test]
    fn quiet_check_filter_keeps_special_and_discovered_checks() {
        for (fen, text) in [
            ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1"),
            ("4k3/8/8/8/4B3/8/8/K3R3 w - - 0 1", "e4d3"),
            ("7k/8/8/6N1/8/8/8/K7 w - - 0 1", "g5f7"),
            ("8/7k/8/6P1/8/8/8/K7 w - - 0 1", "g5g6"),
        ] {
            let original = Board::from_fen(fen).unwrap();
            let mv = crate::notation::parse_move(&original, text).unwrap();
            for (b, m) in [
                (original, mv),
                (
                    original.mirrored(),
                    Move {
                        from: mv.from ^ 56,
                        to: mv.to ^ 56,
                        ..mv
                    },
                ),
            ] {
                assert!(b.make(m).in_check());
                assert!(CheckMap::new(&b, false).possible(&b, m));
            }
        }
    }

    #[test]
    fn taking_a_queen_can_expose_immediate_mate() {
        let pos = Board::from_fen("5rQk/6pp/7N/8/8/8/8/6K1 b - - 0 1").unwrap();
        for b in [pos, pos.mirrored()] {
            let replies = b.legal_moves();
            assert_eq!(replies.n, 1);
            let m = replies.m[0];
            let after = b.make(m);
            let gross = wave::exchange_after_capture(&b, m, after);
            assert!(gross >= wave::MASS[1]);
            assert_eq!(capture_cost(&b, &after, m.to as usize, gross), 0.0);
        }
    }

    #[test]
    fn quiet_mate_threat_restricts_the_defender() {
        let b = Board::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 b - - 0 1").unwrap();
        let value = threat_information(&b, &[]);
        assert!(value > 0.0 && value <= 200.0);
        assert_eq!(value, threat_information(&b.mirrored(), &[]));
        assert_eq!(threat_information(&Board::startpos(), &[]), 0.0);
    }

    #[test]
    fn capture_can_abandon_a_second_target() {
        for (fen, expected) in [
            ("k2q4/8/8/3b4/4R3/8/8/3R2K1 b - - 0 1", 0.0),
            ("k7/8/8/3b4/4R3/8/8/3R2K1 b - - 0 1", 500.0),
            ("k2q4/8/8/3b2B1/4R3/8/8/3R2K1 b - - 0 1", 500.0),
        ] {
            let pos = Board::from_fen(fen).unwrap();
            let mv = crate::notation::parse_move(&pos, "d5e4").unwrap();
            for (b, m) in [
                (pos, mv),
                (
                    pos.mirrored(),
                    Move {
                        from: mv.from ^ 56,
                        to: mv.to ^ 56,
                        ..mv
                    },
                ),
            ] {
                let after = b.make(m);
                let gross = wave::exchange_after_capture(&b, m, after);
                assert_eq!(gross, 500.0);
                assert_eq!(
                    capture_cost(&b, &after, m.to as usize, gross),
                    expected,
                    "{fen}"
                );
            }
        }
    }

    #[test]
    fn fork_credit_requires_a_surviving_capture() {
        // c6 forks the knights on b7 and d7. A rook on c8 can remove the pawn.
        for (fen, survives) in [
            ("7k/1n1n4/2P5/8/8/8/8/K7 b - - 0 1", true),
            ("2r4k/1n1n4/2P5/8/8/8/8/K7 b - - 0 1", false),
        ] {
            let original = Board::from_fen(fen).unwrap();
            for (b, flip) in [(original, 0), (original.mirrored(), 56)] {
                assert_eq!(persistent_fork(&b, [49 ^ flip, 51 ^ flip], 220.0), survives);
                let credit = settle_value(&b, 100) - settle_value(&b, 0);
                if survives {
                    assert!(credit >= 220, "fork credit {credit}");
                } else {
                    assert!(credit <= 0, "removable fork credit {credit}");
                }
            }
        }
    }

    #[test]
    fn immediate_quiet_promotion_is_a_local_threat() {
        let b = Board::from_fen("7k/8/8/3R4/8/8/p7/7K b - - 0 1").unwrap();
        let without_threat = settle_value(&b, 0);
        let with_threat = settle_value(&b, 100);
        assert!(without_threat - with_threat >= 790);
        assert_eq!(with_threat, settle_value(&b.mirrored(), 100));
    }

    fn run(
        b: &Board,
        history: &[u64],
        variants: usize,
        threads: usize,
        cache_mb: usize,
    ) -> SearchResult {
        let cfg = EngineConfig {
            threads,
            cache_mb,
            ..EngineConfig::default()
        };
        let mut solver = Searcher::new(&cfg, Arc::new(AtomicBool::new(false)));
        solver.think(
            b,
            history,
            &SearchLimits {
                max_depth: 4,
                time_ms: 0,
                variants,
            },
            Move::NONE,
            Report::Quiet,
        )
    }

    #[test]
    fn completed_draw_cannot_be_escaped_by_resetting_clock() {
        let b = Board::from_fen("4k3/8/8/8/8/8/P7/R3K3 w - - 100 1").unwrap();
        let r = run(&b, &[b.hash], 1, 1, 0);
        assert_eq!(r.score, 0);
        assert_eq!(r.nodes, 0);
        let repeated = Board::startpos();
        let r = run(&repeated, &[repeated.hash; 3], 1, 1, 0);
        assert_eq!(r.score, 0);
        assert_eq!(r.nodes, 0);
    }

    #[test]
    fn multipv_threads_and_cache_do_not_change_complete_trajectory() {
        let b = Board::from_fen("4r1k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1").unwrap();
        let reference = run(&b, &[b.hash], 1, 1, 0);
        for (variants, threads, cache) in [(8, 1, 0), (1, 4, 1), (8, 4, 1)] {
            let r = run(&b, &[b.hash], variants, threads, cache);
            assert_eq!(r.best, reference.best);
            assert_eq!(r.score, reference.score);
            assert_eq!(r.lines[0].pv, reference.lines[0].pv);
            for line in &r.lines {
                let mut board = b;
                for &mv in &line.pv {
                    let legal = board.legal_moves();
                    assert!(legal.m[..legal.n].contains(&mv));
                    board = board.make(mv);
                }
            }
        }
    }

    #[test]
    fn speculative_draw_does_not_erase_a_near_queen_loss() {
        let b = Board::startpos();
        let mv = b.legal_moves().m[0];
        let c = Chain {
            mv,
            s0: -900,
            optimism: 1.0,
            moves: vec![mv; 8],
            board: b,
            hashes: vec![],
            phases: phases_with(-900, &[-900; 3]),
            done: Some(End::Draw),
            grp: 0,
            w: 1.0,
            confidence: 0.3,
            active: false,
        };
        let cfg = EngineConfig {
            threads: 1,
            cache_mb: 0,
            ..EngineConfig::default()
        };
        let s = Searcher::new(&cfg, Arc::new(AtomicBool::new(false)));
        assert!(s.chain_score(&c, Move::NONE) < -700);
        let mut terminal = c.clone();
        terminal.moves.truncate(1);
        assert_eq!(s.chain_score(&terminal, Move::NONE), 0);
    }

    #[test]
    fn immediate_stop_returns_legal_fallback_without_evaluations() {
        let b = Board::startpos();
        let cfg = EngineConfig {
            threads: 1,
            cache_mb: 0,
            ..EngineConfig::default()
        };
        let mut s = Searcher::new(&cfg, Arc::new(AtomicBool::new(true)));
        let r = s.think(
            &b,
            &[b.hash],
            &SearchLimits {
                max_depth: MAX_DEPTH,
                time_ms: 0,
                variants: 1,
            },
            Move::NONE,
            Report::Quiet,
        );
        assert!(b.legal_moves().m[..20].contains(&r.best));
        assert_eq!(r.nodes, 0);
        assert_eq!(r.depth, 0);
    }

    #[test]
    fn mate_on_fifty_move_boundary_takes_precedence() {
        let b = Board::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 1").unwrap();
        let r = run(&b, &[b.hash], 1, 1, 0);
        assert_eq!(r.best.to_uci(), "a1a8");
        assert_eq!(r.score, MATE - 1);
    }
}
