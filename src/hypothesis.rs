//! Символьные гипотезы: короткие RPN-формулы над локальными метриками поля.
//! Только `testing`-гипотезы проверяются в тени (на игру не влияют),
//! `proven` входят в энергию поля. Вычисление формулы не выделяет память.

use crate::board::Board;
use crate::geometry::{DIST, KING, PAWN};
use crate::wave::{WaveField, MASS};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::RwLock;

pub const STACK: usize = 16;
pub const OPERANDS: [&str; 9] = [
    "WDir",
    "WLat",
    "KingDist",
    "PawnFlux",
    "CenterPot",
    "Support",
    "OwnMass",
    "EnemyMass",
    "Bound",
];
const OPERATORS: [&str; 8] = [
    "Add", "Sub", "Mul", "Div", "Min", "Max", "Exp", "Saturate",
];
const CONST: u8 = OPERANDS.len() as u8;
const OP: u8 = CONST + 1; // первый код оператора

/// Сантипешки на единицу «формула × вес».
const SCALE: f64 = 100.0;
pub const START_WEIGHT: f64 = 0.05;
pub const VERDICT_GAMES: u32 = 50;
const VERDICT_SAMPLES: u32 = 200;
const MIN_REDUCTION: f64 = 0.005;
const ANOMALY_CP: f64 = 150.0;
const MAX_TESTING: usize = 24;
pub const MAX_PROVEN: usize = 8;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Instr {
    code: u8,
    arg: f32,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Program {
    code: [Instr; STACK],
    len: u8,
}

impl Program {
    const EMPTY: Program = Program {
        code: [Instr { code: 0, arg: 0.0 }; STACK],
        len: 0,
    };

    /// Разбор `"WDir KingDist Mul Saturate"`. Некорректный стек отклоняется.
    pub fn parse(text: &str) -> Option<Program> {
        let mut p = Program::EMPTY;
        let mut depth = 0usize;
        for token in text.split_whitespace() {
            if p.len as usize == STACK {
                return None;
            }
            let ins = if let Some(i) = OPERANDS.iter().position(|&n| n == token) {
                Instr {
                    code: i as u8,
                    arg: 0.0,
                }
            } else if let Some(i) = OPERATORS.iter().position(|&n| n == token) {
                Instr {
                    code: OP + i as u8,
                    arg: 0.0,
                }
            } else {
                let v: f32 = token.parse().ok()?;
                if !v.is_finite() {
                    return None;
                }
                Instr {
                    code: CONST,
                    arg: v,
                }
            };
            let need = if ins.code < OP {
                0
            } else if ins.code - OP < 6 {
                2
            } else {
                1
            };
            if depth < need {
                return None;
            }
            depth = depth - need + 1;
            if depth > STACK {
                return None;
            }
            p.code[p.len as usize] = ins;
            p.len += 1;
        }
        (depth == 1).then_some(p)
    }

    #[inline]
    pub fn eval(&self, m: &[f64; 9]) -> f64 {
        let mut s = [0.0f64; STACK];
        let mut n = 0usize;
        // Программа проверена в `parse`, поэтому стек не выходит за границы.
        for i in &self.code[..self.len as usize] {
            if i.code < CONST {
                s[n] = m[i.code as usize];
                n += 1;
            } else if i.code == CONST {
                s[n] = i.arg as f64;
                n += 1;
            } else {
                let op = i.code - OP;
                let v = if op >= 6 {
                    let x = s[n - 1];
                    if op == 6 {
                        x.clamp(-8.0, 8.0).exp()
                    } else {
                        x / (x.abs() + 0.8)
                    }
                } else {
                    n -= 1;
                    let (a, b) = (s[n - 1], s[n]);
                    match op {
                        0 => a + b,
                        1 => a - b,
                        2 => a * b,
                        3 => {
                            if b.abs() < 1e-9 {
                                0.0
                            } else {
                                a / b
                            }
                        }
                        4 => a.min(b),
                        _ => a.max(b),
                    }
                };
                s[n - 1] = if v.is_finite() { v } else { 0.0 };
            }
        }
        if n == 1 && s[0].is_finite() {
            s[0]
        } else {
            0.0
        }
    }

    pub fn rpn(&self) -> String {
        self.code[..self.len as usize]
            .iter()
            .map(|i| match i.code {
                c if c < CONST => OPERANDS[c as usize].to_string(),
                CONST => i.arg.to_string(),
                c => OPERATORS[(c - OP) as usize].to_string(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Читаемая инфиксная запись.
    pub fn formula(&self) -> String {
        let mut s: Vec<String> = Vec::new();
        for token in self.rpn().split(' ') {
            let text = match token {
                "Exp" | "Saturate" => format!("{token}({})", s.pop().unwrap_or_default()),
                "Add" | "Sub" | "Mul" | "Div" | "Min" | "Max" => {
                    let b = s.pop().unwrap_or_default();
                    let a = s.pop().unwrap_or_default();
                    format!("{token}({a}, {b})")
                }
                _ => token.to_string(),
            };
            s.push(text);
        }
        s.pop().unwrap_or_default()
    }

    /// FNV-1a 64 по инструкциям.
    pub fn hash(&self) -> u64 {
        self.rpn().bytes().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        })
    }
}

/// Метрики занятых клеток и клеток под волнами для обеих сторон: f(свои) − f(чужие).
/// Порога по амплитуде нет: удар одного ферзя (0.2) или ладьи (0.35) тоже виден.
fn for_hot(b: &Board, w: &WaveField, mut f: impl FnMut(f64, &[f64; 9])) {
    let sat = |x: f32| (x / (x + 0.8)) as f64;
    for s in 0..64usize {
        let file = (s & 7) as f64 - 3.5;
        let rank = (s >> 3) as f64 - 3.5;
        let centre = 1.0 - (file.abs() + rank.abs()) / 7.0;
        for c in 0..2usize {
            let p = b.sq[s];
            if p == 0 && w.amp[c][s] == 0.0 && w.latent[c][s] == 0.0 {
                continue;
            }
            let own = p != 0 && (p > 0) == (c == 0);
            let mass = if p != 0 && p.abs() != KING {
                MASS[(p.abs() - 1) as usize] as f64 / 900.0
            } else {
                0.0
            };
            let bound = w.pin[s] != 0 || w.shield & (1u64 << s) != 0;
            let advance = if c == 0 { s >> 3 } else { 7 - (s >> 3) };
            let m = [
                sat(w.amp[c][s]) - sat(w.amp[1 - c][s]),
                sat(w.latent[c][s]) - sat(w.latent[1 - c][s]),
                1.0 - DIST[s][b.ksq[1 - c] as usize] as f64 / 7.0,
                if own && p.abs() == PAWN {
                    advance as f64 / 6.0
                } else {
                    0.0
                },
                centre * sat(w.amp[c][s]),
                if own && p.abs() != KING {
                    sat(w.amp[c][s])
                } else {
                    0.0
                },
                if own { mass } else { 0.0 },
                if own { 0.0 } else { mass },
                if own && bound { 1.0 } else { 0.0 },
            ];
            f(if c == 0 { 1.0 } else { -1.0 }, &m);
        }
    }
}

/// Значение формулы на позиции (с точки зрения белых).
pub fn feature(p: &Program, b: &Board, w: &WaveField) -> f64 {
    let mut sum = 0.0;
    for_hot(b, w, |sign, m| sum += sign * p.eval(m));
    (sum / 8.0).clamp(-4.0, 4.0)
}

// ------------------------------------------------- рабочий набор ядра

#[derive(Clone, Copy)]
struct Active {
    n: usize,
    items: [(Program, f32); MAX_PROVEN],
}

static ANY: AtomicBool = AtomicBool::new(false);
static ACTIVE: RwLock<Active> = RwLock::new(Active {
    n: 0,
    items: [(Program::EMPTY, 0.0); MAX_PROVEN],
});
/// Номер опубликованного набора: потоки перечитывают `ACTIVE` только при его смене.
static GENERATION: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static LOCAL: RefCell<(u64, Active)> = const {
        RefCell::new((0, Active {
            n: 0,
            items: [(Program::EMPTY, 0.0); MAX_PROVEN],
        }))
    };
}

/// Опубликовать `proven`-формулы. Вызывается только между расчётами.
/// Неизменившийся набор не сбрасывает кэш осевших позиций.
pub fn publish(store: &Store) {
    let mut a = ACTIVE.write().expect("hypotheses");
    let mut next = Active {
        n: store.proven.len().min(MAX_PROVEN),
        items: [(Program::EMPTY, 0.0); MAX_PROVEN],
    };
    for (slot, e) in next.items.iter_mut().zip(&store.proven) {
        *slot = (e.program, e.weight as f32);
    }
    if a.n == next.n && a.items == next.items {
        return;
    }
    *a = next;
    ANY.store(a.n > 0, Ordering::Release);
    GENERATION.fetch_add(1, Ordering::Release);
    crate::params::bump();
}

/// Вклад `proven`-гипотез в энергию, сотые пешки, ограничен ±150.
pub fn energy(b: &Board, w: &WaveField) -> f32 {
    if !ANY.load(Ordering::Acquire) {
        return 0.0;
    }
    LOCAL.with(|local| {
        let generation = GENERATION.load(Ordering::Acquire);
        if local.borrow().0 != generation {
            *local.borrow_mut() = (generation, *ACTIVE.read().expect("hypotheses"));
        }
        weighted(b, w, &local.borrow().1)
    })
}

fn weighted(b: &Board, w: &WaveField, a: &Active) -> f32 {
    let mut sums = [0.0f64; MAX_PROVEN];
    for_hot(b, w, |sign, m| {
        for (sum, (p, _)) in sums.iter_mut().zip(&a.items[..a.n]) {
            *sum += sign * p.eval(m);
        }
    });
    let mut total = 0.0;
    for (sum, (_, weight)) in sums.iter().zip(&a.items[..a.n]) {
        total += (sum / 8.0).clamp(-4.0, 4.0) * *weight as f64 * SCALE;
    }
    total.clamp(-150.0, 150.0) as f32
}

// ------------------------------------------------- статистика и вердикт

/// Достаточные статистики МНК. [0] — подбор веса, [1] — независимая проверка.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Stats {
    pub games: u32,
    pub samples: u32,
    pub rr: [f64; 2],
    pub rf: [f64; 2],
    pub ff: [f64; 2],
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.games += o.games;
        self.samples += o.samples;
        for i in 0..2 {
            self.rr[i] += o.rr[i];
            self.rf[i] += o.rf[i];
            self.ff[i] += o.ff[i];
        }
    }

    /// Вес по половине [0] и относительное снижение ошибки на половине [1].
    pub fn fit(&self) -> (f64, f64) {
        if self.ff[0] <= 0.0 || self.rr[1] <= 0.0 {
            return (0.0, 0.0);
        }
        let w = (self.rf[0] / (SCALE * self.ff[0])).clamp(-1.0, 1.0);
        let err = self.rr[1] - 2.0 * w * SCALE * self.rf[1] + w * w * SCALE * SCALE * self.ff[1];
        (w, (self.rr[1] - err) / self.rr[1])
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Entry {
    pub program: Program,
    pub weight: f64,
    pub stats: Stats,
}

#[derive(Clone, Default, PartialEq, Debug)]
pub struct Store {
    pub testing: Vec<Entry>,
    pub proven: Vec<Entry>,
    pub refuted_hashes: Vec<u64>,
    pub games: u64,
    pub nodes: u64,
    pub search_ms: u64,
}

/// Наблюдение партии: позиция, прогноз расчёта и статическая энергия (за белых).
#[derive(Clone, Copy)]
pub struct Sample {
    pub ply: u32,
    pub board: Board,
    pub forecast: i32,
    pub energy: i32,
}

fn material(b: &Board) -> f32 {
    b.sq.iter()
        .filter(|&&p| p != 0)
        .map(|&p| MASS[(p.abs() - 1) as usize] * p.signum() as f32)
        .sum()
}

impl Store {
    pub fn propose(&mut self, program: Program) -> bool {
        let h = program.hash();
        if self.testing.len() >= MAX_TESTING
            || self.refuted_hashes.contains(&h)
            || self
                .testing
                .iter()
                .chain(&self.proven)
                .any(|e| e.program.hash() == h)
        {
            return false;
        }
        self.testing.push(Entry {
            program,
            weight: START_WEIGHT,
            stats: Stats::default(),
        });
        true
    }

    /// Копия без статистики: то, что накапливает один воркер.
    pub fn delta(&self) -> Store {
        let mut d = self.clone();
        for e in &mut d.testing {
            e.stats = Stats::default();
        }
        (d.games, d.nodes, d.search_ms) = (0, 0, 0);
        d
    }

    /// Обработать законченную партию: проверка гипотез и запись одной аномалии.
    pub fn observe_game(&mut self, id: u64, trace: &[Sample]) {
        self.games += 1;
        let half = (id & 1) as usize;
        let mut pairs = Vec::new();
        for (i, a) in trace.iter().enumerate() {
            let Some(j) = (i + 1..trace.len()).find(|&j| trace[j].ply >= a.ply + 5) else {
                break;
            };
            if trace[j].ply > a.ply + 6 || a.forecast.abs() > 2000 || trace[j].energy.abs() > 3000 {
                continue;
            }
            let residual = ((trace[j].energy - a.forecast) as f64).clamp(-600.0, 600.0);
            // Грубый зевок в окне: такие данные не годятся для проверки.
            let blunder = trace[i..=j].iter().enumerate().any(|(k, x)| {
                trace[i + k..=j]
                    .iter()
                    .any(|y| y.ply == x.ply + 2 && (material(&y.board) - material(&x.board)).abs() >= 300.0)
            });
            pairs.push((i, residual, blunder));
        }
        let fields: Vec<WaveField> = pairs
            .iter()
            .map(|p| crate::wave::analyze(&trace[p.0].board).0)
            .collect();
        for e in &mut self.testing {
            let mut seen = false;
            for (&(i, r, blunder), w) in pairs.iter().zip(&fields) {
                if blunder {
                    continue;
                }
                let f = feature(&e.program, &trace[i].board, w);
                e.stats.samples += 1;
                e.stats.rr[half] += r * r;
                e.stats.rf[half] += r * f;
                e.stats.ff[half] += f * f;
                seen = true;
            }
            e.stats.games += seen as u32;
        }
        let worst = (0..pairs.len()).max_by(|&a, &b| pairs[a].1.abs().total_cmp(&pairs[b].1.abs()));
        if let Some(k) = worst.filter(|&k| pairs[k].1.abs() > ANOMALY_CP) {
            self.synthesize(&trace[pairs[k].0].board, &fields[k]);
        }
    }

    /// Новая формула из двух доминирующих метрик позиции перелома.
    fn synthesize(&mut self, b: &Board, w: &WaveField) {
        let mut signal = [0.0f64; OPERANDS.len()];
        for_hot(b, w, |sign, m| {
            for (sum, value) in signal.iter_mut().zip(m) {
                *sum += sign * value;
            }
        });
        let mut order: [usize; OPERANDS.len()] = std::array::from_fn(|i| i);
        order.sort_by(|&a, &b| signal[b].abs().total_cmp(&signal[a].abs()));
        let (mut x, mut y) = (order[0], order[1]);
        let start = (b.hash >> 17) as usize;
        for k in 0..6 {
            let op = OPERATORS[(start + k) % 6];
            // Одинаковый порядок операндов для коммутативных операций.
            if matches!(op, "Add" | "Mul" | "Min" | "Max") && x > y {
                std::mem::swap(&mut x, &mut y);
            }
            let text = format!("{} {} {op} Saturate", OPERANDS[x], OPERANDS[y]);
            if Program::parse(&text).is_some_and(|p| self.propose(p)) {
                break;
            }
        }
    }

    pub fn merge(&mut self, shard: &Store) {
        self.games += shard.games;
        self.nodes += shard.nodes;
        self.search_ms += shard.search_ms;
        for e in &shard.testing {
            let h = e.program.hash();
            if let Some(mine) = self.testing.iter_mut().find(|x| x.program.hash() == h) {
                mine.stats.add(&e.stats);
            } else if self.propose(e.program) {
                self.testing.last_mut().expect("proposed").stats = e.stats;
            }
        }
    }

    /// testing → proven / refuted.
    pub fn judge(&mut self) {
        let mut keep = Vec::new();
        for mut e in std::mem::take(&mut self.testing) {
            if e.stats.games < VERDICT_GAMES || e.stats.samples < VERDICT_SAMPLES {
                keep.push(e);
                continue;
            }
            let (w, reduction) = e.stats.fit();
            if reduction >= MIN_REDUCTION && w.abs() >= 0.01 {
                if self.proven.len() < MAX_PROVEN {
                    e.weight = w;
                    self.proven.push(e);
                } else {
                    keep.push(e);
                }
            } else {
                self.refuted_hashes.push(e.program.hash());
            }
        }
        self.testing = keep;
        self.refuted_hashes.sort_unstable();
        self.refuted_hashes.dedup();
    }

    // ------------------------------------------------- JSON

    pub fn to_json(&self) -> String {
        let pair = |a: [f64; 2]| format!("[{}, {}]", a[0], a[1]);
        let list = |entries: &[Entry]| {
            let rows: Vec<String> = entries
                .iter()
                .map(|e| {
                    format!(
                        "\n    {{\"formula\": \"{}\", \"rpn\": \"{}\", \"hash\": \"{:016x}\", \"weight\": {}, \"games\": {}, \"samples\": {}, \"rr\": {}, \"rf\": {}, \"ff\": {}}}",
                        e.program.formula(), e.program.rpn(), e.program.hash(), e.weight,
                        e.stats.games, e.stats.samples, pair(e.stats.rr), pair(e.stats.rf), pair(e.stats.ff)
                    )
                })
                .collect();
            rows.join(",")
        };
        let refuted: Vec<String> = self
            .refuted_hashes
            .iter()
            .map(|h| format!("\"{h:016x}\""))
            .collect();
        format!(
            "{{\n  \"games\": {},\n  \"nodes\": {},\n  \"search_ms\": {},\n  \"testing\": [{}],\n  \"proven\": [{}],\n  \"refuted_hashes\": [{}]\n}}\n",
            self.games, self.nodes, self.search_ms, list(&self.testing), list(&self.proven), refuted.join(", ")
        )
    }

    pub fn from_json(text: &str) -> Option<Store> {
        let mut pos = 0;
        let root = Json::parse(text.as_bytes(), &mut pos, 0)?;
        if text[pos..].trim() != "" {
            return None;
        }
        let entries = |key: &str| -> Option<Vec<Entry>> {
            root.get(key)?
                .list()?
                .iter()
                .map(|v| {
                    let pair = |k: &str| {
                        let a = v.get(k)?.list()?;
                        Some([a.first()?.num()?, a.get(1)?.num()?])
                    };
                    Some(Entry {
                        program: Program::parse(v.get("rpn")?.text()?)?,
                        weight: v.get("weight")?.num()?.clamp(-1.0, 1.0),
                        stats: Stats {
                            games: v.get("games")?.num()? as u32,
                            samples: v.get("samples")?.num()? as u32,
                            rr: pair("rr")?,
                            rf: pair("rf")?,
                            ff: pair("ff")?,
                        },
                    })
                })
                .collect()
        };
        Some(Store {
            testing: entries("testing")?,
            proven: entries("proven")?,
            refuted_hashes: root
                .get("refuted_hashes")?
                .list()?
                .iter()
                .map(|v| u64::from_str_radix(v.text()?, 16).ok())
                .collect::<Option<_>>()?,
            games: root.get("games")?.num()? as u64,
            nodes: root.get("nodes")?.num()? as u64,
            search_ms: root.get("search_ms")?.num()? as u64,
        })
    }

    /// Отсутствующий файл — пустой набор; повреждённый — ошибка (не перезаписываем).
    pub fn load(path: &str) -> Result<Store, String> {
        match std::fs::read_to_string(path) {
            Ok(t) => Store::from_json(&t).ok_or_else(|| format!("invalid hypotheses file {path}")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Store::default()),
            Err(e) => Err(format!("{path}: {e}")),
        }
    }

    /// Атомарная запись: временный файл и переименование.
    pub fn save(&self, path: &str) -> Result<(), String> {
        let tmp = format!("{path}.{}.tmp", std::process::id());
        std::fs::write(&tmp, self.to_json())
            .and_then(|_| std::fs::rename(&tmp, path))
            .map_err(|e| format!("{path}: {e}"))
    }
}

/// Минимальный разбор JSON (строки без экранирования, которого файл не содержит).
enum Json {
    Num(f64),
    Text(String),
    List(Vec<Json>),
    Map(Vec<(String, Json)>),
}

impl Json {
    fn parse(s: &[u8], i: &mut usize, depth: u8) -> Option<Json> {
        let space = |i: &mut usize| {
            while s.get(*i).is_some_and(|c| c.is_ascii_whitespace()) {
                *i += 1;
            }
        };
        if depth > 8 {
            return None;
        }
        space(i);
        match *s.get(*i)? {
            b'"' => {
                let start = *i + 1;
                let end = start + s[start..].iter().position(|&c| c == b'"')?;
                *i = end + 1;
                let t = std::str::from_utf8(&s[start..end]).ok()?;
                (!t.contains('\\')).then(|| Json::Text(t.to_string()))
            }
            open @ (b'[' | b'{') => {
                let close = if open == b'[' { b']' } else { b'}' };
                *i += 1;
                let (mut list, mut map) = (Vec::new(), Vec::new());
                loop {
                    space(i);
                    if *s.get(*i)? == close {
                        *i += 1;
                        break;
                    }
                    if open == b'[' {
                        list.push(Json::parse(s, i, depth + 1)?);
                    } else {
                        let Json::Text(k) = Json::parse(s, i, depth + 1)? else {
                            return None;
                        };
                        space(i);
                        if *s.get(*i)? != b':' {
                            return None;
                        }
                        *i += 1;
                        map.push((k, Json::parse(s, i, depth + 1)?));
                    }
                    space(i);
                    match *s.get(*i)? {
                        b',' => *i += 1,
                        c if c == close => {}
                        _ => return None,
                    }
                }
                Some(if open == b'[' {
                    Json::List(list)
                } else {
                    Json::Map(map)
                })
            }
            _ => {
                let start = *i;
                while s.get(*i).is_some_and(|c| b"+-.eE0123456789".contains(c)) {
                    *i += 1;
                }
                let v: f64 = std::str::from_utf8(&s[start..*i]).ok()?.parse().ok()?;
                v.is_finite().then_some(Json::Num(v))
            }
        }
    }
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Map(m) => m.iter().find(|x| x.0 == key).map(|x| &x.1),
            _ => None,
        }
    }
    fn num(&self) -> Option<f64> {
        match self {
            Json::Num(v) => Some(*v),
            _ => None,
        }
    }
    fn text(&self) -> Option<&str> {
        match self {
            Json::Text(v) => Some(v),
            _ => None,
        }
    }
    fn list(&self) -> Option<&[Json]> {
        match self {
            Json::List(v) => Some(v),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(t: &str) -> Program {
        Program::parse(t).unwrap()
    }

    #[test]
    fn rpn_stack_and_numeric_guards() {
        let m = [2.0, -3.0, 0.5, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(p("WDir WLat Sub 2 Mul").eval(&m), 10.0);
        assert_eq!(p("WDir PawnFlux Div").eval(&m), 0.0);
        assert!(p("1000 Exp").eval(&m).is_finite());
        assert!((p("WDir Saturate").eval(&m) - 2.0 / 2.8).abs() < 1e-12);
        assert_eq!(p("WDir").eval(&[f64::NAN; 9]), 0.0);
        for bad in ["", "Add", "WDir WLat", "NaN", "inf", "Foo"] {
            assert!(Program::parse(bad).is_none(), "{bad}");
        }
        assert!(Program::parse(&"1 ".repeat(17)).is_none());
        assert_eq!(p("WDir KingDist Mul").formula(), "Mul(WDir, KingDist)");
    }

    #[test]
    fn json_round_trip_and_rejection() {
        let mut s = Store::default();
        assert!(s.propose(p("WDir KingDist Mul Saturate")));
        s.testing[0].stats.rf = [-12.5, 3e-7];
        s.refuted_hashes.push(u64::MAX - 1);
        s.games = 3;
        assert_eq!(Store::from_json(&s.to_json()), Some(s));
        for bad in ["", "{", "{}", "[[[[[[[[[[[[", "{\"games\": NaN}"] {
            assert!(Store::from_json(bad).is_none());
        }
    }

    #[test]
    fn refuted_hashes_and_duplicates_are_not_retested() {
        let mut s = Store::default();
        let a = p("WDir Support Add Saturate");
        s.refuted_hashes.push(a.hash());
        assert!(!s.propose(a));
        let b = p("WDir Support Max Saturate");
        assert!(s.propose(b));
        assert!(!s.propose(b));
    }

    #[test]
    fn lifecycle_uses_a_separate_validation_half() {
        let mut s = Store::default();
        s.propose(p("WDir"));
        s.propose(p("WLat"));
        let stats = |rf: [f64; 2]| Stats {
            games: VERDICT_GAMES,
            samples: VERDICT_SAMPLES,
            rr: [1e6, 1e6],
            rf,
            ff: [100.0, 100.0],
        };
        s.testing[0].stats = stats([2000.0, 2000.0]); // эффект повторяется
        s.testing[1].stats = stats([2000.0, -2000.0]); // только на подборе
        let loser = s.testing[1].program.hash();
        s.judge();
        assert_eq!(s.proven.len(), 1);
        assert!((s.proven[0].weight - 0.2).abs() < 1e-9);
        assert_eq!(s.refuted_hashes, vec![loser]);
        assert!(s.testing.is_empty());
    }

    #[test]
    fn anomaly_is_recorded_and_shards_merge() {
        let board =
            Board::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3")
                .unwrap();
        let trace: Vec<Sample> = (0..8)
            .map(|ply| Sample {
                ply,
                board,
                forecast: 0,
                energy: 400,
            })
            .collect();
        let mut base = Store::default();
        let mut shard = base.delta();
        shard.observe_game(0, &trace);
        assert_eq!(shard.testing.len(), 1);
        assert_eq!(shard.testing[0].weight, START_WEIGHT);
        shard.observe_game(1, &trace);
        base.merge(&shard);
        base.merge(&shard);
        assert_eq!(base.games, 4);
        assert_eq!(
            base.testing[0].stats.samples,
            2 * shard.testing[0].stats.samples
        );
    }

    #[test]
    fn features_are_colour_antisymmetric() {
        let b =
            Board::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3")
                .unwrap();
        let m = b.mirrored();
        let (w, mw) = (crate::wave::analyze(&b).0, crate::wave::analyze(&m).0);
        for name in OPERANDS {
            assert!((feature(&p(name), &b, &w) + feature(&p(name), &m, &mw)).abs() < 1e-5);
        }
    }

    #[test]
    fn piece_operands_are_colour_antisymmetric_with_pins_and_shields() {
        // Связанный конь e2; конь d5, прикрывающий ферзя d7 от ладьи d1.
        for fen in [
            "4r2k/8/8/3n4/8/8/4N3/4K3 w - - 0 1",
            "7k/3q4/8/3n4/8/8/8/3RK3 w - - 0 1",
        ] {
            let b = Board::from_fen(fen).unwrap();
            let m = b.mirrored();
            let (w, mw) = (crate::wave::analyze(&b).0, crate::wave::analyze(&m).0);
            for name in ["OwnMass", "EnemyMass", "Bound"] {
                let value = feature(&p(name), &b, &w);
                assert!(value != 0.0, "{name} {fen}");
                assert!((value + feature(&p(name), &m, &mw)).abs() < 1e-5, "{name} {fen}");
            }
        }
    }

    #[test]
    fn a_lone_queen_attack_is_visible() {
        let b = Board::from_fen("7k/8/8/3n4/8/8/8/3Q2K1 w - - 0 1").unwrap();
        let w = crate::wave::analyze(&b).0;
        // Белые видят коня (320), чёрные — ферзя (900).
        let expected = (320.0 / 900.0 - 1.0) / 8.0;
        assert!((feature(&p("EnemyMass"), &b, &w) - expected).abs() < 1e-6);
    }
}
