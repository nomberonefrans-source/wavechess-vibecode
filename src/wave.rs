//! Волновая система движка.
//!
//! Каждая фигура — источник волны с «зарядом» (масса) и «амплитудой» излучения.
//! Волна распространяется по тем же векторам, что и ходы фигуры:
//!   * лучевая волна затухает с расстоянием (коэффициент DAMP),
//!   * первая фигура на пути поглощает прямую волну, но сквозь неё проходит слабая
//!     «рентгеновская» компонента: через свою дальнобойную фигуру (батарея) — XRAY_OWN,
//!     через чужую фигуру (связка, сквозной удар) — XRAY_ENEMY.
//! Суперпозиция всех волн даёт поле — полное знание о доске:
//!   charge — поле масс,
//!   amp[цвет][клетка] — давление волн каждого цвета,
//!   hits — число прямых ударов,
//!   mobility — охват пространства,
//!   геометрия источников — последовательный перенос массы на занятой клетке;
//!     каждый перенос открывает лучи и заново проверяет допустимость следующей волны,
//!   pin — фигура, которую чужая волна «прошила» насквозь до её короля (связка).
//! Позиция оценивается как энергия поля: кто «громче» звучит в важных зонах
//! (центр, окрестность королей), у того перевес. По знаку баланса видно, кто выигрывает.

use crate::board::{Board, Move, FLAG_EP};
use crate::geometry::*;
use crate::params::Ps;
use std::sync::OnceLock;

/// Масса (заряд) фигуры в сотых долях пешки.
pub const MASS: [f32; 6] = [100.0, 320.0, 330.0, 500.0, 900.0, 0.0];
/// Амплитуда излучения: чем дешевле фигура, тем «сильнее» её волна в размене.
const AMP: [f32; 6] = [1.0, 0.55, 0.55, 0.35, 0.20, 0.12];
/// Затухание луча с расстоянием.
const DAMP: [f32; 8] = [1.0, 0.93, 0.8649, 0.8044, 0.7481, 0.6957, 0.6470, 0.6017];

#[derive(Clone)]
pub struct WaveField {
    pub charge: [f32; 64],
    pub amp: [[f32; 64]; 2],
    /// Pressure behind a blocker is potential, never an immediate defence.
    pub latent: [[f32; 64]; 2],
    pub hits: [[u8; 64]; 2],
    pub mobility: [f32; 2],
    /// Геометрия источников. Снимок заменяет обрезанные стопки: батареи и связки
    /// пересчитываются только для клетки, на которой действительно идёт перенос.
    board: Board,
    /// Связка: 0 — нет; 1 — по вертикали, 2 — по горизонтали, 3 — по диагонали «/», 4 — по диагонали «\».
    pub pin: [u8; 64],
    /// Удары без учёта связок (связанная фигура всё равно «бьёт» поле рядом с королём).
    /// Additional sliding pressure exposed when the opposing king vacates its square.
    king_shadow: [[f32; 64]; 2],
    pub raw_hits: [[u8; 64]; 2],
    /// Фигуры, за которыми по лучу стоит более ценная цель.
    pub shield: u64,
}

/// Король как бьющая фигура: брать защищённую фигуру он не может, поэтому масса «бесконечная».
pub const KING_ATTACK_MASS: f32 = 20000.0;

struct Tables {
    centre: [f32; 64],
    zone: Vec<[f32; 64]>,
    /// Расстояние от центра доски (0.7 в центре, 4.95 в углу).
    cdist: [f32; 64],
    inverse_mass: [f32; 5],
    support_mass: [f32; 5],
    transport_decay: [f32; 8],
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        let mut centre = [0f32; 64];
        let mut cdist = [0f32; 64];
        let mut zone = vec![[0f32; 64]; 64];
        for s in 0..64usize {
            let dx = (s & 7) as f32 - 3.5;
            let dy = (s >> 3) as f32 - 3.5;
            // гауссов «колокол» с центром в середине доски
            centre[s] = (-(dx * dx + dy * dy) / 12.0).exp();
            cdist[s] = (dx * dx + dy * dy).sqrt();
        }
        for k in 0..64usize {
            for s in 0..64usize {
                let dx = (k & 7) as f32 - (s & 7) as f32;
                let dy = (k >> 3) as f32 - (s >> 3) as f32;
                // гауссова окрестность вокруг клетки короля
                zone[k][s] = (-(dx * dx + dy * dy) / 4.0).exp();
            }
        }
        Tables {
            centre,
            zone,
            cdist,
            inverse_mass: std::array::from_fn(|i| (100.0 / MASS[i]).sqrt()),
            support_mass: std::array::from_fn(|i| (1.0 + MASS[i] / 100.0).ln()),
            transport_decay: std::array::from_fn(|i| 0.55f32.powi(i as i32)),
        }
    })
}

#[inline(always)]
fn sat(x: f32) -> f32 {
    x / (x + 0.8)
}

#[inline(always)]
fn line_id(df: i8, dr: i8) -> u8 {
    if df == 0 {
        1
    } else if dr == 0 {
        2
    } else if df == dr {
        3
    } else {
        4
    }
}

/// Находит связанные фигуры: луч от короля проходит через свою фигуру и упирается
/// в чужую дальнобойную волну подходящего типа.
fn find_pins(b: &Board, pin: &mut [u8; 64]) {
    for c in 0..2usize {
        let own: i8 = if c == 0 { 1 } else { -1 };
        let ks = b.ksq[c] as usize;
        let kf = file_of(ks);
        let kr = rank_of(ks);
        for &(df, dr) in KING_STEPS.iter() {
            let diag = df != 0 && dr != 0;
            let mut nf = kf + df;
            let mut nr = kr + dr;
            let mut first: i32 = -1;
            while inside(nf, nr) {
                let s = sq_of(nf, nr);
                let q = b.sq[s];
                if q != 0 {
                    if first < 0 {
                        if q.signum() == own {
                            first = s as i32;
                        } else {
                            break;
                        }
                    } else {
                        if q.signum() == -own {
                            let t = q.abs();
                            if t == QUEEN || (diag && t == BISHOP) || (!diag && t == ROOK) {
                                pin[first as usize] = line_id(df, dr);
                            }
                        }
                        break;
                    }
                }
                nf += df;
                nr += dr;
            }
        }
    }
}


impl WaveField {
    #[cfg(test)]
    pub fn compute(b: &Board) -> WaveField {
        Self::compute_with(b, &Ps::load())
    }

    pub fn compute_with(b: &Board, ps: &Ps) -> WaveField {
        Self::compute_impl(b, ps, true)
    }

    fn compute_impl(b: &Board, ps: &Ps, _optimized: bool) -> WaveField {
        let mut w = WaveField {
            charge: [0.0; 64],
            amp: [[0.0; 64]; 2],
            latent: [[0.0; 64]; 2],
            hits: [[0; 64]; 2],
            mobility: [0.0; 2],
            board: *b,
            pin: [0; 64],
            king_shadow: [[0.0; 64]; 2],
            raw_hits: [[0; 64]; 2],
            shield: 0,
        };
        find_pins(b, &mut w.pin);
        #[cfg(feature = "delta")]
        if _optimized {
            delta_emit(b, ps, &mut w);
            return w;
        }
        #[cfg(feature = "graph")]
        if _optimized {
            graph_emit(b, ps, &mut w);
            return w;
        }
        for s in 0..64usize { let pin = w.pin[s]; emit_source(b, ps, &mut w, s, pin); }

        w
    }
}



#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
enum WaveKind { amp, latent, hits, raw_hits, king_shadow, mobility }
trait WaveSink {
    fn add(&mut self, c: usize, s: usize, kind: WaveKind, value: f32);
    fn charge(&mut self, s: usize, value: f32);
    fn shield(&mut self, s: usize);
}
impl WaveSink for WaveField {
    #[inline(always)]
    fn add(&mut self, c: usize, s: usize, kind: WaveKind, value: f32) {
        match kind {
            WaveKind::amp => self.amp[c][s] += value,
            WaveKind::latent => self.latent[c][s] += value,
            WaveKind::hits => self.hits[c][s] += value as u8,
            WaveKind::raw_hits => self.raw_hits[c][s] += value as u8,
            WaveKind::king_shadow => self.king_shadow[c][s] += value,
            WaveKind::mobility => self.mobility[c] += value,
        }
    }
    fn charge(&mut self, s: usize, value: f32) { self.charge[s] = value; }
    fn shield(&mut self, s: usize) { self.shield |= 1u64 << s; }
}
#[cfg(any(feature = "delta", feature = "graph"))]
#[derive(Clone, Copy)]
enum Event { Add(u8,u8,WaveKind,f32), Charge(u8,f32), Shield(u8) }
#[cfg(any(feature = "delta", feature = "graph"))]
impl WaveSink for Vec<Event> {
    fn add(&mut self,c:usize,s:usize,k:WaveKind,v:f32) { self.push(Event::Add(c as u8,s as u8,k,v)); }
    fn charge(&mut self,s:usize,v:f32) { self.push(Event::Charge(s as u8,v)); }
    fn shield(&mut self,s:usize) { self.push(Event::Shield(s as u8)); }
}
#[cfg(feature = "delta")]
struct DeltaState { sq:[i8;64], pin:[u8;64], params:(u32,u32), events:[Vec<Event>;64], valid:bool }
#[cfg(feature = "delta")]
thread_local! { static DELTA: std::cell::RefCell<DeltaState> = std::cell::RefCell::new(DeltaState { sq:[0;64],pin:[0;64],params:(0,0),events:std::array::from_fn(|_|Vec::new()),valid:false }); }
#[cfg(any(feature = "delta", feature = "graph"))]
fn build_dependencies(s:usize,p:i8)->u64 {
    let mut mask=1u64<<s;
    match p.abs() {
        KNIGHT => for path in &JUMPS[s] { if let Some(&to)=path.squares().first(){mask|=1u64<<to;} },
        BISHOP|ROOK|QUEEN => for (dir,path) in RAYS[s].iter().enumerate() {
            if p.abs()==QUEEN || (p.abs()==BISHOP && dir%2==1) || (p.abs()==ROOK && dir%2==0) {
                for &to in path.squares(){mask|=1u64<<to;}
            }
        },
        _=>{}
    }
    mask
}
#[cfg(any(feature = "delta", feature = "graph"))]
fn dependencies(s:usize,p:i8)->u64 {
    static MASKS: OnceLock<[[u64;64];7]> = OnceLock::new();
    MASKS.get_or_init(|| std::array::from_fn(|p| std::array::from_fn(|s| build_dependencies(s,p as i8))))[p.abs() as usize][s]
}
#[cfg(feature = "delta")]
fn delta_emit(b:&Board,ps:&Ps,w:&mut WaveField) {
    DELTA.with(|cell| {
        let mut d=cell.borrow_mut();
        let params=(ps.xray_own.to_bits(),ps.xray_enemy.to_bits());
        let mut changed=0u64;
        for s in 0..64 { if d.sq[s]!=b.sq[s] {changed|=1u64<<s;} }
        let reset=!d.valid || d.params!=params;
        for s in 0..64 {
            if reset || d.pin[s]!=w.pin[s] || changed & dependencies(s,b.sq[s]) != 0 {
                d.events[s].clear();
                emit_source(b,ps,&mut d.events[s],s,w.pin[s]);
            }
            for &event in &d.events[s] {
                match event {
                    Event::Add(c,t,k,v)=>w.add(c as usize,t as usize,k,v),
                    Event::Charge(t,v)=>w.charge(t as usize,v),
                    Event::Shield(t)=>w.shield(t as usize),
                }
            }
        }
        d.sq=b.sq; d.pin=w.pin; d.params=params; d.valid=true;
    });
}


#[cfg(feature = "graph")]
#[derive(PartialEq, Eq)]
struct SourceKey { piece:i8, pin:u8, params:(u32,u32), occupancy:[u64;4] }
#[cfg(feature = "graph")]
struct GraphEntry { key:SourceKey, events:Vec<Event> }
#[cfg(feature = "graph")]
thread_local! {
    static SOURCE_GRAPH: std::cell::RefCell<[Vec<GraphEntry>;64]> =
        std::cell::RefCell::new(std::array::from_fn(|_|Vec::new()));
}
#[cfg(feature = "graph")]
fn graph_emit(b:&Board,ps:&Ps,w:&mut WaveField) {
    SOURCE_GRAPH.with(|cell| {
        let mut graph=cell.borrow_mut();
        for s in 0..64 {
            let piece=b.sq[s];
            if piece==0 {continue;}
            let mut mask=dependencies(s,piece) & !(1u64 << s);
            let mut occupancy=[0u64;4];
            while mask!=0 {
                let t=mask.trailing_zeros() as usize;
                mask &= mask-1;
                occupancy[t / 16] |= ((b.sq[t] + 6) as u64) << ((t % 16) * 4);
            }
            let key=SourceKey {piece,pin:w.pin[s],params:(ps.xray_own.to_bits(),ps.xray_enemy.to_bits()),occupancy};
            let entries=&mut graph[s];
            let idx=if let Some(i)=entries.iter().position(|e|e.key==key) {i} else {
                let mut events=if entries.len()==4 { entries.swap_remove(0).events } else { Vec::new() };
                events.clear();
                emit_source(b,ps,&mut events,s,w.pin[s]);
                entries.push(GraphEntry{key,events});
                entries.len()-1
            };
            for &event in &entries[idx].events {
                match event {
                    Event::Add(c,t,k,v)=>w.add(c as usize,t as usize,k,v),
                    Event::Charge(t,v)=>w.charge(t as usize,v),
                    Event::Shield(t)=>w.shield(t as usize),
                }
            }
        }
    });
}

fn emit_source(b: &Board, ps: &Ps, w: &mut impl WaveSink, s: usize, pn: u8) {
            let p = b.sq[s];
            if p == 0 {
                return;
            }
            let c: usize = if p > 0 { 0 } else { 1 };
            let sg = p.signum();
            let t = p.abs();
            let ti = (t - 1) as usize;
            w.charge(s, sg as f32 * MASS[ti]);
            let a = AMP[ti];
            let f = file_of(s);
            let r = rank_of(s);

            if t == PAWN {
                let nr = r + sg;
                for df in [-1i8, 1i8] {
                    let nf = f + df;
                    if inside(nf, nr) {
                        let to = sq_of(nf, nr);
                        w.add(c, to, WaveKind::raw_hits, (1) as f32);
                        if pn == 0 || line_id(df, sg) == pn {
                            w.add(c, to, WaveKind::amp, (a) as f32);
                            w.add(c, to, WaveKind::hits, (1) as f32);
                        }
                    }
                }
            } else if t == KNIGHT || t == KING {
                let table = if t == KNIGHT { &JUMPS[s] } else { &RAYS[s] };
                for path in table {
                    // для короля берётся только первая клетка луча
                    let Some(&first) = path.squares().first() else {
                        continue;
                    };
                    let to = first as usize;
                    w.add(c, to, WaveKind::raw_hits, (1) as f32);
                    if t == KNIGHT && pn != 0 {
                        continue; // связанный конь не излучает
                    }
                    w.add(c, to, WaveKind::amp, (a) as f32);
                    w.add(c, to, WaveKind::hits, (1) as f32);
                    if t == KNIGHT && b.sq[to].signum() != sg {
                        w.add(c, 0, WaveKind::mobility, 4.0);
                    }
                }
            } else {
                let mw: f32 = match t {
                    BISHOP => 4.0,
                    ROOK => 2.5,
                    _ => 1.0,
                };
                let dirs: &[usize] = match t {
                    BISHOP => &[1, 3, 5, 7],
                    ROOK => &[0, 2, 4, 6],
                    _ => &[0, 1, 2, 3, 4, 5, 6, 7],
                };
                for &dir in dirs {
                    let (df, dr) = KING_STEPS[dir];
                    let allowed = pn == 0 || line_id(df, dr) == pn;
                    let mut atten = 1.0f32;
                    let mut direct = true;
                    let mut first_enemy: Option<usize> = None;
                    let ray = RAYS[s][dir].squares();
                    for (d, &sq) in ray.iter().enumerate() {
                        let to = sq as usize;
                        let q = b.sq[to];
                        if allowed {
                            if direct {
                                w.add(c, to, WaveKind::amp, (a * DAMP[d]) as f32);
                                w.add(c, to, WaveKind::hits, (1) as f32);
                                if q.signum() != sg {
                                    w.add(c, 0, WaveKind::mobility, mw);
                                }
                            } else {
                                w.add(c, to, WaveKind::latent, (a * atten * DAMP[d]) as f32);
                            }
                        }
                        if direct {
                            w.add(c, to, WaveKind::raw_hits, (1) as f32);
                        }
                        if direct && q == -sg * KING {
                            for (k, &behind) in ray.iter().enumerate().skip(d + 1) {
                                let shadow = behind as usize;
                                w.add(c, shadow, WaveKind::king_shadow, (a * DAMP[k.min(7)]) as f32);
                                if b.sq[shadow] != 0 {
                                    break;
                                }
                            }
                        }
                        if q != 0 {
                            direct = false;
                            if q.signum() == sg {
                                first_enemy = None;
                                let qt = q.abs();
                                if qt == BISHOP || qt == ROOK || qt == QUEEN {
                                    atten *= ps.xray_own;
                                } else {
                                    break;
                                }
                            } else {
                                // фигура, прикрывающая более ценную
                                if let Some(front) = first_enemy {
                                    let behind = (q.abs() - 1) as usize;
                                    let ahead = (b.sq[front].abs() - 1) as usize;
                                    if allowed && (q.abs() == KING || MASS[behind] > MASS[ahead]) {
                                        w.shield(front);
                                    }
                                }
                                first_enemy = if atten == 1.0 || first_enemy.is_none() {
                                    Some(to)
                                } else {
                                    None
                                };
                                atten *= ps.xray_enemy;
                            }
                        }
                    }
                }
            }
}

/// Один допустимый перенос источника на клетку столкновения. Масса короля
/// нужна лишь для порядка источников; короля никогда нельзя разменивать.
#[derive(Clone, Copy)]
struct Transfer {
    board: Board,
    mass: f32,
    promotion: f32,
}

fn transfer(b: &Board, from: usize, to: usize, side: i8) -> Transfer {
    let mut next = *b;
    let p = next.sq[from];
    let promoted = p.abs() == PAWN && (rank_of(to) == 0 || rank_of(to) == 7);
    next.sq[from] = 0;
    next.sq[to] = if promoted { side * QUEEN } else { p };
    if p.abs() == KING {
        next.ksq[if side > 0 { 0 } else { 1 }] = to as u8;
    }
    next.side = -side;
    next.ep = -1;
    Transfer {
        board: next,
        mass: if p.abs() == KING {
            KING_ATTACK_MASS
        } else {
            MASS[(next.sq[to].abs() - 1) as usize]
        },
        promotion: if promoted { MASS[4] - MASS[0] } else { 0.0 },
    }
}

/// Наиболее лёгкая допустимая волна, непосредственно достигающая клетки.
/// Заново читаем восемь лучей после каждого переноса: задняя ладья не может
/// вступить раньше передней, а открывшаяся связка исключает ложного защитника.
fn incident(b: &Board, to: usize, side: i8) -> Option<Transfer> {
    let f = file_of(to);
    let r = rank_of(to);
    let mut sources = [0u8; 32];
    let mut count = 0usize;
    for df in [-1, 1] {
        let (nf, nr) = (f + df, r - side);
        if inside(nf, nr) && b.sq[sq_of(nf, nr)] == side * PAWN {
            sources[count] = sq_of(nf, nr) as u8;
            count += 1;
        }
    }
    for (table, kind) in [(&JUMPS[to], KNIGHT), (&RAYS[to], KING)] {
        for path in table {
            if let Some(&from) = path.squares().first() {
                if b.sq[from as usize] == side * kind {
                    sources[count] = from;
                    count += 1;
                }
            }
        }
    }
    for (dir, path) in RAYS[to].iter().enumerate() {
        let diagonal = dir & 1 == 1;
        for &from in path.squares() {
            let p = b.sq[from as usize];
            if p != 0 {
                if p.signum() == side
                    && (p.abs() == QUEEN
                        || (diagonal && p.abs() == BISHOP)
                        || (!diagonal && p.abs() == ROOK))
                {
                    sources[count] = from;
                    count += 1;
                }
                break;
            }
        }
    }
    let own = if side > 0 { 0 } else { 1 };
    let order = |from: u8| {
        let p = b.sq[from as usize].abs();
        let mass = if p == KING {
            KING_ATTACK_MASS
        } else {
            MASS[(p - 1) as usize]
        };
        // Одинаковый порядок при зеркальном отражении с заменой цветов.
        (mass as u16, if side > 0 { from } else { from ^ 56 })
    };
    if count == 0 { return None; }
    if count == 1 {
        let t = transfer(b, sources[0] as usize, to, side);
        return (!t.board.attacked(t.board.ksq[own] as usize, -side)).then_some(t);
    }
    let mut keys = [(0u16, 0u8); 32];
    for i in 0..count { keys[i] = order(sources[i]); }
    for i in 0..count {
        let mut lightest = i;
        for j in (i + 1)..count {
            if keys[j] < keys[lightest] {
                lightest = j;
            }
        }
        sources.swap(i, lightest);
        keys.swap(i, lightest);
        let t = transfer(b, sources[i] as usize, to, side);
        if !t.board.attacked(t.board.ksq[own] as usize, -side) {
            return Some(t);
        }
    }
    None
}

/// Последовательный локальный поток массы: сторона принимает захват, когда
/// его ближайшая компенсация неотрицательна. Компенсация — масса цели минус
/// масса источника, если есть ответ, плюс масса отвечающего при наличии своего
/// следующего источника. Это локальное приближение: не оптимизация дерева,
/// не обратная свёртка и не гарантия исхода сложной комбинации.
fn flow(
    b: Board,
    to: usize,
    mut target: f32,
    mut side: i8,
    initiator: i8,
    mut balance: f32,
) -> f32 {
    let mut next_wave = incident(&b, to, side);
    #[cfg(feature = "lazy")]
    if next_wave.is_none() { return balance.max(0.0); }
    // A look-ahead already computed on the exact same board can be reused
    // on the following iteration, including a known absence of attackers.
    let mut cached_response: Option<Option<Transfer>> = None;
    // Каждый перенос убирает одну фигуру; даже некорректный плотный FEN ограничен 64 клетками.
    for _ in 0..64 {
        let Some(t) = next_wave else { break };
        let reward = target + t.promotion;
        // A legal king capture cannot be followed by a legal capture of
        // that king. Its transfer has already checked destination safety.
        #[cfg(feature = "lazy")]
        if t.mass == KING_ATTACK_MASS {
            balance += if side == initiator { reward } else { -reward };
            break;
        }
        let response = cached_response.take().unwrap_or_else(|| incident(&t.board, to, -side));
        if let Some(answer) = response {
            if t.mass > reward {
                let lookahead = incident(&answer.board, to, side);
                let refund = if lookahead.is_some() { answer.mass } else { 0.0 };
                cached_response = Some(lookahead);
                if reward - t.mass + refund < 0.0 {
                    break;
                }
            }
        }
        balance += if side == initiator { reward } else { -reward };
        target = t.mass;
        next_wave = response;
        side = -side;
    }
    balance.max(0.0)
}

/// Ожидаемый положительный поток массы от захвата цели. Проверяются реальные
/// источники, безопасность короля, открывающиеся лучи и превращения пешек.
/// Отказ от невыгодного переноса — локальное правило, без обратной минимаксной свёртки.
pub fn exchange(w: &WaveField, att: usize, def: usize, s: usize, m: f32) -> f32 {
    debug_assert_eq!(att + def, 1);
    if w.hits[att][s] == 0 {
        return 0.0;
    }
    let side = if att == 0 { 1 } else { -1 };
    flow(w.board, s, m, side, side, 0.0)
}

/// Material flow available to the side to move on an occupied enemy square.
pub(crate) fn capture_flow_on(b: &Board, square: usize) -> f32 {
    let victim = b.sq[square];
    if victim.signum() != -b.side || victim.abs() == KING {
        return 0.0;
    }
    flow(
        *b,
        square,
        MASS[(victim.abs() - 1) as usize],
        b.side,
        b.side,
        0.0,
    )
}

/// Поток для допустимого взятия или превращения, включая тихое превращение.
/// Учитывает снятие пешки при взятии на проходе и фактическую новую массу.
/// Вызывающий передаёт только ход из Board::legal_moves().
#[cfg(test)]
pub fn exchange_capture(b: &Board, mv: Move) -> f32 {
    if b.sq[mv.to as usize] == 0 && mv.flag != FLAG_EP && mv.promo == 0 {
        return 0.0;
    }
    exchange_after_capture(b, mv, b.make(mv))
}

/// The caller already constructed the legal child for this capture or promotion.
pub(crate) fn exchange_after_capture(b: &Board, mv: Move, next: Board) -> f32 {
    let victim = if mv.flag == FLAG_EP {
        (mv.to as i16 - 8 * b.side as i16) as usize
    } else {
        mv.to as usize
    };
    let p = b.sq[victim].abs();
    if (p == 0 && mv.promo == 0) || p == KING {
        return 0.0;
    }
    let placed = next.sq[mv.to as usize].abs();
    let target = if placed == KING {
        KING_ATTACK_MASS
    } else {
        MASS[(placed - 1) as usize]
    };
    let promotion = if mv.promo != 0 {
        MASS[(mv.promo - 1) as usize] - MASS[0]
    } else {
        0.0
    };
    flow(
        next,
        mv.to as usize,
        target,
        -b.side,
        b.side,
        if p == 0 {
            promotion
        } else {
            MASS[(p - 1) as usize] + promotion
        },
    )
}

/// Разложение энергии поля по составляющим (в сотых долях пешки, с точки зрения белых).
#[derive(Clone, Copy, Default, Debug)]
pub struct Energy {
    pub mass: f32,
    pub control: f32,
    pub king: f32,
    pub placement: f32,
    pub structure: f32,
    pub mobility: f32,
    pub spectral: f32,
    pub resonance: f32,
    pub total: f32,
}

#[inline(always)]
fn cheb(a: usize, b: usize) -> i32 {
    DIST[a][b] as i32
}

/// Нелинейная интерференция: две и более прямых волны сходятся на чужой фигуре
/// или у чужого короля. Защита гасит резонанс. На фигуре он масштабируется долей
/// её массы, которую реально даёт размен: навал без выгоды ничего не получает.
/// Связка уже учтена в `placement`, здесь удваивает только заслон.
fn resonance(b: &Board, w: &WaveField, flows: &mut Option<&mut [f32; 64]>) -> f32 {
    let mut total = 0.0;
    for c in 0..2usize {
        let sign = if c == 0 { 1.0 } else { -1.0 };
        let waves = |s: usize| {
            (w.hits[c][s] - 1).min(3) as f32 / (1.0 + w.hits[1 - c][s] as f32)
        };
        for s in 0..64usize {
            let p = b.sq[s];
            if p == 0 || p.abs() == KING || (p > 0) == (c == 0) || w.hits[c][s] < 2 {
                continue;
            }
            let mass = MASS[(p.abs() - 1) as usize];
            let gain = exchange(w, c, 1 - c, s, mass);
            if let Some(cache) = flows.as_deref_mut() { cache[s] = gain; }
            let flux = (gain / mass).min(1.0);
            let bound = w.shield & (1u64 << s) != 0;
            let target = (mass / 100.0).sqrt() * if bound { 2.0 } else { 1.0 };
            total += sign * waves(s) * target * flux;
        }
        let king = b.ksq[1 - c] as usize;
        let (kf, kr) = (file_of(king), rank_of(king));
        for &(df, dr) in KING_STEPS.iter() {
            if !inside(kf + df, kr + dr) {
                continue;
            }
            let s = sq_of(kf + df, kr + dr);
            if b.sq[s] == 0 && w.hits[c][s] >= 2 {
                total += sign * waves(s) * 0.5;
            }
        }
    }
    total
}

/// Область короля: сколько клеток он может достичь по полю, не входя под удар волн соперника
/// (заливка от клетки короля). Чем она меньше, тем ближе мат.
fn king_region(b: &Board, w: &WaveField, k: usize, loser: usize) -> i32 {
    let winner = 1 - loser;
    let own: i8 = if loser == 0 { 1 } else { -1 };
    let mut seen = [false; 64];
    let mut stack = [0u8; 64];
    let mut sp = 1usize;
    stack[0] = k as u8;
    seen[k] = true;
    let mut n = 0i32;
    while sp > 0 {
        sp -= 1;
        let s = stack[sp] as usize;
        n += 1;
        let f = file_of(s);
        let r = rank_of(s);
        for &(df, dr) in KING_STEPS.iter() {
            let nf = f + df;
            let nr = r + dr;
            if !inside(nf, nr) {
                continue;
            }
            let to = sq_of(nf, nr);
            if seen[to]
                || b.sq[to].signum() == own
                || (w.raw_hits[winner][to] > 0 || w.king_shadow[winner][to] > 0.0)
            {
                continue;
            }
            seen[to] = true;
            stack[sp] = to as u8;
            sp += 1;
        }
    }
    n
}

pub fn analyze(b: &Board) -> (WaveField, Energy) {
    analyze_with(b, &Ps::load())
}

pub fn analyze_with(b: &Board, ps: &Ps) -> (WaveField, Energy) {
    analyze_impl(b, ps, None)
}

pub(crate) fn analyze_with_flows(b: &Board, ps: &Ps, flows: &mut [f32; 64]) -> (WaveField, Energy) {
    flows.fill(f32::NAN);
    analyze_impl(b, ps, Some(flows))
}

fn analyze_impl(b: &Board, ps: &Ps, mut flows: Option<&mut [f32; 64]>) -> (WaveField, Energy) {
    let w = WaveField::compute_with(b, ps);
    let t = tables();
    let mut e = Energy::default();

    let mut npm = 0.0f32;
    let mut mat = [0.0f32; 2];
    for s in 0..64usize {
        let p = b.sq[s].abs();
        if p >= PAWN && p <= QUEEN {
            let m = MASS[(p - 1) as usize];
            mat[if b.sq[s] > 0 { 0 } else { 1 }] += m;
            if p >= KNIGHT {
                npm += m;
            }
        }
    }
    let phase = (npm / 6400.0).min(1.0);

    let wk = b.ksq[0] as usize;
    let bk = b.ksq[1] as usize;

    let mut direct_control = [0.0; 64];
    // 1) масса + контроль пространства + давление вокруг королей
    for s in 0..64usize {
        e.mass += w.charge[s];
        let diff =
            sat(w.amp[0][s] + 0.2 * w.latent[0][s]) - sat(w.amp[1][s] + 0.2 * w.latent[1][s]);
        e.control += ps.k_control * (0.4 + t.centre[s]) * diff;
        // Свои волны около собственного короля не создают атакующую энергию:
        // они лишь ослабляют входящий поток. Это не позволяет безопасному на
        // вид центру притягивать короля за счёт собственных активных фигур.
        let white = sat(w.amp[0][s]);
        let black = sat(w.amp[1][s]);
        direct_control[s] = white - black;
        e.king += ps.k_king
            * (white / (1.0 + black) * t.zone[bk][s] - black / (1.0 + white) * t.zone[wk][s]);
    }

    // 1б) «окно побега» короля: волна противника у короля и свободные клетки вокруг него
    let mut freec = [8i32; 2];
    for c in 0..2usize {
        let ks = b.ksq[c] as usize;
        let en = 1 - c;
        let kf = file_of(ks);
        let kr = rank_of(ks);
        let own: i8 = if c == 0 { 1 } else { -1 };
        let mut expo = sat(w.amp[en][ks]);
        let mut free = 0i32;
        for &(df, dr) in KING_STEPS.iter() {
            let nf = kf + df;
            let nr = kr + dr;
            if !inside(nf, nr) {
                continue;
            }
            let to = sq_of(nf, nr);
            expo += sat(w.amp[en][to] + w.king_shadow[en][to]);
            if b.sq[to].signum() != own && w.raw_hits[en][to] == 0 && w.king_shadow[en][to] == 0.0 {
                free += 1;
            }
        }
        freec[c] = free;
        let boxed = (4 - free.min(4)) as f32 / 4.0; // 0 — король свободен, 1 — зажат
        let pen = ps.k_flight * expo * boxed * (0.25 + 0.75 * phase);
        // штраф стороне c = плюс противнику
        e.king += if c == 0 { -pen } else { pen };
    }

    // 2) Потенциал источников: один закон для всех фигур. Поддержка другими
    // источниками насыщается; тяжёлый источник требует больше опоры поля.
    // Нет бонусов за тип, пару фигур, открытую вертикаль или номер горизонтали.
    for s in 0..64 {
        let p = b.sq[s];
        if p == 0 {
            continue;
        }
        let c = if p > 0 { 0 } else { 1 };
        let sign = p.signum() as f32;
        if p.abs() == KING {
            e.placement +=
                sign * t.centre[s] * (ps.king_activity * (1.0 - phase) - ps.king_shelter * phase);
            continue;
        }
        let support = sat(w.amp[c][s]);
        e.placement += sign
            * (ps.relief * t.inverse_mass[(p.abs() - 1) as usize] * t.centre[s]
                + ps.cohesion * t.support_mass[(p.abs() - 1) as usize] * support);
        if w.pin[s] != 0 {
            e.placement -= sign * ps.k_pin;
        }
        if p.abs() != PAWN {
            continue;
        }

        // 3) Направленный перенос пешечного заряда к границе превращения.
        // Преграда поглощает поток, давление соперника уменьшает пропускание.
        // Задвоенность, изоляция и «проходная» не распознаются отдельными правилами.
        let step = p.signum();
        let distance = if p > 0 { 7 - rank_of(s) } else { rank_of(s) };
        if distance <= 0 {
            continue;
        }
        let f = file_of(s);
        let mut r = rank_of(s) + step;
        let mut transmission = 1.0f32;
        while inside(f, r) {
            let to = sq_of(f, r);
            if b.sq[to] != 0 {
                transmission = 0.0;
                break;
            }
            let own = w.amp[c][to];
            let enemy = w.amp[1 - c][to];
            transmission *= (0.8 + own) / (0.8 + own + enemy);
            r += step;
        }
        let boundary = sq_of(f, if p > 0 { 7 } else { 0 });
        let intercept = (distance as i32 - cheb(b.ksq[1 - c] as usize, boundary)).max(0) as f32;
        let escort = 1.0 / (1.0 + cheb(b.ksq[c] as usize, s) as f32);
        let arrival = transmission / (1.0 + intercept * (1.0 - escort));
        e.structure += sign
            * ps.transport
            * (MASS[4] - MASS[0])
            * t.transport_decay[distance as usize]
            * arrival;
    }

    // 4) эндшпиль: сильнейший гонит короля слабейшего к краю и подтягивает своего
    let lead = mat[0] - mat[1];
    if lead.abs() > 250.0 && mat[0].min(mat[1]) < 700.0 {
        let sign = if lead > 0.0 { 1.0f32 } else { -1.0f32 };
        let (wi, li) = if lead > 0.0 {
            (0usize, 1usize)
        } else {
            (1usize, 0usize)
        };
        let loser_mat = mat[li];
        let lone = (1.0 - loser_mat / 700.0).max(0.0);
        let big = ((lead.abs() - 250.0) / 300.0).min(1.0);
        // при подавляющем перевесе тяга к мату перекрывает остальной шум оценки
        let crush = 1.0 + ((lead.abs() - 600.0) / 600.0).clamp(0.0, 1.0) * ps.crush;
        let scale = lone * big * crush;
        let lk = b.ksq[li] as usize;
        let wkk = b.ksq[wi] as usize;
        let kd = cheb(lk, wkk) as f32;
        e.placement += sign
            * scale
            * (ps.k_edge * t.cdist[lk]
                + ps.k_kprox * (7.0 - kd)
                + ps.k_box * (8 - freec[li]) as f32
                + ps.k_reg * (30 - king_region(b, &w, lk, li).min(30)) as f32);
    }

    e.mobility = ps.k_mob * (w.mobility[0] - w.mobility[1]);
    if ps.spectral > 0.0 {
        e.spectral = ps.spectral * crate::spectral::support(direct_control, &w.charge);
    }
    if ps.resonance > 0.0 {
        e.resonance = ps.resonance * resonance(b, &w, &mut flows);
    }
    e.total = e.mass
        + e.control
        + e.king
        + e.placement
        + e.structure
        + e.mobility
        + e.spectral
        + e.resonance;
    (w, e)
}

/// Оценка в сотых долях пешки с точки зрения белых.
pub fn evaluate(b: &Board) -> i32 {
    let (_, e) = analyze(b);
    e.total.round() as i32
}

/// Доля «волны» белых (0..1): логистическая свёртка баланса.
pub fn white_share(cp: i32) -> f32 {
    1.0 / (1.0 + (-(cp as f32) / 260.0).exp())
}

/// Словесный вердикт по волновому балансу.
pub fn verdict(cp: i32) -> String {
    let a = cp.abs();
    let who = if cp > 0 { "белых" } else { "чёрных" };
    if a < 40 {
        "равенство: волны уравновешены".to_string()
    } else if a < 120 {
        format!("небольшой перевес волны у {}", who)
    } else if a < 300 {
        format!("позиция {} лучше: волна на их стороне", who)
    } else if a < 700 {
        format!(
            "{} в выигрышной позиции",
            if cp > 0 { "белые" } else { "чёрные" }
        )
    } else {
        format!(
            "{} в решающем преимуществе",
            if cp > 0 { "белые" } else { "чёрные" }
        )
    }
}

impl Energy {
    pub fn describe(&self) -> String {
        format!(
            "  масса (материал)          {:+7.2}\n  контроль пространства     {:+7.2}\n  давление у королей        {:+7.2}\n  фигуры в рельефе доски    {:+7.2}\n  поток к превращению       {:+7.2}\n  охват (подвижность волн)  {:+7.2}\n  поддержка поля (FWHT)    {:+7.2}\n  резонанс волн             {:+7.2}\n  ---------------------------------\n  суммарная энергия поля    {:+7.2}",
            self.mass / 100.0,
            self.control / 100.0,
            self.king / 100.0,
            self.placement / 100.0,
            self.structure / 100.0,
            self.mobility / 100.0,
            self.spectral / 100.0,
            self.resonance / 100.0,
            self.total / 100.0
        )
    }
}

/// Две карты поля: прямое давление и скрытое давление за заслонами.
pub fn wave_map(w: &WaveField) -> String {
    let b = &w.board;
    let mut s = String::new();
    for (label, field) in [
        ("Прямое давление", &w.amp),
        ("Рентген за заслоном", &w.latent),
    ] {
        s.push_str(label);
        s.push_str(
            " (белые минус чёрные, ×10)\n      a     b     c     d     e     f     g     h\n",
        );
        for r in (0..8usize).rev() {
            s.push_str(&format!(" {} ", r + 1));
            for f in 0..8usize {
                let sq = r * 8 + f;
                let net = ((field[0][sq] - field[1][sq]) * 10.0).round() as i32;
                s.push_str(&format!(
                    " {}{:+03} ",
                    piece_char(b.sq[sq]),
                    net.clamp(-99, 99)
                ));
            }
            s.push('\n');
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precomputed_geometry_reproduces_v4_energy() {
        let mut ps = Ps::load();
        ps.resonance = 0.0;
        for (fen, expected) in [
            ("rnbqkbnr/pppppppp/8/8/8/3P4/PPP1PPPP/RNBQKBNR b KQkq - 0 1", 48),
            ("rnb2bnr/pp1kp1p1/5p1p/2Pp2N1/1P4P1/3P1P2/P3P2P/RNBQKB1R b KQ - 0 9", 1163),
            ("rnbN1b1r/1pk1n1p1/p4p1p/2Pp4/1P2PPPP/8/P2NP3/R1BQKB1R b KQ - 0 17", 1228),
            ("r1b2br1/1pk3p1/4N1np/pPPp4/2n2pPP/4P3/PBQN4/R3KB1R b KQ - 2 25", 1026),
            ("rkb2Nr1/1p4p1/1P5p/p1P5/2np2P1/1Q6/PB1NpKn1/2R4R b - - 1 33", 480),
            ("1rk2NQ1/1p6/1P2b2p/p1P3p1/P2p4/8/2R1K1n1/2B1n3 b - - 1 41", 298),
            ("1r3Q2/1p1k3N/1P5p/p1P3p1/P2p3n/8/bR6/4BK2 b - - 2 49", 729),
            ("8/1p1k1b1N/1P5B/p1P2r2/P5pR/8/1Q1p4/6K1 b - - 3 57", 710),
            ("8/1p2k2N/1P6/pPP5/6pR/2QbB3/5K2/8 b - - 8 65", 1871),
            ("3k4/1p6/1P6/1PP5/p7/4B1Q1/6K1/7r b - - 1 73", 814),
            ("5Q2/1p6/1P6/1kP5/8/p5K1/3B4/8 b - - 1 81", 1712),
            ("8/8/1P6/2P5/1B6/1k3QK1/8/n7 b - - 6 89", 1972),
            ("4Q3/8/1P6/2P5/1B3K2/8/3n4/1k6 b - - 22 97", 2094),
            ("1B6/5n2/8/2P5/1B3K2/8/1k6/8 b - - 0 105", 671),
            ("1B6/8/2n5/7K/4k3/B7/8/8 b - - 3 113", 385),
            ("8/5n2/5B2/7K/8/B7/3k4/8 b - - 19 121", 430),
            ("8/8/k6K/B7/8/8/8/2B5 b - - 6 129", 897),
            ("8/8/3B3K/1k6/8/8/8/8 b - - 15 137", 431),
            ("3K4/8/8/8/k7/6B1/8/8 b - - 31 145", 424),
            ("8/8/K7/8/8/2k5/5B2/8 b - - 47 153", 408),
            ("8/8/1K6/8/8/B7/8/4k3 b - - 63 161", 414),
            ("K7/8/8/8/3B4/8/6k1/8 b - - 79 169", 447),
            ("r1bqkbnr/pppppppp/8/2n5/1P5P/8/P1PPPPP1/RNBQKBNR w KQkq - 1 3", -12),
            ("r1bqk1nr/3pp1bp/ppp3P1/5p1P/1P4P1/3PPN2/P2P4/RNBQKB1R w KQkq - 2 11", 489),
            ("r1b1kbnr/4p2p/1ppp2q1/p4P1P/PP6/1Q1PPN2/1B1P2B1/RN1R2K1 w kq - 0 19", 507),
        ] {
            let (_, e) = analyze_with(&Board::from_fen(fen).unwrap(), &ps);
            assert_eq!(e.total.round() as i32, expected, "{fen}");
        }
    }

    #[test]
    fn resonance_needs_two_waves_and_is_colour_symmetric() {
        let one = Board::from_fen("7k/8/8/3n4/8/8/8/3R2K1 w - - 0 1").unwrap();
        let two = Board::from_fen("7k/8/8/3n4/8/5B2/8/3R2K1 w - - 0 1").unwrap();
        assert_eq!(analyze(&one).1.resonance, 0.0);
        let r = analyze(&two).1.resonance;
        assert!(r > 0.0);
        assert!((r + analyze(&two.mirrored()).1.resonance).abs() < 1e-4);
    }

    #[test]
    fn piling_up_on_a_defended_piece_gives_no_resonance() {
        // Две ладьи на коня, защищённого пешкой e6: размен проигрывает материал.
        let b = Board::from_fen("7k/8/4p3/R2n4/8/8/8/3R2K1 w - - 0 1").unwrap();
        assert_eq!(analyze(&b).1.resonance, 0.0);
        assert_eq!(analyze(&b.mirrored()).1.resonance, 0.0);
    }

    #[test]
    fn blockers_separate_latent_pressure_from_actual_support() {
        // A rook cannot defend e6 through an enemy bishop on e4.
        let b = Board::from_fen("7k/8/4N3/8/4b3/8/8/K3R3 w - - 0 1").unwrap();
        let w = WaveField::compute(&b);
        assert_eq!(w.hits[0][44], 0);
        assert_eq!(w.amp[0][44], 0.0);
        assert!(w.latent[0][44] > 0.0);
        let mirrored = WaveField::compute(&b.mirrored());
        for s in 0..64 {
            assert!((w.amp[0][s] - mirrored.amp[1][s ^ 56]).abs() < 1e-6);
            assert!((w.latent[0][s] - mirrored.latent[1][s ^ 56]).abs() < 1e-6);
        }
    }

    #[test]
    fn pinned_knight_has_no_effective_field_but_still_attacks_for_king_rules() {
        let b = Board::from_fen("4r2k/8/8/8/8/8/4N3/4K3 w - - 0 1").unwrap();
        let w = WaveField::compute(&b);
        let f4 = 29;
        assert_eq!(w.amp[0][f4], 0.0);
        assert_eq!(w.hits[0][f4], 0);
        assert_eq!(w.raw_hits[0][f4], 1);
        assert!(b.attacked(f4, 1));
        let mirrored = WaveField::compute(&b.mirrored());
        assert_eq!(mirrored.amp[1][f4 ^ 56], 0.0);
    }

    #[test]
    fn pinned_pawns_and_sliders_only_emit_along_the_pin() {
        for fen in [
            "4r2k/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "4r2k/8/8/8/8/8/4B3/4K3 w - - 0 1",
        ] {
            let w = WaveField::compute(&Board::from_fen(fen).unwrap());
            assert_eq!(w.amp[0][21], 0.0); // f3
            assert_eq!(w.raw_hits[0][21], 1);
        }
        let b = Board::from_fen("4r2k/8/8/8/4R3/8/8/4K3 w - - 0 1").unwrap();
        let w = WaveField::compute(&b);
        assert_eq!(w.amp[0][31], 0.0); // h4, across the pin
        assert_eq!(w.raw_hits[0][31], 1);
        assert!(w.amp[0][36] > 0.0); // e5, along the pin
        assert_eq!(w.hits[0][36], 1);
    }

    #[test]
    fn quiet_promotion_counts_created_mass_and_legal_recapture() {
        assert_eq!(capture("7k/8/8/8/8/8/p7/7K b - - 0 1", "a2a1q"), 800.0);
        assert_eq!(capture("7k/8/8/8/8/8/p7/7K b - - 0 1", "a2a1n"), 220.0);
        assert_eq!(capture("7k/8/8/8/8/8/p7/3R3K b - - 0 1", "a2a1q"), 0.0);
    }

    #[test]
    fn spectral_energy_is_bounded_optional_and_colour_symmetric() {
        let b = Board::from_fen("r3k2r/ppp2ppp/2npbn2/8/2B1P3/2N2N2/PPP2PPP/R2Q1RK1 w kq - 0 1")
            .unwrap();
        let mut ps = Ps::load();
        ps.spectral = 16.0;
        let (_, on) = analyze_with(&b, &ps);
        let (_, mirror) = analyze_with(&b.mirrored(), &ps);
        assert!(on.spectral.abs() <= 16.0);
        assert!((on.total + mirror.total).abs() < 0.01);
        ps.spectral = 0.0;
        let (_, off) = analyze_with(&b, &ps);
        assert_eq!(off.spectral, 0.0);
        assert!((on.total - off.total - on.spectral).abs() < 0.001);
    }

    fn threat(fen: &str, side: usize, square: &str) -> f32 {
        let b = Board::from_fen(fen).unwrap();
        let s = parse_square(square).unwrap();
        let mass = MASS[(b.sq[s].abs() - 1) as usize];
        let w = WaveField::compute(&b);
        let result = exchange(&w, side, 1 - side, s, mass);
        let mirrored = b.mirrored();
        let reflected = WaveField::compute(&mirrored);
        assert_eq!(result, exchange(&reflected, 1 - side, side, s ^ 56, mass));
        result
    }

    fn capture(fen: &str, uci: &str) -> f32 {
        let b = Board::from_fen(fen).unwrap();
        let moves = b.legal_moves();
        let mv = moves.m[..moves.n]
            .iter()
            .find(|m| m.to_uci() == uci)
            .unwrap();
        let result = exchange_capture(&b, *mv);
        let mirrored = b.mirrored();
        let reflected = Move {
            from: mv.from ^ 56,
            to: mv.to ^ 56,
            ..*mv
        };
        assert_eq!(result, exchange_capture(&mirrored, reflected));
        result
    }

    #[test]
    fn king_shadow_stops_at_next_blocker_in_both_colours() {
        let b = Board::from_fen("7k/8/8/r2K1P2/8/8/8/8 w - - 0 1").unwrap();
        for (board, attacker, flip) in [(b, 1, 0), (b.mirrored(), 0, 56)] {
            let w = WaveField::compute(&board);
            for square in ["e5", "f5"] {
                let s = parse_square(square).unwrap() ^ flip;
                assert_eq!(w.raw_hits[attacker][s], 0);
                assert!(w.king_shadow[attacker][s] > 0.0);
            }
            assert_eq!(
                w.king_shadow[attacker][parse_square("g5").unwrap() ^ flip],
                0.0
            );
        }
    }

    #[test]
    fn undefended_piece_has_full_mass_flux() {
        assert_eq!(threat("k7/8/8/8/4q3/8/8/4R1K1 w - - 0 1", 0, "e4"), 900.0);
    }

    #[test]
    fn poisoned_pawn_does_not_attract_queen() {
        let fen = "k7/8/4p3/3p4/8/8/8/3Q2K1 w - - 0 1";
        assert_eq!(threat(fen, 0, "d5"), 0.0);
        assert_eq!(capture(fen, "d1d5"), 0.0);
    }

    #[test]
    fn king_cannot_absorb_a_protected_wave() {
        assert_eq!(threat("8/8/8/3k4/4Q3/8/8/4R1K1 b - - 0 1", 1, "e4"), 0.0);
    }

    #[test]
    fn pinned_defender_does_not_protect_pawn() {
        assert_eq!(
            threat("3k4/8/3p4/4p3/8/5N2/8/3R2K1 w - - 0 1", 0, "e5"),
            100.0
        );
    }

    #[test]
    fn rear_rook_waits_for_front_queen() {
        assert_eq!(threat("7k/8/8/1p6/r7/8/Q7/R6K w - - 0 1", 0, "a4"), 0.0);
    }

    #[test]
    fn en_passant_removes_the_actual_victim() {
        assert_eq!(capture("7k/8/8/3pP3/8/8/8/6K1 w - d6 0 1", "e5d6"), 100.0);
    }

    #[test]
    fn promotion_flux_includes_created_mass() {
        assert_eq!(capture("4k2r/6P1/8/8/8/8/8/6K1 w - - 0 1", "g7h8q"), 1300.0);
        assert_eq!(capture("4k2r/6P1/8/8/8/8/8/6K1 w - - 0 1", "g7h8n"), 720.0);
    }
}

#[cfg(test)]
mod wavecore_equivalence {
    use super::*;
    #[test]
    fn fields_match_reference_on_legal_walks() {
        let ps = Ps::load();
        let mut seed = 62030u64;
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/ppp2ppp/2npbn2/8/2B1P3/2N2N2/PPP2PPP/R2Q1RK1 w kq - 0 1",
            "4k3/P7/8/3pP3/8/8/7p/4K3 w - d6 0 1",
        ] {
            for _ in 0..16 {
                let mut b = Board::from_fen(fen).unwrap();
                for _ in 0..96 {
                    let reference = WaveField::compute_impl(&b, &ps, false);
                    for _ in 0..2 {
                        let w = WaveField::compute_with(&b, &ps);
                        assert_eq!(w.charge, reference.charge);
                        assert_eq!(w.amp, reference.amp);
                        assert_eq!(w.latent, reference.latent);
                        assert_eq!(w.hits, reference.hits);
                        assert_eq!(w.raw_hits, reference.raw_hits);
                        assert_eq!(w.mobility, reference.mobility);
                        assert_eq!(w.pin, reference.pin);
                        assert_eq!(w.king_shadow, reference.king_shadow);
                        assert_eq!(w.shield, reference.shield);
                    }
                    for square in 0..64 {
                        let p = b.sq[square];
                        if p.signum() == -b.side && p.abs() != KING {
                            let expected = flow(b, square, MASS[(p.abs()-1) as usize], b.side, b.side, 0.0);
                            assert_eq!(capture_flow_on(&b, square), expected);
                        }
                    }
                    let moves = b.legal_moves();
                    if moves.n == 0 { break; }
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    b = b.make(moves.m[(seed >> 32) as usize % moves.n]);
                }
            }
        }
    }
}
