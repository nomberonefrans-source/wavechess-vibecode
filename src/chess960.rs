//! Chess960 castling geometry. Moves encode king-to-rook in this mode.
use crate::board::*;
use crate::geometry::*;

pub fn rights(b: &Board, text: &str) -> Result<(u8,[u8;4]),String> {
    let mut mask=0; let mut rooks=[7,0,63,56];
    for ch in text.chars() {
        if ch=='-' {continue;}
        let c=if ch.is_ascii_uppercase(){0}else{1};
        let base=c*56; let side=if c==0{1}else{-1};
        let k=b.ksq[c] as usize;
        let f=ch.to_ascii_lowercase();
        let r=match f {
            'k'=>(base..base+8).rev().find(|&r|r>k && b.sq[r]==side*ROOK),
            'q'=>(base..base+8).find(|&r|r<k && b.sq[r]==side*ROOK),
            'a'..='h'=>Some(base+(f as usize-'a' as usize)),
            _=>None
        }.ok_or("invalid Chess960 castling right")?;
        if k/8!=base/8 || r==k || b.sq[r]!=side*ROOK {return Err("invalid castling geometry".into());}
        let i=c*2+usize::from(r<k);
        if mask & (1<<i)!=0{return Err("duplicate castling right".into());}
        mask|=1<<i; rooks[i]=r as u8;
    }
    Ok((mask,rooks))
}
pub fn hash(b:&Board)->u64 {
    if !b.chess960{return 0;}
    let mut h=0x8b47d3a6c192fe05u64;
    for i in 0..4 {if b.castle & (1<<i)!=0 {
        let mut x=0x9e3779b97f4a7c15u64.wrapping_mul(1+(i*64+b.castle_rooks[i] as usize) as u64);
        x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
        h^=x^(x>>31);
    }} h
}
pub fn generate(b:&Board,list:&mut MoveList){
    let c=b.side_idx(); let k=b.ksq[c] as usize; let base=c*56;
    if b.attacked(k,-b.side){return;}
    for wing in 0..2 {
        let i=c*2+wing;
        if b.castle & (1<<i)==0 {continue;}
        let r=b.castle_rooks[i] as usize;
        if b.sq[r]!=b.side*ROOK || k/8!=base/8 {continue;}
        let kt=base+if wing==0{6}else{2}; let rt=base+if wing==0{5}else{3};
        let mut clear=*b; clear.sq[k]=0; clear.sq[r]=0;
        if (k.min(kt)..=k.max(kt)).chain(r.min(rt)..=r.max(rt)).any(|s|clear.sq[s]!=0){continue;}
        let mut transit=*b; transit.sq[k]=0;
        if (k.min(kt)..=k.max(kt)).any(|s|s!=kt && transit.attacked(s,-b.side)){continue;}
        clear.sq[rt]=b.side*ROOK; clear.sq[kt]=b.side*KING;
        if clear.attacked(kt,-b.side){continue;}
        list.push(Move::new(k,r,0,if wing==0{FLAG_CASTLE_K}else{FLAG_CASTLE_Q}));
    }
}
pub fn apply(b:&Board,m:Move)->Board {
    let mut n=*b; let c=b.side_idx(); let base=c*56;
    let kt=base+if m.flag==FLAG_CASTLE_K{6}else{2};
    let rt=base+if m.flag==FLAG_CASTLE_K{5}else{3};
    n.sq[m.from as usize]=0; n.sq[m.to as usize]=0;
    n.sq[kt]=b.side*KING; n.sq[rt]=b.side*ROOK;
    n.ksq[c]=kt as u8; n.castle &= !(3<<(2*c)); n.ep=-1;
    n.halfmove=n.halfmove.saturating_add(1);
    if b.side==-1{n.fullmove=n.fullmove.saturating_add(1);}
    n.side=-b.side; n.hash=n.compute_hash(); n
}
