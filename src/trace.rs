//! Opt-in diagnostic stream; never used to make decisions.
use std::{fs::File,io::{BufWriter,Write},sync::{OnceLock,Mutex}};
static OUT: OnceLock<Option<Mutex<BufWriter<File>>>> = OnceLock::new();
pub fn enabled()->bool {
    OUT.get_or_init(|| std::env::var_os("WAVE_TRACE").map(|p| Mutex::new(BufWriter::with_capacity(1024*1024,File::create(p).expect("trace file"))))).is_some()
}
pub fn event(args: std::fmt::Arguments<'_>) {
    if enabled() {
        let mut w=OUT.get().unwrap().as_ref().unwrap().lock().unwrap();
        writeln!(w,"{}",args).expect("trace write");
    }
}
pub fn flush() {
    if enabled() { OUT.get().unwrap().as_ref().unwrap().lock().unwrap().flush().expect("trace flush"); }
}
