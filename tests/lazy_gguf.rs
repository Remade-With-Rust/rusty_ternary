//! [`Gguf::parse_lazy`] on a real ternary file: it reads back every key the eager parse builds,
//! and it allocates for the metadata's keys, not for the tokenizer's arrays.
//!
//! ```text
//! TERNARY_GGUF=<an I2_S GGUF> cargo test --release -p rusty_ternary --test lazy_gguf -- --ignored --nocapture
//! ```

#![allow(unsafe_code, reason = "a counting global allocator: the instrument, forwarding to System")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rusty_ternary::gguf::{Gguf, Value};

/// The system allocator, counting allocations.
struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call is forwarded unchanged to `System`, which upholds `GlobalAlloc`'s contract.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's contract for `alloc` is passed on as is.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` with this `layout` (every allocation goes through it).
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations and milliseconds a closure takes.
fn measured<T>(f: impl FnOnce() -> T) -> (T, usize, f64) {
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    let t = Instant::now();
    let out = f();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    (out, ALLOCATIONS.load(Ordering::Relaxed) - before, ms)
}

#[test]
#[ignore = "needs a ternary GGUF"]
fn a_lazy_parse_reads_back_the_real_file_without_building_the_vocabulary() {
    let Some(path) = std::env::var_os("TERNARY_GGUF") else {
        println!("SKIPPED: set TERNARY_GGUF");
        return;
    };
    let bytes = std::fs::read(path).unwrap();
    let (eager, eager_n, eager_ms) = measured(|| Gguf::parse(&bytes).unwrap());
    let (lazy, lazy_n, lazy_ms) = measured(|| Gguf::parse_lazy(&bytes).unwrap());
    assert_eq!(eager.tensors, lazy.tensors);
    for (k, v) in &eager.metadata {
        match v {
            Value::Array(items) => assert_eq!(&lazy.array(k).unwrap(), items, "{k}"),
            _ => assert_eq!(lazy.get(k), Some(v), "{k}"),
        }
    }
    let (tokens, strings_n, strings_ms) = measured(|| lazy.strings("tokenizer.ggml.tokens").unwrap());
    let Some(Value::Array(want)) = eager.get("tokenizer.ggml.tokens") else { panic!("no tokens") };
    assert!(tokens.iter().zip(want).all(|(a, b)| b.as_str() == Some(*a)) && tokens.len() == want.len());
    println!(
        "LAZY-GGUF parse {eager_n} allocations {eager_ms:.1} ms -> parse_lazy {lazy_n} allocations {lazy_ms:.1} ms; \
         the {} tokens borrowed in {strings_n} allocation(s), {strings_ms:.1} ms",
        tokens.len()
    );
    // The keys and the two lists (metadata, tensors with their names and dims): a few per entry.
    assert!(lazy_n < 4 * (lazy.metadata.len() + lazy.tensors.len()) + 16, "{lazy_n} allocations");
    assert_eq!(strings_n, 1);
}
