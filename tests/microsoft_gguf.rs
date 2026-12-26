//! The format against the file Microsoft publishes (`microsoft/bitnet-b1.58-2B-4T-gguf`,
//! `ggml-model-i2_s.gguf`): it parses, its tensors are the types and shapes a `BitNet` b1.58
//! 2B4T has, every `I2_S` tensor unpacks and packs back to its own bytes, and the kernels on
//! its weights are the plain definition's integers.
//!
//! ```text
//! BITNET_GOLDEN=<dir holding ggml-model-i2_s.gguf> cargo test --release -p rusty_ternary --test microsoft_gguf -- --ignored --nocapture
//! ```

#![allow(clippy::many_single_char_names, reason = "the names are the maths: weights, activations, sums")]

use rusty_ternary::gguf::{ARCHITECTURE, FILE_TYPE_I2_S, Gguf, TYPE_F16, TYPE_F32, TYPE_I2_S, Value};
use rusty_ternary::{i2s, kernel, quant};

fn file() -> Option<Vec<u8>> {
    let path = std::path::PathBuf::from(std::env::var_os("BITNET_GOLDEN")?).join("ggml-model-i2_s.gguf");
    std::fs::read(path).ok()
}

/// `[rows, cols]` of a weight: `GGUF` writes the innermost dimension first.
fn shape(dims: &[u64]) -> (usize, usize) {
    (usize::try_from(dims[1]).unwrap(), usize::try_from(dims[0]).unwrap())
}

#[test]
#[ignore = "needs Microsoft's I2_S GGUF"]
fn the_published_file_is_this_format() {
    let Some(bytes) = file() else {
        println!("SKIPPED: set BITNET_GOLDEN");
        return;
    };
    let g = Gguf::parse(&bytes).unwrap();
    assert_eq!(g.get("general.architecture").and_then(Value::as_str), Some(ARCHITECTURE));
    assert_eq!(g.get("general.file_type").and_then(Value::as_u64), Some(u64::from(FILE_TYPE_I2_S)));
    assert_eq!(g.get("bitnet-b1.58.block_count").and_then(Value::as_u64), Some(30));
    let count = |ty| g.tensors.iter().filter(|t| t.ty == ty).count();
    // 30 blocks x 7 projections; the embedding (tied to the head); 4 norms a block and the last.
    assert_eq!((count(TYPE_I2_S), count(TYPE_F16), count(TYPE_F32)), (210, 1, 121));
    assert_eq!(g.tensors.len(), 332);

    let (mut weights, mut zeros, mut worst_tail) = (0usize, 0usize, 0usize);
    for t in g.tensors.iter().filter(|t| t.ty == TYPE_I2_S) {
        let (rows, cols) = shape(&t.dims);
        let packed = g.bytes_of(t).unwrap();
        let (trits, scale) = i2s::unpack(packed, rows, cols).unwrap_or_else(|e| panic!("{}: {e}", t.name));
        assert!(scale.is_finite() && scale > 0.0, "{}: scale {scale}", t.name);
        let again = i2s::pack(&trits, rows, cols, scale).unwrap();
        let codes = rows * cols / 4;
        // The codes and the scale, byte for byte. The 28 bytes after the scale are the
        // reference's uninitialised memory: counted, not compared.
        assert_eq!(again[..codes + 4], packed[..codes + 4], "{}", t.name);
        worst_tail = worst_tail.max(packed[codes + 4..].iter().filter(|&&b| b != 0).count());
        weights += trits.len();
        zeros += trits.iter().filter(|&&v| v == 0).count();
    }
    #[expect(clippy::cast_precision_loss, reason = "a share")]
    let share = 100.0 * zeros as f64 / weights as f64;
    println!(
        "TERNARY-GGUF 210 I2_S tensors, {weights} weights ({share:.1} % zero): unpack then pack is the file's bytes; up to {worst_tail} of a tensor's 28 padding bytes are not zero in the reference"
    );

    // The kernels on real weights: one attention projection and the widest MLP input.
    for name in ["blk.0.attn_q.weight", "blk.17.ffn_down.weight", "blk.29.attn_k.weight"] {
        let t = g.tensor(name).unwrap();
        let (rows, cols) = shape(&t.dims);
        let packed = g.bytes_of(t).unwrap();
        let (trits, scale) = i2s::unpack(packed, rows, cols).unwrap();
        // Two tokens of activations through the activation quantiser.
        let mut seed = 5u64;
        let x: Vec<f32> = (0..2 * cols)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                #[expect(clippy::cast_precision_loss, reason = "24-bit value")]
                let u = (seed >> 40) as f32 / 8_388_608.0 - 1.0;
                u * 3.0
            })
            .collect();
        let mut a = vec![0i8; 2 * cols];
        let s0 = quant::act_quant(&x[..cols], &mut a[..cols]);
        let _ = quant::act_quant(&x[cols..], &mut a[cols..]);
        let mut y = vec![0i32; 2 * rows];
        kernel::gemm(packed, rows, cols, 2, &a, &mut y).unwrap();
        let mut one = vec![0i32; rows];
        kernel::gemv(packed, rows, cols, &a[..cols], &mut one).unwrap();
        assert_eq!(one, y[..rows], "{name}: gemv is gemm's first token");
        for r in (0..rows).step_by(97) {
            for tok in 0..2 {
                let want = kernel::dot_trits(&trits[r * cols..(r + 1) * cols], &a[tok * cols..(tok + 1) * cols]);
                assert_eq!(y[tok * rows + r], want, "{name} row {r} token {tok}");
            }
        }
        // The float it stands for, against the product in f64 on the unquantised input: the
        // 8-bit activations cost about a percent of a row's output scale.
        let (mut err, mut peak) = (0f64, 0f64);
        for r in (0..rows).step_by(97) {
            let exact: f64 = trits[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x[..cols])
                .map(|(&w, &v)| f64::from(w) * f64::from(scale) * f64::from(v))
                .sum();
            err = err.max((f64::from(kernel::finish(one[r], s0, scale)) - exact).abs());
            peak = peak.max(exact.abs());
        }
        println!(
            "TERNARY-GGUF {name} [{rows}, {cols}] scale {scale}: integer products exact; float within {:.2} % of the largest output",
            100.0 * err / peak
        );
        assert!(err < 0.05 * peak, "{name}: {err} of {peak}");
    }
}
