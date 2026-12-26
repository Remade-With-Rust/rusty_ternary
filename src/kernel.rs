//! The integer products of a ternary model: 2-bit weights ([`crate::i2s`]) × 8-bit activations
//! ([`crate::quant::act_quant`]), scalar.
//!
//! These are the definition. A product is `Σ trit · a` in exact integer arithmetic, so a faster
//! kernel (AVX2, NEON, WASM, a GPU's) has one right answer, and is checked against these with
//! `assert_eq!`, on every shape it takes. They stay scalar and plain for that reason.
//!
//! Ranges, for whoever writes the fast ones: a weight is −1, 0 or +1 and an activation is in
//! −128..=127, so one term is at most 128 in magnitude and a row of `cols` weights at most
//! `128 · cols`: an `i32` holds any row under 2²⁴ weights ([`MAX_COLS`]). As codes (0, 1, 2:
//! what `maddubs` multiplies), a pair of terms is at most `2 · 128 + 2 · 128 = 512`, and an
//! `i16` lane holds 63 such pairs: the reference adds 32 groups of 4 before widening, which is
//! past that bound for adversarial activations (every one −128 under weights of +1 gives
//! `32 · 4 · −512 = −65,536`); a fast kernel here widens sooner.
//!
//! The float a layer needs is [`finish`]: `sum / act_scale · weight_scale`.

use crate::Error;
use crate::i2s::{BLOCK, GROUP, packed_len};

/// The longest row an `i32` sum is exact for.
pub const MAX_COLS: usize = 1 << 24;

/// `Σ trits[j] · a[j]`: the product on unpacked weights. What every packed kernel must equal.
///
/// # Panics
/// When the two are not the same length.
#[must_use]
pub fn dot_trits(trits: &[i8], a: &[i8]) -> i32 {
    assert_eq!(trits.len(), a.len());
    trits.iter().zip(a).map(|(&t, &v)| i32::from(t) * i32::from(v)).sum()
}

/// One packed row (`cols / 4` bytes of codes) times `a` (`cols` activations).
fn dot_row(codes: &[u8], a: &[i8]) -> i32 {
    let mut sum = 0i32;
    for (bytes, acts) in codes.as_chunks::<GROUP>().0.iter().zip(a.as_chunks::<BLOCK>().0) {
        for (group, run) in acts.as_chunks::<GROUP>().0.iter().enumerate() {
            let shift = 6 - 2 * group;
            for (&byte, &v) in bytes.iter().zip(run) {
                sum += (i32::from((byte >> shift) & 3) - 1) * i32::from(v);
            }
        }
    }
    sum
}

fn check(packed: &[u8], rows: usize, cols: usize) -> Result<(), Error> {
    let n = rows.checked_mul(cols).ok_or(Error::Shape)?;
    if cols == 0 || !cols.is_multiple_of(BLOCK) || cols > MAX_COLS || packed.len() != packed_len(n) {
        return Err(Error::Shape);
    }
    Ok(())
}

/// One token: `y[r] = Σ_j W[r, j] · a[j]` for the `I2_S` tensor `packed` (`[rows, cols]`).
/// The codes are taken as packed ([`crate::i2s::unpack`] is what refuses a code 3).
///
/// # Errors
/// [`Error::Shape`] when a length does not follow from the shape.
pub fn gemv(packed: &[u8], rows: usize, cols: usize, a: &[i8], y: &mut [i32]) -> Result<(), Error> {
    check(packed, rows, cols)?;
    if y.len() != rows {
        return Err(Error::Shape);
    }
    gemv_codes(&packed[..rows * cols / 4], cols, a, y)
}

/// [`gemv`] for a run of whole rows: `codes` is `y.len()` rows of codes only (`cols / 4` bytes
/// each, the tensor's scale tail not included), so one tensor's rows can be split across threads
/// and each slice still checked against this. `y[r] = Σ_j W[r, j] · a[j]`.
///
/// # Errors
/// [`Error::Shape`] unless `cols` is a positive multiple of [`BLOCK`] up to [`MAX_COLS`],
/// `a.len() == cols` and `codes.len() == y.len() · cols / 4`.
pub fn gemv_codes(codes: &[u8], cols: usize, a: &[i8], y: &mut [i32]) -> Result<(), Error> {
    check_codes(codes, y.len(), cols)?;
    if a.len() != cols {
        return Err(Error::Shape);
    }
    for (out, row) in y.iter_mut().zip(codes.chunks_exact(cols / 4)) {
        *out = dot_row(row, a);
    }
    Ok(())
}

/// [`gemm`] for a run of whole rows, as [`gemv_codes`] is for [`gemv`]: `codes` is `rows` rows
/// of codes only, `a` `[m, cols]`, `y` `[m, rows]`.
///
/// # Errors
/// [`Error::Shape`] when a length does not follow from the shapes.
pub fn gemm_codes(codes: &[u8], rows: usize, cols: usize, m: usize, a: &[i8], y: &mut [i32]) -> Result<(), Error> {
    check_codes(codes, rows, cols)?;
    if m.checked_mul(cols) != Some(a.len()) || m.checked_mul(rows) != Some(y.len()) {
        return Err(Error::Shape);
    }
    if rows == 0 {
        // Nothing to write, and `chunks_exact_mut(0)` would panic.
        return Ok(());
    }
    for (token, out) in a.chunks_exact(cols).zip(y.chunks_exact_mut(rows)) {
        for (o, row) in out.iter_mut().zip(codes.chunks_exact(cols / 4)) {
            *o = dot_row(row, token);
        }
    }
    Ok(())
}

fn check_codes(codes: &[u8], rows: usize, cols: usize) -> Result<(), Error> {
    if cols == 0 || !cols.is_multiple_of(BLOCK) || cols > MAX_COLS || rows.checked_mul(cols / 4) != Some(codes.len()) {
        return Err(Error::Shape);
    }
    Ok(())
}

/// `m` tokens: `y[t, r] = Σ_j W[r, j] · a[t, j]`, `a` `[m, cols]` and `y` `[m, rows]`.
///
/// # Errors
/// [`Error::Shape`] when a length does not follow from the shapes.
pub fn gemm(packed: &[u8], rows: usize, cols: usize, m: usize, a: &[i8], y: &mut [i32]) -> Result<(), Error> {
    check(packed, rows, cols)?;
    gemm_codes(&packed[..rows * cols / 4], rows, cols, m, a, y)
}

/// The float a layer's output is: the integer `sum` of a token whose activations were scaled
/// by `act_scale` ([`crate::quant::act_quant`]'s return), under a tensor of `weight_scale`. In
/// the reference's order of operations (`(sum / act_scale) · weight_scale`, in `f32`).
#[inline]
#[must_use]
pub fn finish(sum: i32, act_scale: f32, weight_scale: f32) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "|sum| <= 128 * cols: exact in f32 under 2^17 columns, as the reference"
    )]
    let s = sum as f32;
    s / act_scale * weight_scale
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::i2s::{pack, unpack};

    fn stream(n: usize, mut seed: u64, modulo: u64, offset: i64) -> Vec<i8> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                i8::try_from(i64::try_from((seed >> 33) % modulo).unwrap() + offset).unwrap()
            })
            .collect()
    }

    #[test]
    fn packed_products_are_the_unpacked_ones() {
        for (rows, cols, m) in [(1usize, 128usize, 1usize), (7, 256, 3), (5, 640, 2), (3, 2560, 4)] {
            let w = stream(rows * cols, 5, 3, -1);
            let a = stream(m * cols, 9, 256, -128);
            let p = pack(&w, rows, cols, 1.0).unwrap();
            let mut y = vec![0i32; m * rows];
            gemm(&p, rows, cols, m, &a, &mut y).unwrap();
            for t in 0..m {
                let token = &a[t * cols..(t + 1) * cols];
                let mut one = vec![0i32; rows];
                gemv(&p, rows, cols, token, &mut one).unwrap();
                for r in 0..rows {
                    let want = dot_trits(&w[r * cols..(r + 1) * cols], token);
                    assert_eq!(y[t * rows + r], want, "{rows}x{cols} token {t} row {r}");
                    assert_eq!(one[r], want);
                }
            }
        }
    }

    #[test]
    fn the_extremes_do_not_wrap() {
        // Every weight +1 (then -1) under every activation -128 (then 127): the largest sums.
        let cols = 6912;
        for (t, v, want) in
            [(1i8, -128i8, -128 * 6912), (-1, -128, 128 * 6912), (1, 127, 127 * 6912), (-1, 127, -127 * 6912)]
        {
            let p = pack(&vec![t; cols], 1, cols, 1.0).unwrap();
            let mut y = [0i32];
            gemv(&p, 1, cols, &vec![v; cols], &mut y).unwrap();
            assert_eq!(y[0], want);
        }
    }

    #[test]
    fn the_reference_route_is_the_same_integer() {
        // bitnet.cpp sums code * a (codes 0, 1, 2) and subtracts the activations' sum.
        let (rows, cols) = (4usize, 512usize);
        let w = stream(rows * cols, 21, 3, -1);
        let a = stream(cols, 22, 256, -128);
        let p = pack(&w, rows, cols, 1.0).unwrap();
        let (back, _) = unpack(&p, rows, cols).unwrap();
        let act_sum: i32 = a.iter().map(|&v| i32::from(v)).sum();
        let mut y = vec![0i32; rows];
        gemv(&p, rows, cols, &a, &mut y).unwrap();
        for r in 0..rows {
            let coded: i32 =
                back[r * cols..(r + 1) * cols].iter().zip(&a).map(|(&t, &v)| (i32::from(t) + 1) * i32::from(v)).sum();
            assert_eq!(coded - act_sum, y[r]);
        }
    }

    #[test]
    fn row_ranges_are_the_whole_tensors_rows() {
        let (rows, cols, m) = (9usize, 640usize, 3usize);
        let weights = stream(rows * cols, 31, 3, -1);
        let acts = stream(m * cols, 32, 256, -128);
        let packed = pack(&weights, rows, cols, 1.0).unwrap();
        let (mut whole, mut whole_m) = (vec![0i32; rows], vec![0i32; m * rows]);
        gemv(&packed, rows, cols, &acts[..cols], &mut whole).unwrap();
        gemm(&packed, rows, cols, m, &acts, &mut whole_m).unwrap();
        let row = cols / 4;
        for (from, to) in [(0usize, 9usize), (0, 4), (4, 9), (3, 4), (8, 9)] {
            let mut y = vec![0i32; to - from];
            gemv_codes(&packed[from * row..to * row], cols, &acts[..cols], &mut y).unwrap();
            assert_eq!(y, whole[from..to], "rows {from}..{to}");
            let mut ym = vec![0i32; m * (to - from)];
            gemm_codes(&packed[from * row..to * row], to - from, cols, m, &acts, &mut ym).unwrap();
            for t in 0..m {
                assert_eq!(ym[t * (to - from)..(t + 1) * (to - from)], whole_m[t * rows + from..t * rows + to]);
            }
        }
        let mut y = vec![0i32; 2];
        assert_eq!(gemv_codes(&packed[..=(2 * row)], cols, &acts[..cols], &mut y), Err(Error::Shape), "a partial row");
        assert_eq!(gemv_codes(&packed[..2 * row], cols, &acts[..cols - 1], &mut y), Err(Error::Shape));
        assert_eq!(gemv_codes(&packed[..2 * row], 100, &acts[..100], &mut y), Err(Error::Shape), "not whole blocks");
    }

    #[test]
    fn shapes_are_checked() {
        let p = pack(&vec![0i8; 256], 2, 128, 1.0).unwrap();
        let mut y = [0i32; 2];
        assert_eq!(gemv(&p, 2, 128, &[0; 127], &mut y), Err(Error::Shape));
        assert_eq!(gemv(&p, 1, 128, &[0; 128], &mut y[..1]), Err(Error::Shape), "the tensor is two rows");
        assert_eq!(gemv(&p, 2, 128, &[0; 128], &mut y[..1]), Err(Error::Shape));
        assert_eq!(gemm(&p, 2, 128, 2, &[0; 128], &mut [0; 4]), Err(Error::Shape));
        assert!((finish(254, 127.0, 0.5) - 1.0).abs() < 1e-7);
    }

    #[test]
    fn no_rows_is_no_work_not_a_panic() {
        let mut y: [i32; 0] = [];
        assert_eq!(gemm_codes(&[], 0, 128, 1, &[0; 128], &mut y), Ok(()));
        assert_eq!(gemm(&crate::i2s::pack(&[], 0, 128, 1.0).unwrap(), 0, 128, 2, &[0; 256], &mut y), Ok(()));
    }
}
