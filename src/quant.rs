//! The two quantisers of `BitNet` b1.58 (`transformers.integrations.bitnet`).
//!
//! **Weights** (`WeightQuant`), once per tensor: `scale = max(mean|w|, 1e-5)`, and each weight
//! `clamp(round(w / scale), -1, 1)`, rounding ties to even. A frozen base does not change, so
//! this runs once, at load or at export, never per forward (the reference recomputes it every
//! call).
//!
//! **Activations** (`ActQuant`), once per token: `s = 127 / max(max|x|, 1e-5)`, and each value
//! `clamp(round(x · s), -128, 127)`, an `i8`.

/// A tensor's ternary weights: one of −1, 0, +1 each, and the scale they stand for
/// (`w ≈ trit · scale`).
#[derive(Clone, Debug, PartialEq)]
pub struct Ternary {
    /// Each weight, −1, 0 or +1, in the tensor's order.
    pub trits: Vec<i8>,
    /// What a weight of magnitude one stands for: `1 / s` in `f32`, where `s = 1 /
    /// max(mean|w|, 1e-5)` is the factor the weights were multiplied by (so within a last place
    /// of `mean|w|`, and exactly the magnitude transformers' quantised weights have).
    pub scale: f32,
}

/// The factor `s = 1 / max(mean|w|, 1e-5)` in `f32`, the mean summed in `f64` (torch sums `f32`
/// pairwise; the two can differ in `s`'s last place, the one place this is not the reference's
/// bits).
#[must_use]
pub fn factor(w: &[f32]) -> f32 {
    let n = w.len().max(1);
    #[expect(clippy::cast_precision_loss, reason = "a mean over a tensor's weights")]
    #[expect(clippy::cast_possible_truncation, reason = "the reference's mean is float32")]
    let mean = (w.iter().map(|&v| f64::from(v.abs())).sum::<f64>() / n as f64) as f32;
    1.0 / mean.max(1e-5)
}

/// One weight under the factor `s`: `clamp(round_ties_even(w · s), -1, 1)`, as a count of the
/// two thresholds passed. A tie (`|w · s|` exactly one half) rounds to even, which is zero, so
/// the comparisons are strict; anything past ±1.5 is clamped, so there is no third threshold.
/// A NaN is zero.
#[inline]
#[must_use]
pub fn trit(w: f32, s: f32) -> i8 {
    let r = w * s;
    i8::from(r > 0.5) - i8::from(r < -0.5)
}

/// A tensor's weights made ternary.
#[must_use]
pub fn ternarize(w: &[f32]) -> Ternary {
    let s = factor(w);
    Ternary { trits: w.iter().map(|&v| trit(v, s)).collect(), scale: 1.0 / s }
}

impl Ternary {
    /// The weights as floats, `trit · scale`: what a float kernel multiplies by (transformers'
    /// `clamp(round(w · s), -1, 1) / s`).
    #[must_use]
    pub fn dequantize(&self) -> Vec<f32> {
        self.trits.iter().map(|&t| f32::from(t) * self.scale).collect()
    }
}

/// One token's activations to 8 bits: `out[i] = clamp(round_ties_even(x[i] · s), -128, 127)`
/// with `s = 127 / max(max|x|, 1e-5)`; returns `s` (`x ≈ out / s`). A NaN is zero.
///
/// # Panics
/// When `out` is not `x`'s length.
#[must_use]
pub fn act_quant(x: &[f32], out: &mut [i8]) -> f32 {
    assert_eq!(x.len(), out.len());
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let s = 127.0 / amax.max(1e-5);
    for (o, &v) in out.iter_mut().zip(x) {
        #[expect(clippy::cast_possible_truncation, reason = "clamped to an i8's range; a NaN casts to 0")]
        {
            *o = (v * s).round_ties_even().clamp(-128.0, 127.0) as i8;
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream of floats that covers the thresholds, the clamp and the odd values.
    fn floats() -> Vec<f32> {
        let mut v =
            vec![0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 1e-9, -1e-9, 1e9, -1e9, f32::INFINITY, -f32::INFINITY];
        for base in [0.5f32, 1.0, 1.5, 2.0] {
            for sign in [1.0f32, -1.0] {
                let b = sign * base;
                v.extend([b, f32::from_bits(b.to_bits() + 1), f32::from_bits(b.to_bits() - 1)]);
            }
        }
        let mut seed = 7u64;
        for _ in 0..20_000 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            #[expect(clippy::cast_precision_loss, reason = "24-bit value")]
            v.push(((seed >> 40) as f32 / 8_388_608.0 - 1.0) * 3.0);
        }
        v
    }

    #[test]
    fn a_trit_is_the_reference_rounding() {
        for s in [1.0f32, 0.37, 2.9, 1.0 / 1.218_850_5] {
            for &w in &floats() {
                #[expect(clippy::cast_possible_truncation, reason = "one of -1, 0, 1")]
                let want = (w * s).round_ties_even().clamp(-1.0, 1.0) as i8;
                assert_eq!(trit(w, s), want, "w {w:e} s {s}");
            }
        }
        assert_eq!(trit(f32::NAN, 1.0), 0);
    }

    #[test]
    fn ternarize_is_absmean() {
        let w = [0.9f32, -0.2, 0.0, -1.4, 0.31, 0.29, 5.0, -0.6];
        // mean|w| = 8.7 / 8 = 1.0875; thresholds at ±0.54375.
        let t = ternarize(&w);
        assert_eq!(t.trits, [1, 0, 0, -1, 0, 0, 1, -1]);
        assert!((t.scale - 1.0875).abs() < 1e-6, "{}", t.scale);
        let d = t.dequantize();
        assert_eq!(d[0].to_bits(), t.scale.to_bits());
        assert_eq!(d[3].to_bits(), (-t.scale).to_bits());
        assert_eq!(d[1].to_bits(), 0f32.to_bits());
        // All zeros: the floor keeps the factor finite, and every weight is zero.
        let z = ternarize(&[0.0; 8]);
        assert_eq!(z.trits, [0; 8]);
        assert!(z.scale.is_finite() && z.scale > 0.0);
    }

    #[test]
    fn activations_round_ties_to_even_and_clamp() {
        // max|x| = 127: s = 1, the values are their own quantisation.
        let x = [127.0f32, 0.5, 1.5, 2.5, -0.5, -1.5, -127.0, 3.4, -3.6, 0.0];
        let mut q = [0i8; 10];
        let s = act_quant(&x, &mut q);
        assert_eq!(s.to_bits(), 1f32.to_bits());
        assert_eq!(q, [127, 0, 2, 2, 0, -2, -127, 3, -4, 0]);
        // A row of zeros: the floor, and zeros.
        let mut z = [1i8; 4];
        let s0 = act_quant(&[0.0; 4], &mut z);
        assert_eq!(z, [0; 4]);
        assert!(s0.is_finite());
    }
}
