//! `I2_S`: ternary weights at two bits each, as bitnet.cpp's `GGUF` files hold them.
//!
//! A weight is a code: `0` for −1, `1` for 0, `2` for +1 (`3` is not a weight). The tensor
//! `[rows, cols]`, row by row, is cut into blocks of [`BLOCK`] weights; a block is [`GROUP`]
//! bytes, and byte `p` of it holds the block's weights `p`, `32 + p`, `64 + p` and `96 + p` in
//! its bits 7–6, 5–4, 3–2 and 1–0. (So a 32-byte load, shifted by 6, 4, 2 and 0 and masked,
//! is four runs of 32 consecutive weights: the layout is the AVX2 kernel's.) After the
//! `rows · cols / 4` bytes of codes come [`TAIL`] bytes: the tensor's scale as a little-endian
//! `f32`, then 28 unused bytes.
//!
//! A row must be a whole number of blocks (`cols % 128 == 0`): the reference's kernels walk a
//! row block by block from `row · cols / 4`, and its own handling of a ragged row is not
//! consistent between its reader and its size rule. Every `BitNet` projection is.

use crate::Error;

/// Weights in a block.
pub const BLOCK: usize = 128;
/// Bytes in a block (four weights a byte).
pub const GROUP: usize = 32;
/// Bytes after the codes: the scale (`f32`, little-endian), then padding.
pub const TAIL: usize = 32;

/// The bytes an `I2_S` tensor of `n` weights takes (`ggml_nbytes`: `n / 4 + 32`).
#[must_use]
pub const fn packed_len(n: usize) -> usize {
    n / 4 + TAIL
}

/// Where weight `i` (in the tensor's order) lives: its byte, and the shift of its two bits.
#[inline]
#[must_use]
pub const fn place(i: usize) -> (usize, u32) {
    let (block, j) = (i / BLOCK, i % BLOCK);
    #[expect(clippy::cast_possible_truncation, reason = "j / GROUP is 0..=3")]
    (block * GROUP + j % GROUP, 6 - 2 * (j / GROUP) as u32)
}

fn check(rows: usize, cols: usize) -> Result<usize, Error> {
    if cols == 0 || !cols.is_multiple_of(BLOCK) {
        return Err(Error::Shape);
    }
    rows.checked_mul(cols).ok_or(Error::Shape)
}

/// Pack `trits` (`[rows, cols]`, each −1, 0 or +1) and their `scale`: [`packed_len`] bytes.
///
/// # Errors
/// [`Error::Shape`] when `trits` is not `rows · cols` long or `cols` is not a multiple of
/// [`BLOCK`]; [`Error::Code`] on a value that is not −1, 0 or +1.
pub fn pack(trits: &[i8], rows: usize, cols: usize, scale: f32) -> Result<Vec<u8>, Error> {
    let n = check(rows, cols)?;
    if trits.len() != n {
        return Err(Error::Shape);
    }
    let mut out = vec![0u8; packed_len(n)];
    for (bytes, codes) in out[..n / 4].as_chunks_mut::<GROUP>().0.iter_mut().zip(trits.as_chunks::<BLOCK>().0) {
        for (group, run) in codes.as_chunks::<GROUP>().0.iter().enumerate() {
            let shift = 6 - 2 * group;
            for (byte, &t) in bytes.iter_mut().zip(run) {
                if !(-1..=1).contains(&t) {
                    return Err(Error::Code);
                }
                *byte |= (t + 1).cast_unsigned() << shift;
            }
        }
    }
    out[n / 4..n / 4 + 4].copy_from_slice(&scale.to_le_bytes());
    Ok(out)
}

/// The scale an `I2_S` tensor of `rows · cols` weights carries.
///
/// # Errors
/// As [`unpack`], for the shape and the length.
pub fn scale_of(packed: &[u8], rows: usize, cols: usize) -> Result<f32, Error> {
    let n = check(rows, cols)?;
    if packed.len() != packed_len(n) {
        return Err(Error::Shape);
    }
    let at = n / 4;
    Ok(f32::from_le_bytes([packed[at], packed[at + 1], packed[at + 2], packed[at + 3]]))
}

/// Whether every 2-bit code in `codes` is a weight (0, 1 or 2): [`Error::Code`] at the first
/// code 3, which no writer emits and [`unpack`] refuses, but which the integer kernels would
/// read as a weight of +2. A loader runs it once per tensor (codes only, not the scale tail),
/// so every faster kernel may take `code <= 2` as given: a code is 3 exactly when both of its
/// bits are set, tested eight bytes at a time.
///
/// # Errors
/// [`Error::Code`] when any code is 3.
pub fn check_codes(codes: &[u8]) -> Result<(), Error> {
    const LOW: u64 = 0x5555_5555_5555_5555;
    let (words, rest) = codes.as_chunks::<8>();
    let mut bad = words.iter().fold(0u64, |acc, w| {
        let w = u64::from_le_bytes(*w);
        acc | (w & (w >> 1) & LOW)
    });
    for &b in rest {
        bad |= u64::from(b & (b >> 1) & 0x55);
    }
    if bad == 0 { Ok(()) } else { Err(Error::Code) }
}

/// Unpack an `I2_S` tensor: its weights (−1, 0, +1, `[rows, cols]`) and its scale.
///
/// # Errors
/// [`Error::Shape`] when `packed` is not [`packed_len`] bytes for the shape or `cols` is not a
/// multiple of [`BLOCK`]; [`Error::Code`] on a code 3.
pub fn unpack(packed: &[u8], rows: usize, cols: usize) -> Result<(Vec<i8>, f32), Error> {
    let scale = scale_of(packed, rows, cols)?;
    let n = rows * cols;
    let mut trits = vec![0i8; n];
    for (bytes, codes) in packed[..n / 4].as_chunks::<GROUP>().0.iter().zip(trits.as_chunks_mut::<BLOCK>().0) {
        for (group, run) in codes.as_chunks_mut::<GROUP>().0.iter_mut().enumerate() {
            let shift = 6 - 2 * group;
            for (t, &byte) in run.iter_mut().zip(bytes) {
                let code = (byte >> shift) & 3;
                if code == 3 {
                    return Err(Error::Code);
                }
                *t = code.cast_signed() - 1;
            }
        }
    }
    Ok((trits, scale))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trits(n: usize, mut seed: u64) -> Vec<i8> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                i8::try_from((seed >> 33) % 3).unwrap() - 1
            })
            .collect()
    }

    #[test]
    fn the_layout_is_the_reference_readers() {
        // One weight set, the rest zero (code 1): where its two bits land.
        for (i, byte, shift) in [
            (0usize, 0usize, 6u32),
            (31, 31, 6),
            (32, 0, 4),
            (95, 31, 2),
            (96, 0, 0),
            (127, 31, 0),
            (128, 32, 6),
            (300, 64 + 12, 4),
        ] {
            assert_eq!(place(i), (byte, shift), "weight {i}");
            let mut t = vec![0i8; 384];
            t[i] = 1;
            let p = pack(&t, 1, 384, 1.0).unwrap();
            for (at, &b) in p[..96].iter().enumerate() {
                // Zeros are code 1 in each of the four places: 0b01010101.
                let want = if at == byte { (0x55 & !(3 << shift)) | (2 << shift) } else { 0x55 };
                assert_eq!(b, want, "weight {i}, byte {at}");
            }
        }
    }

    #[test]
    fn unpack_is_packs_inverse_and_the_tail_is_the_scale() {
        for (rows, cols) in [(1usize, 128usize), (4, 256), (3, 640), (5, 2560)] {
            let t = trits(rows * cols, 11);
            let scale = 1.218_854_8f32;
            let p = pack(&t, rows, cols, scale).unwrap();
            assert_eq!(p.len(), rows * cols / 4 + 32);
            assert_eq!(&p[rows * cols / 4..rows * cols / 4 + 4], &scale.to_le_bytes());
            assert!(p[rows * cols / 4 + 4..].iter().all(|&b| b == 0), "the padding is zeros");
            assert_eq!(scale_of(&p, rows, cols).unwrap().to_bits(), scale.to_bits());
            let (back, s) = unpack(&p, rows, cols).unwrap();
            assert_eq!(back, t);
            assert_eq!(s.to_bits(), scale.to_bits());
        }
    }

    #[test]
    fn what_is_not_a_tensor_is_refused() {
        let t = trits(256, 3);
        assert_eq!(pack(&t, 2, 100, 1.0), Err(Error::Shape), "a ragged row");
        assert_eq!(pack(&t, 2, 0, 1.0), Err(Error::Shape));
        assert_eq!(pack(&t, 3, 128, 1.0), Err(Error::Shape), "not rows * cols long");
        let mut bad = t.clone();
        bad[200] = 2;
        assert_eq!(pack(&bad, 2, 128, 1.0), Err(Error::Code));
        let mut p = pack(&t, 2, 128, 1.0).unwrap();
        assert_eq!(unpack(&p[1..], 2, 128), Err(Error::Shape), "a byte short");
        p[40] |= 0b0000_1100; // code 3 in the third place
        assert_eq!(unpack(&p, 2, 128), Err(Error::Code));
    }

    #[test]
    fn check_codes_refuses_a_three_anywhere() {
        let p = pack(&[1i8, 0, -1, 1].repeat(96), 3, 128, 0.5).unwrap();
        let codes = &p[..3 * 128 / 4];
        assert_eq!(check_codes(codes), Ok(()));
        assert_eq!(check_codes(&[]), Ok(()));
        assert_eq!(check_codes(&[0b1010_1010; 13]), Ok(()), "every code 2");
        for at in [0usize, 7, 8, 63, 95] {
            for shift in [0u32, 2, 4, 6] {
                let mut bad = codes.to_vec();
                bad[at] |= 3 << shift;
                assert_eq!(check_codes(&bad), Err(Error::Code), "byte {at}, shift {shift}");
            }
        }
    }
}
