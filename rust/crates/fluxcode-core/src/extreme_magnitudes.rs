// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Garry Boyer
//! Overflow-safe numerical routines for subnormal and extreme IEEE-754 float64 magnitudes.
//!
//! Handles blocks whose dynamic range approaches or exceeds `2^1023` (where `max - min` or
//! `sample - anchor` overflows float64), whose quantization step is subnormal (where `2^-e`
//! overflows float64), or whose sample sum overflows float64. Each routine matches the standard
//! IEEE-754 non-fastmath float64 formula wherever that formula does not overflow.

/// Value span at or above which `upper_bound - lower_bound` may overflow float64 (`2^1023`).
pub const WIDE_RANGE: f64 = pow2_exact(1023);

/// Power-of-two exponent below which `2^-e` overflows float64 (requires two-stage scaling).
pub const E_TINY: i16 = -1023;

/// Power-of-two exponent at or above which `sample - anchor` may overflow float64.
pub const E_HUGE: i16 = 1008;

/// Power-of-two exponent at or above which `anchor + q * 2^e` may exceed `DBL_MAX`.
pub const E_WIDE: i16 = 971;

/// Maximum power-of-two exponent magnitude applied in a single scaling pass.
pub const SCALE_LIMIT: i32 = 1000;

/// Largest finite IEEE-754 double-precision value (`f64::MAX`).
pub const DBL_MAX: f64 = f64::MAX;

/// Constructs the exact IEEE-754 float64 value `2^exp` for any `exp` in `[-1074, 1023]`.
///
/// Equivalent to `math.ldexp(1.0, exp)` without FFI overhead, handling both normal
/// (`-1022..=1023`) and subnormal (`-1074..=-1023`) exponents bit-for-bit.
#[inline(always)]
pub const fn pow2_exact(exp: i32) -> f64 {
    if exp >= -1022 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    } else {
        // Subnormal power of two: bit `(exp + 1074)` in the 52-bit significand.
        f64::from_bits(1u64 << ((exp + 1074) as u32))
    }
}

/// Computes `x * 2^exp` with exact IEEE-754 single rounding for all finite, subnormal, infinite,
/// and NaN inputs and arbitrary `i32` exponents.
///
/// Equivalent to C/Python `math.ldexp(x, exp)` without FFI overhead.
#[inline]
pub fn ldexp(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || exp == 0 {
        return x;
    }
    // Reduce large positive/negative exponents in exact normal steps before the final multiply.
    // Stepping by 1023 for exp > 1023 or -1022 for exp < -1074 never double-rounds:
    // - If exp > 1023 and |x| >= 1, x * 2^1023 overflows to ±inf immediately; if |x| < 1,
    //   x * 2^1023 is exact and normal.
    // - If exp < -1074 and |x| < 1, |x| * 2^exp < 2^-1075 so the result is ±0.0 regardless;
    //   if |x| >= 1, x * 2^-1022 is exact and normal.
    if exp > 1023 {
        let clamped = exp.min(3000);
        exp = clamped;
        while exp > 1023 {
            x *= pow2_exact(1023);
            exp -= 1023;
        }
    } else if exp < -1074 {
        let clamped = exp.max(-3000);
        exp = clamped;
        while exp < -1074 {
            x *= pow2_exact(-1022);
            exp += 1022;
        }
    }
    x * pow2_exact(exp)
}

/// Decomposes a non-zero finite float64 into `(mantissa, exponent)` such that
/// `x == mantissa * 2^exponent` with `|mantissa| in [0.5, 1.0)`.
///
/// Returns `(x, 0)` for `±0.0`, `±inf`, and `NaN`, matching C/Python `math.frexp(x)`.
#[inline]
pub fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let mut bits = x.to_bits();
    let mut biased_exp = ((bits >> 52) & 0x7FF) as i32;
    let mut adjust = 0i32;
    if biased_exp == 0 {
        // Subnormal: normalize by multiplying by 2^54 before extracting the biased exponent.
        let norm = x * pow2_exact(54);
        bits = norm.to_bits();
        biased_exp = ((bits >> 52) & 0x7FF) as i32;
        adjust = -54;
    }
    let exp = biased_exp - 1022 + adjust;
    // Replace exponent bits with 1022 (= 2^-1) so |mantissa| lies in [0.5, 1.0).
    let mantissa = f64::from_bits((bits & 0x800F_FFFF_FFFF_FFFF) | (1022u64 << 52));
    (mantissa, exp)
}

/// Computes `(upper_bound - lower_bound) / 2` without intermediate overflow.
#[inline(always)]
pub fn half_range(lower_bound: f64, upper_bound: f64) -> f64 {
    // Halving each endpoint before subtracting keeps the difference finite even near ±DBL_MAX.
    0.5 * upper_bound - 0.5 * lower_bound
}

/// Computes the arithmetic mean of finite samples by dividing each term before summing.
///
/// Fallback used when direct summation overflows float64 to `±inf`.
/// Precondition: `finite_count > 0`.
pub fn mean_by_division(samples: &[f64], finite_count: usize) -> f64 {
    let denom = finite_count as f64;
    let mut accum_mean = 0.0;
    for &sample in samples {
        if sample.is_finite() {
            accum_mean += sample / denom;
        }
    }
    accum_mean.clamp(-DBL_MAX, DBL_MAX)
}

/// Multiplies `samples` by `scale_factor` in a dedicated non-inlined step so the optimizer
/// preserves exact two-stage IEEE-754 rounding without reassociating factors.
#[inline(never)]
fn scaled(samples: &[f64], scale_factor: f64) -> Vec<f64> {
    samples.iter().map(|&x| x * scale_factor).collect()
}

/// Splits scaling by `2^-scale_exp` into two normal power-of-two factors.
///
/// Used when `|scale_exp| > SCALE_LIMIT`, where `2^-scale_exp` would overflow to infinity or
/// underflow to a subnormal. Returns `(scaled_samples, second_factor)` satisfying
/// `scaled_samples * second_factor == samples * 2^-scale_exp`.
pub fn prescale(samples: &[f64], scale_exp: i32) -> (Vec<f64>, f64) {
    // Apply ±SCALE_LIMIT first so both stages use normal powers of two with exact rounding.
    let first_exponent = if scale_exp > 0 {
        -SCALE_LIMIT
    } else {
        SCALE_LIMIT
    };
    let second_factor = pow2_exact(-scale_exp - first_exponent);
    let scaled_samples = scaled(samples, pow2_exact(first_exponent));
    (scaled_samples, second_factor)
}

/// Quantizes samples for large exponents (`quant_exp >= E_HUGE`) where `sample - anchor` may
/// overflow float64.
///
/// Evaluates `floor((sample / 2 - anchor / 2) * 2^(1 - quant_exp) + 0.5)`, producing the same
/// rounded grid indices as `(sample - anchor) * 2^-quant_exp` without overflow.
pub fn quantize_huge_exponent(
    samples: &[f64],
    anchor: f64,
    quant_exp: i16,
    out_quantized: &mut [i32],
) {
    // Compute the difference at half scale where it cannot overflow, then multiply by 2^(1 - e).
    let half_scale_factor = pow2_exact(1 - i32::from(quant_exp));
    let half_anchor = 0.5 * anchor;
    for (&sample, out) in samples.iter().zip(out_quantized.iter_mut()) {
        let half_diff = 0.5 * sample - half_anchor;
        *out = (half_diff * half_scale_factor + 0.5).floor() as i32;
    }
}

/// Dequantizes power-of-two samples when `anchor + q * 2^quant_exp` could exceed `DBL_MAX`
/// (`quant_exp >= E_WIDE`).
///
/// Evaluates the reconstruction at half scale and clamps to `[-DBL_MAX, DBL_MAX]`, while
/// preserving `anchor` verbatim when `q == 0` (in case `anchor` is subnormal).
pub fn dequantize_pow2_wide_exponent(
    quantized_samples: &[i32],
    anchor: f64,
    quant_exp: i16,
    out_samples: &mut [f64],
) {
    // Use half-step 2^(e - 1) and half-anchor so intermediate products stay finite, then double
    // and clamp to ±DBL_MAX. Preserve `anchor` directly at q == 0 in case `anchor` is subnormal.
    let half_step_size = pow2_exact(i32::from(quant_exp) - 1);
    let half_anchor = 0.5 * anchor;
    for (&grid_offset, out) in quantized_samples.iter().zip(out_samples.iter_mut()) {
        let reconstructed = (2.0 * (half_anchor + f64::from(grid_offset) * half_step_size))
            .clamp(-DBL_MAX, DBL_MAX);
        *out = if grid_offset == 0 {
            anchor
        } else {
            reconstructed
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow2_exact_matches_extremes() {
        assert_eq!(pow2_exact(0), 1.0);
        assert_eq!(pow2_exact(1023), 2.0f64.powi(1023));
        assert_eq!(pow2_exact(-1022), f64::MIN_POSITIVE);
        assert_eq!(pow2_exact(-1074), 5e-324);
    }

    #[test]
    fn dequantize_wide_clamps_to_dbl_max_and_preserves_anchor() {
        let mut out = [0.0; 3];
        dequantize_pow2_wide_exponent(&[0, 1, -1], 5e-324, 1023, &mut out);
        assert_eq!(out[0], 5e-324);
        assert_eq!(out[1], 2.0f64.powi(1023));
        assert_eq!(out[2], -2.0f64.powi(1023));

        let mut clamped = [0.0; 2];
        dequantize_pow2_wide_exponent(&[2, -2], 0.0, 1023, &mut clamped);
        assert_eq!(clamped[0], DBL_MAX);
        assert_eq!(clamped[1], -DBL_MAX);
    }

    #[test]
    fn quantize_and_dequantize_extreme_ranges() {
        use crate::decoder::dequantize_pow2;
        use crate::grids::{quantize_power_of_two, snapped_exponent_for_range};

        const TINY: f64 = 5e-324;
        let extremes = [
            (0.0, TINY),
            (0.0, 7.0 * TINY),
            (-3.0 * TINY, 1000.0 * TINY),
            (0.0, pow2_exact(-1010)),
            (1e-300, 1e-300 + 2e-310),
            (-DBL_MAX, DBL_MAX),
            (-DBL_MAX, 0.0),
            (0.0, DBL_MAX),
            (-1e308, 1e308),
            (-pow2_exact(1022), pow2_exact(1022)),
            (1e300, DBL_MAX),
            (-5.0, DBL_MAX),
        ];

        for bits in [1u8, 6, 16] {
            for &(lo, hi) in &extremes {
                let mut x = vec![0.0f64; 64];
                x[0] = lo;
                x[1] = hi;
                for (i, slot) in x.iter_mut().enumerate().skip(2) {
                    let t = (i as f64) / 63.0;
                    *slot = (lo + t * hi - t * lo).clamp(lo, hi);
                }
                let e = snapped_exponent_for_range(lo, hi, bits);
                let mut q = vec![0i32; x.len()];
                let anchor = quantize_power_of_two(&x, lo, hi, e, &mut q);
                assert_eq!(q[0], 0, "lo={lo:e} hi={hi:e} bits={bits} e={e}");
                assert!(
                    q.iter().all(|&v| (0..65_536).contains(&v)),
                    "q out of 16-bit range for lo={lo:e} hi={hi:e} bits={bits} e={e}"
                );
                let mut y = vec![0.0f64; x.len()];
                dequantize_pow2(&q, anchor, e, &mut y);
                assert!(y.iter().all(|v| v.is_finite()));
                // Compare at half scale so |y - x| never overflows near ±DBL_MAX.
                let quarter_step = ldexp(1.0, i32::from(e) - 2);
                for (&xi, &yi) in x.iter().zip(&y) {
                    let half_err = (0.5 * yi - 0.5 * xi).abs();
                    assert!(
                        half_err <= quarter_step * (1.0 + 1e-12) + TINY,
                        "lo={lo:e} hi={hi:e} bits={bits} e={e}: half_err={half_err:e} > {quarter_step:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn wide_dequantize_matches_plain_where_finite() {
        const TINY: f64 = 5e-324;
        let anchors = [-DBL_MAX, -1e300, -TINY, 0.0, 3.0 * TINY, 1e200];
        let mut q = vec![0i32; 512];
        for (i, slot) in q.iter_mut().enumerate().skip(1) {
            *slot = ((i * 127) % 65_536) as i32;
        }
        for e in [E_WIDE, 1000, 1007] {
            let step = pow2_exact(i32::from(e));
            for &lo in &anchors {
                let mut y = vec![0.0f64; q.len()];
                dequantize_pow2_wide_exponent(&q, lo, e, &mut y);
                for (&qi, &yi) in q.iter().zip(&y) {
                    let plain = lo + f64::from(qi) * step;
                    if plain.is_finite() {
                        assert_eq!(yi.to_bits(), plain.to_bits(), "e={e} lo={lo:e} q={qi}");
                    } else {
                        assert_eq!(yi, DBL_MAX, "e={e} lo={lo:e} q={qi}");
                    }
                }
            }
        }
    }

    #[test]
    fn ldexp_frexp_and_mean_by_division_extremes() {
        for &val in &[5e-324, f64::MIN_POSITIVE, -1.5, 42.25, DBL_MAX, -DBL_MAX] {
            let (m, e) = frexp(val);
            assert!(m.abs() >= 0.5 && m.abs() < 1.0);
            assert_eq!(ldexp(m, e).to_bits(), val.to_bits());
        }
        let huge = vec![1e308; 1000];
        let mean = mean_by_division(&huge, huge.len());
        assert!((mean - 1e308).abs() / 1e308 < 1e-12);
    }
}
