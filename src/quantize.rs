use libm::roundf;
use nalgebra::Scalar;
use num_traits::Bounded;
use simba::scalar::{SubsetOf, SupersetOf};

/// Represents the trait to constrain a type to be quantized.
pub trait Quantized: Scalar + Copy + Ord + Bounded + SubsetOf<i32> + SubsetOf<f32> {}
impl<T: Scalar + Copy + Ord + Bounded + SubsetOf<i32> + SubsetOf<f32>> Quantized for T {}

/// Performs quantization on the given floating-point input.
///
/// # Arguments
/// * `input` - The input value to quantize
/// * `scale` - The quantization scale
/// * `zero_point` - The quantization zero point
///
pub fn quantize<T: Quantized>(input: f32, scale: f32, zero_point: T) -> T {
    roundf(input / scale + f32::from_subset(&zero_point)).to_subset_unchecked()
}

/// Performs dequantization on the given integer input.
///
/// # Arguments
/// * `input` - The input value to dequantize
/// * `scale` - The quantization scale
/// * `zero_point` - The quantization zero point
///
pub fn dequantize<T: Quantized>(input: T, scale: f32, zero_point: T) -> f32 {
    scale * (f32::from_subset(&input) - f32::from_subset(&zero_point))
}

/// Rounds an already-scaled floating-point accumulator to the nearest integer
/// (ties away from zero) and narrows it to the quantized type, saturating to the
/// representable range as TFLite does.
///
/// This is the requantization tail shared by every quantized kernel. It avoids
/// `libm::roundf`, which is a full software routine on targets without an FPU
/// (e.g. Cortex-M0/M3, AVR, Xtensa LX6): adding `±0.5` and letting the `f32 -> T`
/// cast truncate toward zero yields round-half-away-from-zero in a couple of
/// instructions. The cast saturates, preserving the int8/uint8 clamping that the
/// previous `roundf` + unchecked conversion relied on.
#[inline(always)]
pub fn requantize<T: Quantized>(value: f32) -> T {
    T::from_superset_unchecked(&(value + 0.5_f32.copysign(value)))
}

/// Clamps an `i32` accumulator to the representable range of the quantized type
/// and narrows it, using only integer arithmetic. This is the integer counterpart
/// of [`requantize`]'s saturating `f32 -> T` cast: it performs the int8/uint8
/// clamping that the integer requantization tail relies on without touching the
/// FPU, which matters on targets where float conversions are software routines.
#[inline(always)]
pub fn saturating_cast<T: Quantized>(value: i32) -> T {
    let min = i32::from_subset(&T::min_value());
    let max = i32::from_subset(&T::max_value());
    T::from_superset_unchecked(&value.clamp(min, max))
}

/// Computes `round(x * multiplier * 2^shift)` using only integer arithmetic,
/// where `multiplier` is a Q0.31 fixed-point fraction in `[2^30, 2^31)` and
/// `shift` is the accompanying power-of-two exponent (positive = left shift,
/// negative = right shift). This mirrors TFLite's `MultiplyByQuantizedMultiplier`
/// (gemmlowp fixed-point), so the integer requantization path matches the
/// reference quantized kernels bit-for-bit. The `(multiplier, shift)` pair is
/// produced at compile time from the float requantization scale by the macro's
/// `quantize_multiplier`.
#[inline(always)]
pub fn multiply_by_quantized_multiplier(x: i32, multiplier: i32, shift: i32) -> i32 {
    let left_shift = if shift > 0 { shift } else { 0 };
    let right_shift = if shift > 0 { 0 } else { -shift };
    rounding_divide_by_pot(
        saturating_rounding_doubling_high_mul(x * (1 << left_shift), multiplier),
        right_shift,
    )
}

/// Returns the high 32 bits of the doubled 64-bit product of two Q0.31 values,
/// with rounding and saturation (gemmlowp's `SaturatingRoundingDoublingHighMul`).
#[inline(always)]
fn saturating_rounding_doubling_high_mul(a: i32, b: i32) -> i32 {
    if a == i32::MIN && b == i32::MIN {
        return i32::MAX;
    }
    let ab = i64::from(a) * i64::from(b);
    let nudge: i64 = if ab >= 0 { 1 << 30 } else { 1 - (1 << 30) };
    ((ab + nudge) / (1i64 << 31)) as i32
}

/// Divides by `2^exponent` with round-half-up semantics (gemmlowp's
/// `RoundingDivideByPOT`).
#[inline(always)]
fn rounding_divide_by_pot(x: i32, exponent: i32) -> i32 {
    if exponent == 0 {
        return x;
    }
    let mask = (1i32 << exponent).wrapping_sub(1); // exponent 31: i32::MAX, as release wraps
    let remainder = x & mask;
    let threshold = (mask >> 1) + i32::from(x < 0);
    (x >> exponent) + i32::from(remainder > threshold)
}

/// Requantization of a layer's i32 accumulators to `T`, per output channel, with everything
/// that does not depend on the accumulator folded once per layer: the bias and the input
/// zero-point correction, the multiplier, the shifts, the output zero point and the fused
/// activation as one clamp. Same result as [`multiply_by_quantized_multiplier`], plus the
/// output zero point, [`saturating_cast`] and the activation.
pub struct Requant<const N: usize> {
    ch: [Channel; N],
    /// Every channel takes the fast path for any accumulator the layer can produce.
    all_fast: bool,
    output_zero_point: i32,
    low: i32,
    high: i32,
}

/// One channel's constants, together: one base pointer and small offsets reach them all
/// (as separate arrays each field needed its own address computation).
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Channel {
    offset: i32,
    /// `offset`'s sign: with it, an i64 the SIMD dot loads into its accumulator.
    offset_hi: i32,
    multiplier: i32,
    /// TFLite's shift: left if positive, right if negative.
    shift: i32,
    /// The fast path's bound on `|acc + offset|`: 2^29, or 0 when the shift rules it out.
    limit: u32,
    /// The fast path's rounding bias 2^e + 1 and final shift e + 1, e = -shift.
    bias: i32,
    fast_shift: u32,
}

// `Requant::fast_xtensa` and `crate::simd::Requantize` read the records by offset.
const _: () = assert!(
    size_of::<Channel>() == 32
        && core::mem::offset_of!(Channel, offset) == 0
        && core::mem::offset_of!(Channel, offset_hi) == 4
        && core::mem::offset_of!(Channel, multiplier) == 8
        && core::mem::offset_of!(Channel, bias) == 20
        && core::mem::offset_of!(Channel, fast_shift) == 24
);

impl<const N: usize> Requant<N> {
    /// `offset[c]` is added to channel `c`'s accumulator first (bias minus the input
    /// zero-point term); `multiplier`/`shift` hold one value per channel or one for all.
    /// `taps` is the products per accumulator (kernel area times input channels).
    pub fn new<T: Quantized>(
        offset: [i32; N],
        taps: usize,
        multiplier: &[i32],
        shift: &[i32],
        output_zero_point: T,
        activation: crate::activation::FusedActivation,
        relu6_max: T,
    ) -> Self {
        use crate::activation::FusedActivation;
        let per_channel = |v: &[i32], c: usize| v.get(c).copied().unwrap_or(v[0]);
        let zero_point = i32::from_subset(&output_zero_point);
        let (min, max) = (i32::from_subset(&T::min_value()), i32::from_subset(&T::max_value()));
        let (low, high) = match activation {
            FusedActivation::None => (min, max),
            FusedActivation::Relu => (zero_point, max),
            FusedActivation::Relu6 => (zero_point, max.min(i32::from_subset(&relu6_max))),
        };
        let ch = core::array::from_fn(|c| {
            let (multiplier, shift) = (per_channel(multiplier, c), per_channel(shift, c));
            let e = -shift;
            let fast = (1..=29).contains(&e);
            Channel {
                offset: offset[c],
                offset_hi: offset[c] >> 31,
                multiplier,
                shift,
                limit: if fast { 1 << 29 } else { 0 },
                bias: if fast { (1 << e) + 1 } else { 0 },
                fast_shift: if fast { e as u32 + 1 } else { 0 },
            }
        });
        // |acc| <= taps * 2^16 (a product of two 8-bit values stays below 2^16).
        let acc_bound = (taps as i64) << 16;
        let all_fast = ch
            .iter()
            .all(|c: &Channel| c.limit != 0 && acc_bound + i64::from(c.offset).abs() < 1 << 29);
        Self { ch, all_fast, output_zero_point: zero_point, low, high }

    }

    /// Channel `c`'s output for accumulator `acc`.
    #[inline(always)]
    pub fn apply<T: Quantized>(&self, c: usize, acc: i32) -> T {
        let ch = &self.ch[c];
        let x = acc + ch.offset;
        let y = if x.unsigned_abs() < ch.limit { fast(ch, x) } else { requant_exact(x, ch.multiplier, ch.shift) };
        self.finish(y)
    }

    /// One pixel: every channel's output. When the layer's accumulator bound keeps every
    /// channel in the fast path's range, no per-output range check.
    #[inline(always)]
    pub fn apply_all<T: Quantized>(&self, acc: &[i32; N]) -> [T; N] {
        #[cfg(all(feature = "simd", target_arch = "xtensa"))]
        if self.all_fast && size_of::<T>() == 1 && N > 0 {
            return self.fast_xtensa(acc);
        }
        if self.all_fast {
            core::array::from_fn(|c| self.finish(fast(&self.ch[c], acc[c] + self.ch[c].offset)))
        } else {
            core::array::from_fn(|c| self.apply(c, acc[c]))
        }
    }

    /// The all-fast loop of [`Requant::apply_all`], scheduled by hand: LLVM's version took 41
    /// cycles an output (address arithmetic, loads and the multiply used at once). Same
    /// formula as [`fast`], then the zero point, the clamp and a byte store.
    #[cfg(all(feature = "simd", target_arch = "xtensa"))]
    #[inline(always)]
    fn fast_xtensa<T: Quantized>(&self, acc: &[i32; N]) -> [T; N] {
        let mut out = core::mem::MaybeUninit::<[T; N]>::uninit();
        // SAFETY: reads N accumulators and N channel records (32 bytes each: offset at 0,
        // multiplier 8, bias 20, fast_shift 24), writes N bytes to `out`, which is N one-byte
        // T (the caller checked the size): all of it. The clamp keeps every value within T,
        // and its low byte is the T. LOOPNEZ: see `crate::simd`, nothing else loops in here.
        unsafe {
            core::arch::asm!(
                "loopnez {n}, 2f",
                "l32i.n {x}, {acc}, 0",
                "l32i.n {t}, {ch}, 0",
                "l32i.n {m}, {ch}, 8",
                "l32i {b}, {ch}, 20",
                "add.n {x}, {x}, {t}",
                "l32i {t}, {ch}, 24",
                "slli {x}, {x}, 2",
                "mulsh {x}, {x}, {m}",
                "ssr {t}",
                "addi.n {acc}, {acc}, 4",
                "addi {ch}, {ch}, 32",
                "srai {m}, {x}, 31",
                "add.n {x}, {x}, {b}",
                "addx2 {x}, {m}, {x}",
                "sra {x}, {x}",
                "add.n {x}, {x}, {zp}",
                "max {x}, {x}, {low}",
                "min {x}, {x}, {high}",
                "s8i {x}, {out}, 0",
                "addi.n {out}, {out}, 1",
                "2:",
                n = in(reg) N,
                acc = inout(reg) acc.as_ptr() => _,
                ch = inout(reg) self.ch.as_ptr() => _,
                out = inout(reg) out.as_mut_ptr() as *mut u8 => _,
                zp = in(reg) self.output_zero_point,
                low = in(reg) self.low,
                high = in(reg) self.high,
                x = out(reg) _,
                t = out(reg) _,
                m = out(reg) _,
                b = out(reg) _,
                options(nostack),
            );
            out.assume_init()
        }
    }

    /// For [`crate::simd::Requantize`]: the channel records, zero point, low and high, when
    /// every channel takes the fast path.
    #[inline(always)]
    pub fn fused(&self) -> Option<(*const i32, i32, i32, i32)> {
        self.all_fast.then_some((self.ch.as_ptr().cast(), self.output_zero_point, self.low, self.high))
    }

    #[inline(always)]
    fn finish<T: Quantized>(&self, y: i32) -> T {
        T::from_superset_unchecked(&(y + self.output_zero_point).max(self.low).min(self.high))
    }
}

/// TFLite's two roundings with one multiply, exact for |x| < 2^29, no left shift and
/// 1 <= e <= 29 (e = -shift). Its doubling high multiply is floor((x * m + 2^30) / 2^31) =
/// floor((F + 1) / 2) with F = floor(x * m / 2^30), the high word of (4x) * m. Its rounding
/// divide by 2^e (ties away from zero) is floor((d + 2^(e-1) - [d < 0]) / 2^e). Nested floors
/// merge: y = floor((F + 1 + 2^e - 2 [F + 1 < 0]) / 2^(e+1)). [F < 0] may stand for
/// [F + 1 < 0]: they differ only at F = -1, where both give 0 (0 <= 2^e - 2 < 2^(e+1)). So
/// `bias` = 2^e + 1, and no overflow in range.
#[inline(always)]
fn fast(ch: &Channel, x: i32) -> i32 {
    let f = ((i64::from(x << 2) * i64::from(ch.multiplier)) >> 32) as i32;
    (f + 2 * (f >> 31) + ch.bias) >> ch.fast_shift
}

/// [`Requant::apply`] outside its fast path's range (never, for the int8 layers seen so far).
#[cold]
#[inline(never)]
fn requant_exact(x: i32, multiplier: i32, shift: i32) -> i32 {
    multiply_by_quantized_multiplier(x, multiplier, shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requant_matches_multiply_by_quantized_multiplier() {
        use crate::activation::FusedActivation;
        let mut x: u32 = 1;
        let mut next = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            x as i32
        };
        for i in 0..200_000 {
            let (multiplier, shift) = quantize_multiplier_for_test(next());
            // extremes too: accumulators near the i32 limits
            let acc = if i % 10 == 0 { next() } else { next() >> (next() as u32 % 24) };
            let (offset, zero_point) = (next() >> 16, (next() >> 24) as i8);
            // the reference overflows (UB in TFLite) when acc + offset, shifted left, leaves i32
            if acc.checked_add(offset).and_then(|v| v.checked_mul(1 << shift.max(0))).is_none() {
                continue;
            }
            let rq = Requant::<1>::new([offset], 1, &[multiplier], &[shift], zero_point, FusedActivation::Relu, 0i8);
            let want = saturating_cast::<i8>(
                multiply_by_quantized_multiplier(acc + offset, multiplier, shift) + i32::from(zero_point),
            )
            .max(zero_point);
            assert_eq!(rq.apply::<i8>(0, acc), want);
            // apply_all, fast throughout when the layer's bound allows (288 taps: a 3x3x32 conv)
            let rq = Requant::<1>::new([offset], 288, &[multiplier], &[shift], zero_point, FusedActivation::Relu, 0i8);
            let small = acc % (288 << 14);
            assert_eq!(rq.apply_all::<i8>(&[small]), [rq.apply::<i8>(0, small)]);
        }
    }

    #[test]
    fn requant_fast_at_f_minus_one() {
        use crate::activation::FusedActivation;
        // x = -1, m = 2^30 gives F = -1, the one value where `fast` uses [F < 0] for [F + 1 < 0]
        for shift in -29..=-1 {
            let rq = Requant::<1>::new([0], 1, &[1 << 30], &[shift], 0i8, FusedActivation::None, 0i8);
            assert_eq!(rq.apply::<i8>(0, -1), saturating_cast::<i8>(multiply_by_quantized_multiplier(-1, 1 << 30, shift)));
        }
    }

    /// A Q0.31 multiplier in [2^30, 2^31) and a shift in -31..=2, as the macro produces.
    fn quantize_multiplier_for_test(r: i32) -> (i32, i32) {
        ((1 << 30) + (r as u32 >> 2) as i32 % (1 << 30), (r % 34).abs() - 31)
    }

    const VALUE: f32 = 1.;
    const SCALE: f32 = 0.2;
    const ZERO_POINT: i8 = 3;
    const VALUE_QUANTIZED: i8 = 8;
    const VALUE_DEQUANTIZED: f32 = 1.;

    #[test]
    fn quantize_value() {
        assert_eq!(quantize(VALUE, SCALE, ZERO_POINT), VALUE_QUANTIZED);
    }

    #[test]
    fn dequantize_value() {
        assert_eq!(
            dequantize(VALUE_QUANTIZED, SCALE, ZERO_POINT),
            VALUE_DEQUANTIZED
        );
    }

    #[test]
    fn saturating_cast_clamps_to_range() {
        assert_eq!(saturating_cast::<i8>(5), 5);
        assert_eq!(saturating_cast::<i8>(200), 127);
        assert_eq!(saturating_cast::<i8>(-200), -128);
        assert_eq!(saturating_cast::<u8>(-5), 0);
        assert_eq!(saturating_cast::<u8>(300), 255);
    }

    #[test]
    fn multiply_by_quantized_multiplier_matches_reference() {
        // (multiplier, shift) pairs as produced by `quantize_multiplier`:
        //   M = 1.00 -> (2^30,  1)   M = 0.50 -> (2^30,  0)   M = 0.25 -> (2^30, -1)
        const HALF: i32 = 1 << 30;
        assert_eq!(multiply_by_quantized_multiplier(4, HALF, 1), 4); // 4 * 1.00
        assert_eq!(multiply_by_quantized_multiplier(3, HALF, 1), 3);
        assert_eq!(multiply_by_quantized_multiplier(4, HALF, 0), 2); // 4 * 0.50
        assert_eq!(multiply_by_quantized_multiplier(8, HALF, -1), 2); // 8 * 0.25
                                                                      // Round half up toward positive infinity.
        assert_eq!(multiply_by_quantized_multiplier(3, HALF, 0), 2); // 1.5 -> 2
        assert_eq!(multiply_by_quantized_multiplier(-3, HALF, 0), -1); // -1.5 -> -1
    }
}
