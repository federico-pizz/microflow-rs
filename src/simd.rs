//! Multiply-accumulate of int8 runs: the inner loop of conv. On the ESP32-S3 (target feature
//! `esp32s3ops`) `i8` uses the PIE SIMD unit, 16 multiply-adds per instruction; elsewhere,
//! and for `u8`, a scalar loop. Both give the same i32.

use simba::scalar::{SubsetOf, SupersetOf};

/// 16-byte aligned storage, for runs the SIMD path reads.
#[derive(Copy, Clone)]
#[repr(C, align(16))]
pub struct Aligned16<X>(pub X);

/// Whether `p` is 16-byte aligned.
#[inline(always)]
pub fn aligned16<T>(p: *const T) -> bool {
    p as usize % 16 == 0
}

pub trait Mac: Copy + SubsetOf<i32> {
    /// Whether [`Mac::mac_simd`] is available on this target.
    const SIMD: bool = false;

    /// `sum_k sum_r cols[k][r] . filter[k * rows + r]`, with `rows = cols[k].len()`: runs of
    /// pixels of C channels. C is a constant so the channel loop has a fixed length (over
    /// flattened runs of runtime length it ran 0.7-0.8x the old kernel for 15-33 channels).
    #[inline(always)]
    fn mac<const C: usize>(cols: &[&[[Self; C]]], filter: &[[Self; C]]) -> i32 {
        let rows = cols[0].len();
        cols.iter()
            .zip(filter.chunks_exact(rows))
            .map(|(col, f)| {
                col.iter()
                    .zip(f)
                    .map(|(x, w)| {
                        x.iter()
                            .zip(w)
                            .map(|(a, b)| i32::from_subset(a) * i32::from_subset(b))
                            .sum::<i32>()
                    })
                    .sum::<i32>()
            })
            .sum()
    }

    /// [`Mac::mac`] on the SIMD unit for consecutive filters: `out[b]` is the dot of `cols`
    /// with the filter starting `b * (cols.len() * n + skip)` elements after `filters`.
    ///
    /// # Safety
    /// Only when [`Mac::SIMD`]. `cols` and `out` hold at least one element; each column
    /// points to `n` readable bytes, each filter to `cols.len() * n`; all 16-byte aligned; `n`
    /// a positive multiple of 16, `skip` of 16 too.
    #[inline(always)]
    unsafe fn mac_simd(_cols: &[*const Self], _n: usize, _filters: *const Self, _skip: usize, _out: &mut [i32]) {
        unreachable!()
    }

    /// `out[l] = max_t taps[t][offset + l]` for the 16 lanes `l` (max pool).
    ///
    /// # Safety
    /// Only when [`Mac::SIMD`]. `taps` holds at least one pointer; every `taps[t] + offset`
    /// and `out` address 16 readable (writable), 16-byte aligned bytes.
    #[inline(always)]
    unsafe fn max_lanes(_taps: &[*const Self], _offset: usize, _out: *mut Self) {
        unreachable!()
    }

    /// Depthwise lanes: `out[l] = sum_t taps[t][offset + l] * w[t * w_stride + l]` for the 16
    /// lanes `l`, on the SIMD unit's 16-lane accumulator.
    ///
    /// # Safety
    /// Only when [`Mac::SIMD`]. `taps` holds 1 to 25 pointers (each lane stays within 20
    /// bits); every `taps[t] + offset` and `w + t * w_stride` addresses 16 readable, 16-byte
    /// aligned bytes.
    #[inline(always)]
    unsafe fn mac_lanes(
        _taps: &[*const Self],
        _offset: usize,
        _w: *const Self,
        _w_stride: usize,
        _out: &mut [i32; 16],
    ) {
        unreachable!()
    }
}

/// The 16 lanes of a raw QACC dump, as little-endian 32-bit words: QACC_L (lanes 0..8) in
/// words 0..5, QACC_H (lanes 8..16) in words 8..13, each lane a signed 20-bit field at bit
/// 20 * lane of its half. Constant shifts only (a generic per-lane loop costs ~30 cycles a lane).
#[inline(always)]
pub fn qacc_lanes(raw: &[u32; 16], out: &mut [i32]) {
    // Sign-extends the low 20 bits.
    let s20 = |x: u32| ((x << 12) as i32) >> 12;
    for (half, o) in [0usize, 8].into_iter().zip(out.chunks_exact_mut(8)) {
        let w = &raw[half..half + 5];
        o[0] = s20(w[0]);
        o[1] = s20((w[0] >> 20) | (w[1] << 12));
        o[2] = s20(w[1] >> 8);
        o[3] = s20((w[1] >> 28) | (w[2] << 4));
        o[4] = s20((w[2] >> 16) | (w[3] << 16));
        o[5] = s20(w[3] >> 4);
        o[6] = s20((w[3] >> 24) | (w[4] << 8));
        o[7] = (w[4] as i32) >> 12;
    }
}

impl Mac for u8 {}

impl Mac for i8 {
    const SIMD: bool = cfg!(all(target_arch = "xtensa", target_feature = "esp32s3ops"));

    #[cfg(all(target_arch = "xtensa", target_feature = "esp32s3ops"))]
    #[inline(always)]
    unsafe fn mac_simd(cols: &[*const i8], n: usize, filters: *const i8, skip: usize, out: &mut [i32]) {
        // One block for all filters, so the per-output cost is a few instructions. Per
        // filter: ACCX (40-bit) is zeroed, accumulates every column's 16-lane products, and is
        // read (saturated to 32 bits, no shift) into `out`. Per column: the first chunks
        // load, then a zero-overhead loop multiplies each chunk while loading the next (the
        // fused multiply-add-load), so no multiply waits on its loads: about 3 cycles per
        // chunk instead of 8 (device/src/bin/bench_simd.rs). The filter pointer runs through
        // the filters, `skip` bytes jumped after each. LOOPNEZ uses the one hardware loop:
        // safe because rustc emits none for this target (none in the e2e build) and the
        // exception handler saves LBEG/LEND/LCOUNT. The column count is 0 after its loop:
        // the srs shift register.
        // From 4 chunks a column, two chunks are in flight (q0/q1, q2/q3), so no multiply uses
        // a register loaded by the instruction just before it: N1 -8.4 ms, its 32/64-channel
        // convs -7%. Shorter columns keep one pair (two pairs made 2-3 chunk columns 3-6% slower).
        macro_rules! dot {
            ($more:expr, $($column:literal),+) => {
                unsafe {
                    core::arch::asm!(
                        "1:",
                        "ee.zero.accx",
                        "mov.n {cp}, {cols}",
                        "mov.n {k}, {ncols}",
                        "2:",
                        "l32i.n {a}, {cp}, 0",
                        "addi.n {cp}, {cp}, 4",
                        $($column),+,
                        "addi.n {k}, {k}, -1",
                        "bnez {k}, 2b",
                        "ee.srs.accx {a}, {k}, 0",
                        "s32i.n {a}, {o}, 0",
                        "addi.n {o}, {o}, 4",
                        "add.n {f}, {f}, {skip}",
                        "addi.n {b}, {b}, -1",
                        "bnez {b}, 1b",
                        cols = in(reg) cols.as_ptr(),
                        ncols = in(reg) cols.len(),
                        more = in(reg) $more,
                        skip = in(reg) skip,
                        cp = out(reg) _,
                        k = out(reg) _,
                        f = inout(reg) filters => _,
                        a = out(reg) _,
                        o = inout(reg) out.as_mut_ptr() => _,
                        b = inout(reg) out.len() => _,
                        options(nostack),
                    )
                }
            };
        }
        let chunks = n / 16;
        if chunks >= 4 && chunks % 2 == 0 {
            dot!(
                (chunks - 2) / 2,
                "ee.vld.128.ip q0, {a}, 16",
                "ee.vld.128.ip q1, {f}, 16",
                "ee.vld.128.ip q2, {a}, 16",
                "ee.vld.128.ip q3, {f}, 16",
                "loopnez {more}, 3f",
                "ee.vmulas.s8.accx.ld.ip q0, {a}, 16, q0, q1",
                "ee.vld.128.ip q1, {f}, 16",
                "ee.vmulas.s8.accx.ld.ip q2, {a}, 16, q2, q3",
                "ee.vld.128.ip q3, {f}, 16",
                "3:",
                "ee.vmulas.s8.accx q0, q1",
                "ee.vmulas.s8.accx q2, q3"
            );
        } else if chunks >= 5 {
            // Odd: the pairs loop, then one more chunk loads while the last three multiply.
            dot!(
                (chunks - 3) / 2,
                "ee.vld.128.ip q0, {a}, 16",
                "ee.vld.128.ip q1, {f}, 16",
                "ee.vld.128.ip q2, {a}, 16",
                "ee.vld.128.ip q3, {f}, 16",
                "loopnez {more}, 3f",
                "ee.vmulas.s8.accx.ld.ip q0, {a}, 16, q0, q1",
                "ee.vld.128.ip q1, {f}, 16",
                "ee.vmulas.s8.accx.ld.ip q2, {a}, 16, q2, q3",
                "ee.vld.128.ip q3, {f}, 16",
                "3:",
                "ee.vmulas.s8.accx.ld.ip q0, {a}, 16, q0, q1",
                "ee.vld.128.ip q1, {f}, 16",
                "ee.vmulas.s8.accx q2, q3",
                "ee.vmulas.s8.accx q0, q1"
            );
        } else {
            dot!(
                chunks - 1,
                "ee.vld.128.ip q0, {a}, 16",
                "ee.vld.128.ip q1, {f}, 16",
                "loopnez {more}, 3f",
                "ee.vmulas.s8.accx.ld.ip q0, {a}, 16, q0, q1",
                "ee.vld.128.ip q1, {f}, 16",
                "3:",
                "ee.vmulas.s8.accx q0, q1"
            );
        }
    }

    #[cfg(all(target_arch = "xtensa", target_feature = "esp32s3ops"))]
    #[inline(always)]
    unsafe fn max_lanes(taps: &[*const i8], offset: usize, out: *mut i8) {
        // Signed 16-lane max over the taps, then one store.
        unsafe {
            core::arch::asm!(
                "l32i.n {a}, {tp}, 0",
                "add.n {a}, {a}, {off}",
                "ee.vld.128.ip q0, {a}, 0",
                "loopnez {more}, 2f",
                "l32i.n {a}, {tp}, 4",
                "addi.n {tp}, {tp}, 4",
                "add.n {a}, {a}, {off}",
                "ee.vld.128.ip q1, {a}, 0",
                "ee.vmax.s8 q0, q0, q1",
                "2:",
                "ee.vst.128.ip q0, {o}, 0",
                tp = inout(reg) taps.as_ptr() => _,
                more = in(reg) taps.len() - 1,
                off = in(reg) offset,
                a = out(reg) _,
                o = inout(reg) out => _,
                options(nostack),
            );
        }
    }

    #[cfg(all(target_arch = "xtensa", target_feature = "esp32s3ops"))]
    #[inline(always)]
    unsafe fn mac_lanes(taps: &[*const i8], offset: usize, w: *const i8, w_stride: usize, out: &mut [i32; 16]) {
        let mut raw = Aligned16([0u32; 16]);
        // QACC (16 lanes of 20 bits) is zeroed, accumulates one 16-lane product per tap, and
        // is stored raw within this one block; the lanes are unpacked below. Pipelined as in
        // `mac_simd`: each tap's multiply-add loads the next tap's weights in its own slot and
        // the next tap's input loads beside it (same hardware-loop note).
        unsafe {
            core::arch::asm!(
                "ee.zero.qacc",
                "l32i.n {a}, {tp}, 0",
                "add.n {a}, {a}, {off}",
                "ee.vld.128.ip q0, {a}, 0",
                "ee.vld.128.xp q1, {w}, {ws}",
                "loopnez {more}, 2f",
                "l32i.n {a}, {tp}, 4",
                "addi.n {tp}, {tp}, 4",
                "add.n {a}, {a}, {off}",
                "ee.vmulas.s8.qacc.ld.xp q1, {w}, {ws}, q0, q1",
                "ee.vld.128.ip q0, {a}, 0",
                "2:",
                "ee.vmulas.s8.qacc q0, q1",
                "ee.st.qacc_l.l.128.ip {o}, 16",
                "ee.st.qacc_l.h.32.ip {o}, 16",
                "ee.st.qacc_h.l.128.ip {o}, 16",
                "ee.st.qacc_h.h.32.ip {o}, 0",
                tp = inout(reg) taps.as_ptr() => _,
                more = in(reg) taps.len() - 1,
                off = in(reg) offset,
                w = inout(reg) w => _,
                ws = in(reg) w_stride,
                a = out(reg) _,
                o = inout(reg) raw.0.as_mut_ptr() => _,
                options(nostack),
            );
        }
        qacc_lanes(&raw.0, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qacc_lanes_reads_signed_20_bit_fields() {
        let lanes: [i32; 16] = core::array::from_fn(|l| (l as i32 - 8) * 37_001);
        let mut raw = [0u32; 16];
        for (l, v) in lanes.iter().enumerate() {
            let (base, local) = if l < 8 { (0, l) } else { (8, l - 8) };
            let bits = (*v as u32 & 0xF_FFFF) as u64;
            for b in 0..20 {
                if bits >> b & 1 == 1 {
                    let bit = local * 20 + b;
                    raw[base + bit / 32] |= 1 << (bit % 32);
                }
            }
        }
        raw[5] = 0xDEAD_BEEF; // past QACC_L's 160 bits: must not matter
        let mut got = [0i32; 16];
        qacc_lanes(&raw, &mut got);
        assert_eq!(got, lanes);
    }

    #[test]
    fn mac_sums_columns() {
        // two columns of two 3-channel pixels; filter column-major (column 0's pixels first)
        let filter = [[1i8, 1, 1], [-1, 2, 3], [0, 1, 0], [2, 0, -1]];
        // column 0: (1 - 2 + 3) + (-4 + 10 + 0) = 8; column 1: (0 + 7 + 0) + (2 + 0 - 1) = 8
        assert_eq!(i8::mac(&[&[[1, -2, 3], [4, 5, 0]], &[[9, 7, 9], [1, 3, 1]]], &filter), 16);
    }
}
