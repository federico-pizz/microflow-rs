use core::array;

use simba::scalar::SupersetOf;

use crate::activation::{relu, relu6, FusedActivation};
use crate::buffer::Buffer2D;
use crate::ops::{fill_pixels, fill_pixels_in_place};
use crate::quantize::{multiply_by_quantized_multiplier, quantize, saturating_cast, Quantized, Requant};
use crate::simd::{aligned16, Aligned16, Mac};
#[cfg(feature = "simd")]
use crate::simd::{Requantize, Seg};
use crate::tensor::{same_pad_before, Tensor4D, TensorView, TensorViewPadding};

pub struct Conv2DOptions {
    pub fused_activation: FusedActivation,
    pub view_padding: TensorViewPadding,
    pub strides: (usize, usize),
}

/// Performs the Conv2D operation.
/// Returns a 4-dimensional output tensor containing the result of the operation.
///
/// # Arguments
/// * `input` - The 4-dimensional input tensor
/// * `filters` - The 4-dimensional tensor representing the filters of the operator
/// * `output_scale` - The scale of the resulting output tensor
/// * `output_zero_point` - The zero point of the resulting output tensor
/// * `options` - Operator's options as an [`Conv2DOptions`] struct
/// * `constants` - Constant values coming from the pre-processing phase
///
#[inline(always)]
pub fn conv_2d<
    // `Sync` lets the per-pixel closure (which borrows only the immutable input,
    // filters and constants) be shared across the two cores under `multicore`.
    // All instantiated quantized types (`i8`, `u8`) are `Sync`, so this does not
    // restrict callers.
    T: Quantized + Sync + Mac,
    const INPUT_ROWS: usize,
    const INPUT_COLS: usize,
    const INPUT_CHANS: usize,
    const FILTERS_BATCHES: usize,
    const FILTERS_ROWS: usize,
    const FILTERS_COLS: usize,
    const FILTERS_QUANTS: usize,
    const OUTPUT_ROWS: usize,
    const OUTPUT_COLS: usize,
>(
    input: Tensor4D<T, 1, INPUT_ROWS, INPUT_COLS, INPUT_CHANS, 1>,
    filters: &Tensor4D<T, FILTERS_BATCHES, FILTERS_ROWS, FILTERS_COLS, INPUT_CHANS, FILTERS_QUANTS>,
    output_scale: [f32; 1],
    output_zero_point: [T; 1],
    options: Conv2DOptions,
    constants: (
        Buffer2D<i32, FILTERS_BATCHES, 1>,
        Buffer2D<i32, FILTERS_QUANTS, 1>,
        Buffer2D<i32, FILTERS_QUANTS, 1>,
        Buffer2D<i32, FILTERS_BATCHES, 1>,
    ),
) -> Tensor4D<T, 1, OUTPUT_ROWS, OUTPUT_COLS, FILTERS_BATCHES, 1> {
    // Thin by-value wrapper around the in-place variant. Used by host unit tests
    // and by the non-`buffer-reuse` codegen path.
    let mut output = Tensor4D::new(
        [Buffer2D::from_element(
            [output_zero_point[0]; FILTERS_BATCHES],
        )],
        output_scale,
        output_zero_point,
    );
    conv_2d_into(
        &mut output,
        &input,
        filters,
        output_scale,
        output_zero_point,
        options,
        constants,
    );
    output
}

/// Performs the Conv2D operation in place, writing the result into a
/// caller-owned output tensor instead of returning a fresh one.
///
/// This is the buffer-reuse entry point: by filling `&mut output` (rather than
/// returning a value the caller must move), LLVM can coalesce the transient
/// per-pixel results directly into the destination buffer's stack slot, which is
/// what lets the generated ping-pong chain hit the ~2×MAX stack floor.
///
/// # Arguments
/// * `output` - The 4-dimensional output tensor to fill
/// * `input` - The 4-dimensional input tensor
/// * `filters` - The 4-dimensional tensor representing the filters of the operator
/// * `output_scale` - The scale of the resulting output tensor
/// * `output_zero_point` - The zero point of the resulting output tensor
/// * `options` - Operator's options as an [`Conv2DOptions`] struct
/// * `constants` - Constant values coming from the pre-processing phase
///
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn conv_2d_into<
    // `Sync` lets the per-pixel closure (which borrows only the immutable input,
    // filters and constants) be shared across the two cores under `multicore`.
    // All instantiated quantized types (`i8`, `u8`) are `Sync`, so this does not
    // restrict callers.
    T: Quantized + Sync + Mac,
    const INPUT_ROWS: usize,
    const INPUT_COLS: usize,
    const INPUT_CHANS: usize,
    const FILTERS_BATCHES: usize,
    const FILTERS_ROWS: usize,
    const FILTERS_COLS: usize,
    const FILTERS_QUANTS: usize,
    const OUTPUT_ROWS: usize,
    const OUTPUT_COLS: usize,
>(
    output: &mut Tensor4D<T, 1, OUTPUT_ROWS, OUTPUT_COLS, FILTERS_BATCHES, 1>,
    input: &Tensor4D<T, 1, INPUT_ROWS, INPUT_COLS, INPUT_CHANS, 1>,
    filters: &Tensor4D<T, FILTERS_BATCHES, FILTERS_ROWS, FILTERS_COLS, INPUT_CHANS, FILTERS_QUANTS>,
    output_scale: [f32; 1],
    output_zero_point: [T; 1],
    options: Conv2DOptions,
    constants: (
        Buffer2D<i32, FILTERS_BATCHES, 1>,
        Buffer2D<i32, FILTERS_QUANTS, 1>,
        Buffer2D<i32, FILTERS_QUANTS, 1>,
        Buffer2D<i32, FILTERS_BATCHES, 1>,
    ),
) {
    #[cfg(feature = "profiling")]
    let _prof_start = crate::profile::now();
    output.scale = output_scale;
    output.zero_point = output_zero_point;

    // Fast path, symmetric weights (TFLite int8: every weight zero point is 0). The input is
    // read in place: for each filter column, FILTERS_ROWS consecutive pixels of one input
    // column are contiguous (column-major storage), so one output value is FILTERS_COLS runs
    // against the filter's FILTERS_COLS runs. Border taps read the input zero point, which
    // the precomputed `input_zero_point * filter_sum` term cancels exactly, so every pixel
    // uses the same correction. On the ESP32-S3 the runs go through the SIMD unit when the
    // channels are a multiple of 16 and the tensors 16-byte aligned.
    if filters.zero_point.iter().all(|z| i32::from_subset(z) == 0) {
        let (pad_rows, pad_cols) = match options.view_padding {
            TensorViewPadding::Same => (
                same_pad_before(INPUT_ROWS, FILTERS_ROWS, options.strides.0),
                same_pad_before(INPUT_COLS, FILTERS_COLS, options.strides.1),
            ),
            TensorViewPadding::Valid => (0, 0),
        };
        let zero_point = input.zero_point[0];
        let input_zero_point = i32::from_subset(&zero_point);
        let relu6_max = quantize(6., output_scale[0], output_zero_point[0]);
        let requant = Requant::<FILTERS_BATCHES>::new(
            array::from_fn(|b| constants.0[b] - input_zero_point * constants.3[b]),
            FILTERS_ROWS * FILTERS_COLS * INPUT_CHANS,
            constants.1.as_slice(),
            constants.2.as_slice(),
            output_zero_point[0],
            options.fused_activation,
            relu6_max,
        );
        let pixels = input.buffer[0].as_slice();
        let simd = T::SIMD
            && INPUT_CHANS % 16 == 0
            && aligned16(pixels.as_ptr())
            && aligned16(filters.buffer[0].as_slice().as_ptr());
        // Patch only for real kernels: a 1x1 over a few channels is 3-8 MACs an output, less
        // than building the padded patch (Nano-U's 1x1 3->4 and 4->1 ran 1.2-1.9x slower).
        #[cfg(feature = "simd")]
        if T::SIMD && !simd && FILTERS_ROWS * FILTERS_COLS > 1 && FILTERS_ROWS * FILTERS_COLS * INPUT_CHANS <= PATCH {
            conv_patch(output, input, filters, &requant, (pad_rows, pad_cols), options.strides);
            #[cfg(feature = "profiling")]
            crate::profile::record(crate::profile::OP_CONV, _prof_start);
            return;
        }
        // Register-blocked SIMD dot (`Mac::mac_seg`): the patch's k chunks, in filter order, in
        // segments of up to 6 held in registers, each streaming all filters: `segs - 1` of `n`
        // chunks, then `tail`. Constants, so each call keeps one asm variant (computed out here
        // and captured, they were run-time values in the per-pixel closure).
        #[cfg(feature = "simd")]
        const fn segments(k: usize) -> (usize, usize, usize) {
            let segs = k.div_ceil(6);
            if segs == 0 {
                return (1, 0, 0);
            }
            let n = k.div_ceil(segs);
            (segs, n, k - n * (segs - 1))
        }
        #[cfg(feature = "simd")]
        let blocked = simd
            && requant.fused().is_some()
            && const {
                let k = FILTERS_ROWS * FILTERS_COLS * INPUT_CHANS / 16;
                k >= 1 && FILTERS_BATCHES >= 2
            };
        #[cfg(feature = "simd")]
        let zp_run = Aligned16([zero_point; INPUT_CHANS]);
        let pixel = |i: usize, j: usize, dst: &mut [T; FILTERS_BATCHES]| {
            let r0 = (i * options.strides.0) as isize - pad_rows as isize;
            let c0 = (j * options.strides.1) as isize - pad_cols as isize;
            let inside = r0 >= 0
                && c0 >= 0
                && r0 as usize + FILTERS_ROWS <= INPUT_ROWS
                && c0 as usize + FILTERS_COLS <= INPUT_COLS;
            #[cfg(feature = "simd")]
            if let (true, Some((ch, zp, low, high))) = (blocked, requant.fused()) {
                let per_tap = INPUT_CHANS / 16;
                let k = FILTERS_ROWS * FILTERS_COLS * per_tap;
                let (segs, n, tail) = const { segments(FILTERS_ROWS * FILTERS_COLS * INPUT_CHANS / 16) };
                // Chunk `c` of the patch, read in place: inside the input a constant offset from
                // the pixel's first tap; on the border, taps on padding read `zp_run`.
                let base = pixels.as_ptr().cast::<T>().wrapping_offset((c0 * INPUT_ROWS as isize + r0) * INPUT_CHANS as isize);
                // Macros, not closures: closures were outlined (and shared between layers), so
                // every call took run-time arguments and picked among all asm variants.
                macro_rules! chunks {
                    ($start:expr, $len:expr) => {{
                        let (start, len) = ($start, $len);
                        if inside {
                            array::from_fn(|i| {
                                let c = start + i.min(len - 1);
                                let (t, sub) = (c / per_tap, c % per_tap * 16);
                                base.wrapping_add(((t / FILTERS_ROWS) * INPUT_ROWS + t % FILTERS_ROWS) * INPUT_CHANS + sub)
                            })
                        } else {
                            array::from_fn(|i| {
                                let c = start + i.min(len - 1);
                                let (t, sub) = (c / per_tap, c % per_tap * 16);
                                let (r, cc) = (r0 + (t % FILTERS_ROWS) as isize, c0 + (t / FILTERS_ROWS) as isize);
                                let tap = if r >= 0 && cc >= 0 && (r as usize) < INPUT_ROWS && (cc as usize) < INPUT_COLS {
                                    &pixels[cc as usize * INPUT_ROWS + r as usize]
                                } else {
                                    &zp_run.0
                                };
                                tap.as_ptr().wrapping_add(sub)
                            })
                        }
                    }};
                }
                let w = filters.buffer[0].as_slice().as_flattened().as_ptr();
                let mut part = core::mem::MaybeUninit::<[i64; FILTERS_BATCHES]>::uninit();
                let part = part.as_mut_ptr().cast::<i64>();
                let rq = Requantize { ch, zp, low, high, out: dst.as_mut_ptr().cast() };
                macro_rules! seg {
                    ($start:expr, $len:expr, $seg:expr) => {{
                        let (start, len) = ($start, $len);
                        let x: [*const T; 6] = chunks!(start, len);
                        // SAFETY: `simd` checked the SIMD unit, 16-byte aligned input and
                        // filters and channels a multiple of 16: every chunk is aligned and in
                        // bounds. `len` is 1 to 6, 2+ filters; the segment's filter chunks start
                        // `start` chunks into each filter, `k` chunks apart; segments run first to
                        // last; `fused()` checked the fast path; `rq` holds FILTERS_BATCHES
                        // records and outputs.
                        unsafe { T::mac_seg(&x[..len], w.add(start * 16), k * 16, FILTERS_BATCHES, part, $seg, rq) }
                    }};
                }
                if segs == 1 {
                    seg!(0, k, Seg::Single);
                } else {
                    seg!(0, n, Seg::First);
                    for s in 1..segs - 1 {
                        seg!(s * n, n, Seg::Middle);
                    }
                    seg!((segs - 1) * n, tail, Seg::Last);
                }
                return;
            }
            let border: [Aligned16<[[T; INPUT_CHANS]; FILTERS_ROWS]>; FILTERS_COLS];
            let cols: [&[[T; INPUT_CHANS]]; FILTERS_COLS] = if inside {
                array::from_fn(|kc| {
                    let start = (c0 as usize + kc) * INPUT_ROWS + r0 as usize;
                    &pixels[start..start + FILTERS_ROWS]
                })
            } else {
                // Border pixel: its columns copied, taps on padding set to the zero point.
                border = array::from_fn(|kc| {
                    Aligned16(array::from_fn(|kr| {
                        let (r, c) = (r0 + kr as isize, c0 + kc as isize);
                        if r >= 0 && c >= 0 && (r as usize) < INPUT_ROWS && (c as usize) < INPUT_COLS {
                            pixels[c as usize * INPUT_ROWS + r as usize]
                        } else {
                            [zero_point; INPUT_CHANS]
                        }
                    }))
                });
                array::from_fn(|kc| &border[kc].0[..])
            };
            let mut acc = [0i32; FILTERS_BATCHES];
            if simd {
                // SAFETY: `simd` checked the SIMD unit, 16-byte aligned input and filters
                // and channels a multiple of 16, so every run (input, border copy, filter) is
                // aligned, FILTERS_ROWS * INPUT_CHANS long, and in bounds; the filters are
                // contiguous (no skip).
                #[cfg(feature = "simd")]
                {
                    let first = filters.buffer[0].as_slice().as_flattened().as_ptr();
                    let ptrs: [*const T; FILTERS_COLS] = array::from_fn(|kc| cols[kc].as_ptr().cast());
                    unsafe { T::mac_simd(&ptrs, FILTERS_ROWS * INPUT_CHANS, first, 0, &mut acc) };
                }
            } else if FILTERS_ROWS * FILTERS_COLS == 1 {
                // 1x1: one flat run. Measured faster here than Mac::mac's fixed-length loop
                // (17 and 33 channels 40-44 vs 58-74 ns per MAC).
                let x = cols[0].as_flattened();
                for (b, a) in acc.iter_mut().enumerate() {
                    let w = filters.buffer[b].as_slice().as_flattened();
                    *a = x.iter().zip(w).map(|(p, q)| i32::from_subset(p) * i32::from_subset(q)).sum();
                }
            } else {
                for (b, a) in acc.iter_mut().enumerate() {
                    *a = T::mac(&cols, filters.buffer[b].as_slice());
                }
            }
            *dst = requant.apply_all(&acc);
        };
        fill_pixels_in_place(&mut output.buffer[0], pixel);
    } else {
        // Per-output-pixel computation: the filter-batch vector at output `(i, j)`.
        // Shared by the single-core path and (under `multicore`) by both cores, each
        // filling a disjoint band of output rows. It borrows only shared, immutable
        // data, so it is `Sync` and safe to invoke concurrently.
        let pixel = |i: usize, j: usize| -> [T; FILTERS_BATCHES] {
            // Extract the view using the view extraction algorithm
            let view: TensorView<T, FILTERS_ROWS, FILTERS_COLS, INPUT_CHANS> =
                input.view((i, j), 0, options.view_padding, options.strides);
            // Compute the view element sum once; it is shared across all filter batches.
            let view_sum = view.buffer.fold(0i32, |acc, a| {
                acc + a.iter().fold(0i32, |acc, e| acc + i32::from_subset(e))
            });
            // Perform the convolution for each filter batch
            array::from_fn(|b| {
                let relu6_max = quantize(6., output_scale[0], output_zero_point[0]);
                let input_zero_point = i32::from_subset(&input.zero_point[0]);
                let output_zero_point_i32 = i32::from_subset(&output_zero_point[0]);
                let filters_zero_point = i32::from_subset(
                    &filters
                        .zero_point
                        .get(b)
                        .copied()
                        .unwrap_or(filters.zero_point[0]),
                );
                let x = (
                    // Perform the dot product between the input region and the filter
                    view.buffer.zip_fold(&filters.buffer[b], 0i32, |acc, v, f| {
                        acc + v
                            .iter()
                            .zip(f.iter())
                            .map(|(e1, e2)| i32::from_subset(e1) * i32::from_subset(e2))
                            .sum::<i32>()
                    }),
                    // Use the hoisted view sum; only multiply by the per-batch filter zero point
                    view_sum * filters_zero_point,
                );
                // Sum of the filter weights overlapping the (unpadded) input region.
                // For interior views the whole filter is in bounds, so the precomputed
                // per-batch sum is used directly; only border views pay for a fold,
                // subtracting the weights that fall on padding.
                let filter_sum = if view.len == FILTERS_ROWS * FILTERS_COLS {
                    constants.3[b]
                } else {
                    constants.3[b]
                        - filters.buffer[b].zip_fold(&view.mask, 0i32, |acc, f, m| {
                            if m {
                                acc
                            } else {
                                acc + f.iter().fold(0i32, |acc, e| acc + i32::from_subset(e))
                            }
                        })
                };
                // Corrected integer accumulator: the dot product with the input and
                // filter zero points folded out, plus the integer bias.
                let acc = x.0 - x.1 - input_zero_point * filter_sum
                    + view.len as i32 * INPUT_CHANS as i32 * input_zero_point * filters_zero_point
                    + constants.0[b];
                // Requantize entirely in integer arithmetic, then add the output zero
                // point and clamp to the quantized range.
                let y = saturating_cast::<T>(
                    multiply_by_quantized_multiplier(
                        acc,
                        constants.1.get(b).copied().unwrap_or(constants.1[0]),
                        constants.2.get(b).copied().unwrap_or(constants.2[0]),
                    ) + output_zero_point_i32,
                );
                // Apply the fused activation function (if any)
                match options.fused_activation {
                    FusedActivation::None => y,
                    FusedActivation::Relu => relu(y, output_zero_point[0]),
                    FusedActivation::Relu6 => relu6(y, output_zero_point[0], relu6_max),
                }
            })
        };
        fill_pixels(&mut output.buffer[0], pixel);
    }

    #[cfg(feature = "profiling")]
    crate::profile::record(crate::profile::OP_CONV, _prof_start);
}

/// Longest patch (filter rows x cols x input channels) [`conv_patch`] handles.
#[cfg(feature = "simd")]
const PATCH: usize = 64;

/// Bytes a kernel column of `col` bytes takes in [`conv_patch`]'s patch, `cols` columns.
#[cfg(feature = "simd")]
const fn slot(col: usize, cols: usize) -> usize {
    if col <= 16 && cols * 16 <= PATCH { 16 } else { col }
}

/// Conv with few input channels (not a multiple of 16, e.g. an RGB first layer) on the SIMD
/// unit: each output pixel's patch is copied into one 16-byte aligned run and dotted with the
/// filters laid out the same way once per layer. A kernel column takes a 16-byte slot when it
/// fits (one unaligned 16-byte copy fills it inside the input; the bytes past the column meet
/// zero weights), else the columns are packed and the run zero-padded. Taps on padding hold the
/// input zero point, as in the main path.
#[cfg(feature = "simd")]
#[inline(never)]
#[allow(clippy::type_complexity)]
fn conv_patch<
    T: Quantized + Sync + Mac,
    const INPUT_ROWS: usize,
    const INPUT_COLS: usize,
    const INPUT_CHANS: usize,
    const FILTERS_BATCHES: usize,
    const FILTERS_ROWS: usize,
    const FILTERS_COLS: usize,
    const FILTERS_QUANTS: usize,
    const OUTPUT_ROWS: usize,
    const OUTPUT_COLS: usize,
>(
    output: &mut Tensor4D<T, 1, OUTPUT_ROWS, OUTPUT_COLS, FILTERS_BATCHES, 1>,
    input: &Tensor4D<T, 1, INPUT_ROWS, INPUT_COLS, INPUT_CHANS, 1>,
    filters: &Tensor4D<T, FILTERS_BATCHES, FILTERS_ROWS, FILTERS_COLS, INPUT_CHANS, FILTERS_QUANTS>,
    requant: &Requant<FILTERS_BATCHES>,
    (pad_rows, pad_cols): (usize, usize),
    strides: (usize, usize),
) {
    let col = const { slot(FILTERS_ROWS * INPUT_CHANS, FILTERS_COLS) };
    let zero = T::from_superset_unchecked(&0);
    let padded: [Aligned16<[T; PATCH]>; FILTERS_BATCHES] = array::from_fn(|b| {
        let mut f = Aligned16([zero; PATCH]);
        for (kc, w) in filters.buffer[b].as_slice().as_chunks::<FILTERS_ROWS>().0.iter().enumerate() {
            f.0[kc * col..][..FILTERS_ROWS * INPUT_CHANS].copy_from_slice(w.as_flattened());
        }
        f
    });
    let pixels = input.buffer[0].as_slice();
    let zero_point = [input.zero_point[0]; INPUT_CHANS];
    let pixel = |i: usize, j: usize, dst: &mut [T; FILTERS_BATCHES]| {
        let r0 = (i * strides.0) as isize - pad_rows as isize;
        let c0 = (j * strides.1) as isize - pad_cols as isize;
        // Taps in the filters' order (column-major): kernel column, then row.
        let mut patch = core::mem::MaybeUninit::<Aligned16<[T; PATCH]>>::uninit();
        // Again in here: captured, the constants were run-time values in this closure.
        let col = const { slot(FILTERS_ROWS * INPUT_CHANS, FILTERS_COLS) };
        if r0 >= 0 && c0 >= 0 && r0 as usize + FILTERS_ROWS <= INPUT_ROWS && c0 as usize + FILTERS_COLS <= INPUT_COLS {
            // Inside: a kernel column's taps are contiguous in the input, one run each.
            let at = |kc: usize| (c0 as usize + kc) * INPUT_ROWS + r0 as usize;
            let src = |kc: usize| pixels.as_ptr().cast::<T>().wrapping_add(at(kc) * INPUT_CHANS);
            let end = pixels.as_ptr_range().end.cast::<T>();
            if col == 16 && (src(FILTERS_COLS - 1) as usize & !15) + 32 <= end as usize {
                for kc in 0..FILTERS_COLS {
                    // SAFETY: only called when `T::SIMD`; the last column's 32-byte window was
                    // checked inside the input, the input is 16-byte aligned (Tensor4D) and
                    // the earlier columns' windows lie before; FILTERS_COLS slots fit in PATCH.
                    unsafe { T::copy16(src(kc), patch.as_mut_ptr().cast::<T>().add(16 * kc)) };
                }
            } else {
                let patch = patch.write(Aligned16([zero; PATCH]));
                for kc in 0..FILTERS_COLS {
                    patch.0[kc * col..][..FILTERS_ROWS * INPUT_CHANS]
                        .copy_from_slice(pixels[at(kc)..at(kc) + FILTERS_ROWS].as_flattened());
                }
            }
        } else {
            let patch = patch.write(Aligned16([zero; PATCH]));
            for kc in 0..FILTERS_COLS {
                for kr in 0..FILTERS_ROWS {
                    let (r, c) = (r0 + kr as isize, c0 + kc as isize);
                    let tap = if r >= 0 && c >= 0 && (r as usize) < INPUT_ROWS && (c as usize) < INPUT_COLS {
                        &pixels[c as usize * INPUT_ROWS + r as usize]
                    } else {
                        &zero_point
                    };
                    patch.0[kc * col + kr * INPUT_CHANS..][..INPUT_CHANS].copy_from_slice(tap);
                }
            }
        }
        // Only read by the dot, through this pointer: the copies above wrote every byte it reads.
        let run_at = patch.as_ptr().cast::<T>();
        let first = padded[0].0.as_ptr();
        let run = (FILTERS_COLS * col).div_ceil(16) * 16;
        if let (1..=6, 2.., Some((ch, zp, low, high))) = (run / 16, FILTERS_BATCHES, requant.fused()) {
            // The patch's chunks stay in registers across the filters (see `Mac::mac_seg`).
            let x: [*const T; 6] = array::from_fn(|c| run_at.wrapping_add(16 * c.min(run / 16 - 1)));
            let rq = Requantize { ch, zp, low, high, out: dst.as_mut_ptr().cast() };
            // SAFETY: only called when `T::SIMD`; the run and every `padded[b]` are 16-byte
            // aligned runs of PATCH >= `run` elements, PATCH apart; 1 to 6 chunks, 2+ filters;
            // `fused()` checked the fast path; `rq` holds FILTERS_BATCHES records and outputs.
            unsafe { T::mac_seg(&x[..run / 16], first, PATCH, FILTERS_BATCHES, core::ptr::null_mut(), Seg::Single, rq) };
            return;
        }
        let ptr = [run_at];
        let mut acc = [0i32; FILTERS_BATCHES];
        // SAFETY: only called when `T::SIMD`; the run and every `padded[b]` are 16-byte
        // aligned runs of PATCH >= `run` elements, consecutive (PATCH - `run` apart), `run`
        // a positive multiple of 16 and PATCH (64) too.
        unsafe { T::mac_simd(&ptr, run, first, PATCH - run, &mut acc) };
        *dst = requant.apply_all(&acc);
    };
    fill_pixels_in_place(&mut output.buffer[0], pixel);
}

#[cfg(test)]
mod tests {
    use nalgebra::matrix;

    use crate::tensor::Tensor2D;

    use super::*;

    const INPUT: Tensor4D<i8, 1, 2, 3, 2, 1> = Tensor4D {
        buffer: [matrix![
            [1, 2], [3, 4],  [5,  6];
            [7, 8], [9, 10], [11, 12]
        ]],
        scale: [0.13],
        zero_point: [14],
    };
    const FILTERS: Tensor4D<i8, 2, 2, 3, 2, 2> = Tensor4D {
        buffer: [
            matrix![
                [15, 16], [17, 18], [19, 20];
                [21, 22], [23, 24], [25, 26]
            ],
            matrix![
                [27, 28], [29, 30], [31, 32];
                [33, 34], [35, 36], [37, 38]
            ],
        ],
        scale: [0.39, 0.40],
        zero_point: [41, 42],
    };
    const _BIASES: Tensor2D<i32, 2, 1, 2> = Tensor2D {
        buffer: matrix![
            43;
            44
        ],
        scale: [0.45, 0.46],
        zero_point: [47, 48],
    };
    const OUTPUT_SCALE: [f32; 1] = [0.49];
    const OUTPUT_ZERO_POINT: [i8; 1] = [50];
    const OPTIONS: Conv2DOptions = Conv2DOptions {
        fused_activation: FusedActivation::None,
        view_padding: TensorViewPadding::Same,
        strides: (1, 1),
    };
    const CONSTANTS: (
        Buffer2D<i32, 2, 1>,
        Buffer2D<i32, 2, 1>,
        Buffer2D<i32, 2, 1>,
        Buffer2D<i32, 2, 1>,
    ) = (
        matrix![-36; -35],
        matrix![1_777_590_546; 1_823_169_791],
        matrix![-3; -3],
        matrix![246; 390],
    );
    const OUTPUT: Tensor4D<i8, 1, 2, 3, 2, 1> = Tensor4D {
        buffer: [matrix![
            [127, 116], [127, 127], [127, 113];
            [98,  74],  [114, 84],  [82,  67]
        ]],
        scale: [0.49],
        zero_point: [50],
    };

    #[test]
    fn conv_2d_layer() {
        assert_eq!(
            conv_2d(
                INPUT,
                &FILTERS,
                OUTPUT_SCALE,
                OUTPUT_ZERO_POINT,
                OPTIONS,
                CONSTANTS,
            ),
            OUTPUT
        );
    }
}
