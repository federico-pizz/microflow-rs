use core::array;

use simba::scalar::SupersetOf;

use crate::activation::{relu, relu6, FusedActivation};
use crate::buffer::Buffer2D;
use crate::ops::fill_pixels;
use crate::quantize::{multiply_by_quantized_multiplier, quantize, saturating_cast, Quantized, Requant};
use crate::simd::{aligned16, Aligned16, Mac};
use crate::tensor::{same_pad_before, Tensor4D, TensorView, TensorViewPadding};

pub struct DepthwiseConv2DOptions {
    pub fused_activation: FusedActivation,
    pub view_padding: TensorViewPadding,
    pub strides: (usize, usize),
}

/// Performs the DepthwiseConv2D operation.
/// Returns a 4-dimensional output tensor containing the result of the operation.
///
/// # Arguments
/// * `input` - The 4-dimensional input tensor
/// * `weights` - The 4-dimensional tensor representing the weights of the operator
/// * `output_scale` - The scale of the resulting output tensor
/// * `output_zero_point` - The zero point of the resulting output tensor
/// * `options` - Operator's options as an [`DepthwiseConv2DOptions`] struct
/// * `constants` - Constant values coming from the pre-processing phase
///
#[inline(always)]
pub fn depthwise_conv_2d<
    // `Sync` lets the per-pixel closure (which borrows only the immutable input,
    // weights and constants) be shared across the two cores under `multicore`.
    // All instantiated quantized types (`i8`, `u8`) are `Sync`, so this does not
    // restrict callers.
    T: Quantized + Sync + Mac,
    const INPUT_ROWS: usize,
    const INPUT_COLS: usize,
    const INPUT_CHANS: usize,
    const WEIGHTS_ROWS: usize,
    const WEIGHTS_COLS: usize,
    const WEIGHTS_CHANS: usize,
    const WEIGHTS_QUANTS: usize,
    const OUTPUT_ROWS: usize,
    const OUTPUT_COLS: usize,
>(
    input: Tensor4D<T, 1, INPUT_ROWS, INPUT_COLS, INPUT_CHANS, 1>,
    weights: &Tensor4D<T, 1, WEIGHTS_ROWS, WEIGHTS_COLS, WEIGHTS_CHANS, WEIGHTS_QUANTS>,
    output_scale: [f32; 1],
    output_zero_point: [T; 1],
    options: DepthwiseConv2DOptions,
    constants: (
        Buffer2D<i32, WEIGHTS_CHANS, 1>,
        Buffer2D<i32, WEIGHTS_QUANTS, 1>,
        Buffer2D<i32, WEIGHTS_QUANTS, 1>,
        Buffer2D<i32, WEIGHTS_CHANS, 1>,
    ),
) -> Tensor4D<T, 1, OUTPUT_ROWS, OUTPUT_COLS, WEIGHTS_CHANS, 1> {
    // Thin by-value wrapper around the in-place variant. Used by host unit tests
    // and by the non-`buffer-reuse` codegen path.
    let mut output = Tensor4D::new(
        [Buffer2D::from_element(
            [output_zero_point[0]; WEIGHTS_CHANS],
        )],
        output_scale,
        output_zero_point,
    );
    depthwise_conv_2d_into(
        &mut output,
        &input,
        weights,
        output_scale,
        output_zero_point,
        options,
        constants,
    );
    output
}

/// Performs the DepthwiseConv2D operation in place, writing the result into a
/// caller-owned output tensor instead of returning a fresh one.
///
/// See [`crate::ops::conv_2d::conv_2d_into`] for why the in-place form is the
/// buffer-reuse entry point.
///
/// # Arguments
/// * `output` - The 4-dimensional output tensor to fill
/// * `input` - The 4-dimensional input tensor
/// * `weights` - The 4-dimensional tensor representing the weights of the operator
/// * `output_scale` - The scale of the resulting output tensor
/// * `output_zero_point` - The zero point of the resulting output tensor
/// * `options` - Operator's options as an [`DepthwiseConv2DOptions`] struct
/// * `constants` - Constant values coming from the pre-processing phase
///
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv_2d_into<
    // `Sync` lets the per-pixel closure (which borrows only the immutable input,
    // weights and constants) be shared across the two cores under `multicore`.
    // All instantiated quantized types (`i8`, `u8`) are `Sync`, so this does not
    // restrict callers.
    T: Quantized + Sync + Mac,
    const INPUT_ROWS: usize,
    const INPUT_COLS: usize,
    const INPUT_CHANS: usize,
    const WEIGHTS_ROWS: usize,
    const WEIGHTS_COLS: usize,
    const WEIGHTS_CHANS: usize,
    const WEIGHTS_QUANTS: usize,
    const OUTPUT_ROWS: usize,
    const OUTPUT_COLS: usize,
>(
    output: &mut Tensor4D<T, 1, OUTPUT_ROWS, OUTPUT_COLS, WEIGHTS_CHANS, 1>,
    input: &Tensor4D<T, 1, INPUT_ROWS, INPUT_COLS, INPUT_CHANS, 1>,
    weights: &Tensor4D<T, 1, WEIGHTS_ROWS, WEIGHTS_COLS, WEIGHTS_CHANS, WEIGHTS_QUANTS>,
    output_scale: [f32; 1],
    output_zero_point: [T; 1],
    options: DepthwiseConv2DOptions,
    constants: (
        Buffer2D<i32, WEIGHTS_CHANS, 1>,
        Buffer2D<i32, WEIGHTS_QUANTS, 1>,
        Buffer2D<i32, WEIGHTS_QUANTS, 1>,
        Buffer2D<i32, WEIGHTS_CHANS, 1>,
    ),
) {
    #[cfg(feature = "profiling")]
    let _prof_start = crate::profile::now();
    output.scale = output_scale;
    output.zero_point = output_zero_point;

    // Fast path, symmetric weights (TFLite int8) and one output channel per input channel.
    // Each tap reads one input pixel's channels in place; taps on padding read a run of the
    // input zero point, which the precomputed `input_zero_point * weight_sum` term cancels
    // exactly. On the ESP32-S3, 16 channels at a time go through the SIMD unit's 16-lane
    // accumulator when the channels are a multiple of 16 and the tensors 16-byte aligned.
    if INPUT_CHANS == WEIGHTS_CHANS && weights.zero_point.iter().all(|z| i32::from_subset(z) == 0) {
        let (pad_rows, pad_cols) = match options.view_padding {
            TensorViewPadding::Same => (
                same_pad_before(INPUT_ROWS, WEIGHTS_ROWS, options.strides.0),
                same_pad_before(INPUT_COLS, WEIGHTS_COLS, options.strides.1),
            ),
            TensorViewPadding::Valid => (0, 0),
        };
        let zero_point = input.zero_point[0];
        let zero_run = Aligned16([zero_point; INPUT_CHANS]);
        let input_zero_point = i32::from_subset(&zero_point);
        let relu6_max = quantize(6., output_scale[0], output_zero_point[0]);
        let requant = Requant::<WEIGHTS_CHANS>::new(
            array::from_fn(|c| constants.0[c] - input_zero_point * constants.3[c]),
            WEIGHTS_ROWS * WEIGHTS_COLS,
            constants.1.as_slice(),
            constants.2.as_slice(),
            output_zero_point[0],
            options.fused_activation,
            relu6_max,
        );
        let pixels = input.buffer[0].as_slice();
        let taps_w = weights.buffer[0].as_slice();
        let simd = T::SIMD
            && INPUT_CHANS % 16 == 0
            && WEIGHTS_ROWS * WEIGHTS_COLS <= 25
            && aligned16(pixels.as_ptr())
            && aligned16(taps_w.as_ptr());
        let pixel = |i: usize, j: usize| -> [T; WEIGHTS_CHANS] {
            let r0 = (i * options.strides.0) as isize - pad_rows as isize;
            let c0 = (j * options.strides.1) as isize - pad_cols as isize;
            let inside = r0 >= 0
                && c0 >= 0
                && r0 as usize + WEIGHTS_ROWS <= INPUT_ROWS
                && c0 as usize + WEIGHTS_COLS <= INPUT_COLS;
            // Taps in the weights' order (column-major): kernel column, then row.
            let taps: [[&[T; INPUT_CHANS]; WEIGHTS_ROWS]; WEIGHTS_COLS] = if inside {
                let start = c0 as usize * INPUT_ROWS + r0 as usize;
                array::from_fn(|kc| array::from_fn(|kr| &pixels[start + kc * INPUT_ROWS + kr]))
            } else {
                array::from_fn(|kc| {
                    array::from_fn(|kr| {
                        let (r, c) = (r0 + kr as isize, c0 + kc as isize);
                        if r >= 0 && c >= 0 && (r as usize) < INPUT_ROWS && (c as usize) < INPUT_COLS {
                            &pixels[c as usize * INPUT_ROWS + r as usize]
                        } else {
                            &zero_run.0
                        }
                    })
                })
            };
            let mut acc = [0i32; WEIGHTS_CHANS];
            if simd {
                #[cfg(feature = "simd")]
                let ptrs: [[*const T; WEIGHTS_ROWS]; WEIGHTS_COLS] =
                    array::from_fn(|kc| array::from_fn(|kr| taps[kc][kr].as_ptr()));
                #[cfg(feature = "simd")]
                for (g, lanes) in acc.chunks_exact_mut(16).enumerate() {
                    // SAFETY: `simd` checked the SIMD unit, at most 25 taps, channels a
                    // multiple of 16 and 16-byte aligned input and weights (so every pixel,
                    // the zero run and every weight tap start 16-byte aligned); the group's
                    // 16 channels are within the channels.
                    unsafe {
                        T::mac_lanes(
                            ptrs.as_flattened(),
                            16 * g,
                            taps_w[0][16 * g..].as_ptr(),
                            INPUT_CHANS,
                            lanes.try_into().unwrap(),
                        )
                    };
                }
            } else {
                for (tap, w) in taps.as_flattened().iter().zip(taps_w) {
                    for c in 0..WEIGHTS_CHANS {
                        acc[c] += i32::from_subset(&tap[c]) * i32::from_subset(&w[c]);
                    }
                }
            }
            requant.apply_all(&acc)
        };
        fill_pixels(&mut output.buffer[0], pixel);
    } else {
        // Per-output-pixel computation: the channel vector at output `(i, j)`. Shared
        // by the single-core path and (under `multicore`) by both cores, each filling
        // a disjoint band of output rows. It borrows only shared, immutable data, so
        // it is `Sync` and safe to invoke concurrently.
        let pixel = |i: usize, j: usize| -> [T; WEIGHTS_CHANS] {
            // Extract the view using the view extraction algorithm
            let view: TensorView<T, WEIGHTS_ROWS, WEIGHTS_COLS, INPUT_CHANS> =
                input.view((i, j), 0, options.view_padding, options.strides);
            // Perform the convolution for each input channel
            array::from_fn(|c| {
                let relu6_max = quantize(6., output_scale[0], output_zero_point[0]);
                let input_zero_point = i32::from_subset(&input.zero_point[0]);
                let output_zero_point_i32 = i32::from_subset(&output_zero_point[0]);
                let weights_zero_point = i32::from_subset(
                    &weights
                        .zero_point
                        .get(c)
                        .copied()
                        .unwrap_or(weights.zero_point[0]),
                );
                // Single pass: accumulate MAC and per-channel view sum simultaneously
                let (mac, view_sum_c) =
                    view.buffer
                        .zip_fold(&weights.buffer[0], (0i32, 0i32), |acc, v, w| {
                            let v_c = i32::from_subset(&v.get(c).copied().unwrap_or(v[0]));
                            (acc.0 + v_c * i32::from_subset(&w[c]), acc.1 + v_c)
                        });
                let x = (mac, view_sum_c * weights_zero_point);
                // Per-channel sum of the weights overlapping the (unpadded) input
                // region; interior views reuse the precomputed sum, border views
                // subtract the weights landing on padding.
                let weights_sum_c = if view.len == WEIGHTS_ROWS * WEIGHTS_COLS {
                    constants.3[c]
                } else {
                    constants.3[c]
                        - weights.buffer[0].zip_fold(&view.mask, 0i32, |acc, w, m| {
                            if m {
                                acc
                            } else {
                                acc + i32::from_subset(&w[c])
                            }
                        })
                };
                // Corrected integer accumulator: dot product with the input and weight
                // zero points folded out, plus the integer bias.
                let acc = x.0 - x.1 - input_zero_point * weights_sum_c
                    + view.len as i32 * input_zero_point * weights_zero_point
                    + constants.0[c];
                // Requantize entirely in integer arithmetic, then add the output zero
                // point and clamp to the quantized range.
                let y = saturating_cast::<T>(
                    multiply_by_quantized_multiplier(
                        acc,
                        constants.1.get(c).copied().unwrap_or(constants.1[0]),
                        constants.2.get(c).copied().unwrap_or(constants.2[0]),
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
    crate::profile::record(crate::profile::OP_DEPTHWISE, _prof_start);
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
    const WEIGHTS: Tensor4D<i8, 1, 2, 3, 2, 2> = Tensor4D {
        buffer: [matrix![
            [15, 16], [17, 18], [19, 20];
            [21, 22], [23, 24], [25, 26]
        ]],
        scale: [0.27, 0.28],
        zero_point: [29, 30],
    };
    const _BIASES: Tensor2D<i32, 2, 1, 2> = Tensor2D {
        buffer: matrix![
            31;
            32
        ],
        scale: [0.33, 0.34],
        zero_point: [35, 36],
    };
    const OUTPUT_SCALE: [f32; 1] = [0.37];
    const OUTPUT_ZERO_POINT: [i8; 1] = [38];
    const OPTIONS: DepthwiseConv2DOptions = DepthwiseConv2DOptions {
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
        matrix![-38; -37],
        matrix![1_629_765_969; 1_690_127_671],
        matrix![-3; -3],
        matrix![120; 126],
    );
    const OUTPUT: Tensor4D<i8, 1, 2, 3, 2, 1> = Tensor4D {
        buffer: [matrix![
            [66, 64], [82, 78], [65, 62];
            [47, 45], [52, 49], [45, 42]
        ]],
        scale: [0.37],
        zero_point: [38],
    };

    #[test]
    fn depthwise_conv_2d_layer() {
        assert_eq!(
            depthwise_conv_2d(
                INPUT,
                &WEIGHTS,
                OUTPUT_SCALE,
                OUTPUT_ZERO_POINT,
                OPTIONS,
                CONSTANTS,
            ),
            OUTPUT
        );
    }
}
