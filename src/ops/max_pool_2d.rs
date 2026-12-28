use core::array;

use nalgebra::Const;
use simba::scalar::SupersetOf;

use crate::activation::{relu, relu6, FusedActivation};
use crate::buffer::Buffer2D;
use crate::quantize::{quantize, requantize, Quantized};
#[cfg(feature = "simd")]
use crate::simd::aligned16;
use crate::simd::Mac;
use crate::tensor::{same_pad_before, Tensor4D, TensorView, TensorViewPadding};

pub struct MaxPool2DOptions {
    pub fused_activation: FusedActivation,
    pub view_padding: TensorViewPadding,
    pub strides: (usize, usize),
}

/// Performs the MaxPool2D operation.
/// Returns a 4-dimensional output tensor containing the result of the operation.
///
/// # Arguments
/// * `input` - The 4-dimensional input tensor
/// * `_filter_shape` - The phantom shape of the filter
/// * `output_scale` - The scale of the resulting output tensor
/// * `output_zero_point` - The zero point of the resulting output tensor
/// * `options` - Operator's options as a [`MaxPool2DOptions`] struct
/// * `constants` - Constant values coming from the pre-processing phase
///
#[inline(always)]
pub fn max_pool_2d<
    T: Quantized + Mac,
    const INPUT_ROWS: usize,
    const INPUT_COLS: usize,
    const INPUT_CHANS: usize,
    const FILTER_ROWS: usize,
    const FILTER_COLS: usize,
    const OUTPUT_ROWS: usize,
    const OUTPUT_COLS: usize,
>(
    input: Tensor4D<T, 1, INPUT_ROWS, INPUT_COLS, INPUT_CHANS, 1>,
    _filter_shape: (Const<FILTER_ROWS>, Const<FILTER_COLS>),
    output_scale: [f32; 1],
    output_zero_point: [T; 1],
    options: MaxPool2DOptions,
    constants: (f32, f32),
) -> Tensor4D<T, 1, OUTPUT_ROWS, OUTPUT_COLS, INPUT_CHANS, 1> {
    // Thin by-value wrapper around the in-place variant. Used by host unit tests
    // and by the non-`buffer-reuse` codegen path.
    let mut output = Tensor4D::new(
        [Buffer2D::from_element([output_zero_point[0]; INPUT_CHANS])],
        output_scale,
        output_zero_point,
    );
    max_pool_2d_into(
        &mut output,
        &input,
        _filter_shape,
        output_scale,
        output_zero_point,
        options,
        constants,
    );
    output
}

/// Performs the MaxPool2D operation in place, writing the result into a
/// caller-owned output tensor instead of returning a fresh one.
///
/// See [`crate::ops::conv_2d::conv_2d_into`] for why the in-place form is the
/// buffer-reuse entry point.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn max_pool_2d_into<
    T: Quantized + Mac,
    const INPUT_ROWS: usize,
    const INPUT_COLS: usize,
    const INPUT_CHANS: usize,
    const FILTER_ROWS: usize,
    const FILTER_COLS: usize,
    const OUTPUT_ROWS: usize,
    const OUTPUT_COLS: usize,
>(
    output: &mut Tensor4D<T, 1, OUTPUT_ROWS, OUTPUT_COLS, INPUT_CHANS, 1>,
    input: &Tensor4D<T, 1, INPUT_ROWS, INPUT_COLS, INPUT_CHANS, 1>,
    _filter_shape: (Const<FILTER_ROWS>, Const<FILTER_COLS>),
    output_scale: [f32; 1],
    output_zero_point: [T; 1],
    options: MaxPool2DOptions,
    constants: (f32, f32),
) {
    #[cfg(feature = "profiling")]
    let _prof_start = crate::profile::now();
    output.scale = output_scale;
    output.zero_point = output_zero_point;
    let relu6_max = quantize(6., output_scale[0], output_zero_point[0]);
    let buffer = &mut output.buffer[0];
    // Fast path, same quantization in and out (TFLite's int8 max pool requires it): the
    // requantization is the identity, so the output is the max of the taps, clamped by the
    // activation, read in place.
    if input.scale[0] == output_scale[0] && input.zero_point[0] == output_zero_point[0] {
        let (pad_rows, pad_cols) = match options.view_padding {
            TensorViewPadding::Same => (
                same_pad_before(INPUT_ROWS, FILTER_ROWS, options.strides.0),
                same_pad_before(INPUT_COLS, FILTER_COLS, options.strides.1),
            ),
            TensorViewPadding::Valid => (0, 0),
        };
        let (low, high) = match options.fused_activation {
            FusedActivation::None => (T::min_value(), T::max_value()),
            FusedActivation::Relu => (output_zero_point[0], T::max_value()),
            FusedActivation::Relu6 => (output_zero_point[0], relu6_max),
        };
        let pixels = input.buffer[0].as_slice();
        // Interior windows on the SIMD unit, 16 channels a max instruction (N1's pool: 5.25 -> 0.43 ms).
        #[cfg(feature = "simd")]
        let simd = T::SIMD
            && INPUT_CHANS % 16 == 0
            && aligned16(pixels.as_ptr())
            && aligned16(buffer.as_slice().as_ptr());
        #[cfg(feature = "simd")]
        let clamp = low != T::min_value() || high != T::max_value();
        for j in 0..OUTPUT_COLS {
            for i in 0..OUTPUT_ROWS {
                let r0 = (i * options.strides.0) as isize - pad_rows as isize;
                let c0 = (j * options.strides.1) as isize - pad_cols as isize;
                #[cfg(feature = "simd")]
                if simd
                    && r0 >= 0
                    && c0 >= 0
                    && r0 as usize + FILTER_ROWS <= INPUT_ROWS
                    && c0 as usize + FILTER_COLS <= INPUT_COLS
                {
                    let start = c0 as usize * INPUT_ROWS + r0 as usize;
                    let taps: [[*const T; FILTER_ROWS]; FILTER_COLS] = array::from_fn(|kc| {
                        array::from_fn(|kr| pixels[start + kc * INPUT_ROWS + kr].as_ptr())
                    });
                    let out = &mut buffer[(i, j)];
                    for g in (0..INPUT_CHANS).step_by(16) {
                        // SAFETY: `simd` checked the SIMD unit, 16-byte aligned tensors and
                        // channels a multiple of 16; every tap is inside the input.
                        unsafe { T::max_lanes(taps.as_flattened(), g, out.as_mut_ptr().add(g)) };
                    }
                    if clamp {
                        for m in out.iter_mut() {
                            *m = (*m).max(low).min(high);
                        }
                    }
                    continue;
                }
                let mut max = [T::min_value(); INPUT_CHANS];
                for kc in 0..FILTER_COLS {
                    for kr in 0..FILTER_ROWS {
                        let (r, c) = (r0 + kr as isize, c0 + kc as isize);
                        if r >= 0 && c >= 0 && (r as usize) < INPUT_ROWS && (c as usize) < INPUT_COLS {
                            let px = &pixels[c as usize * INPUT_ROWS + r as usize];
                            for (m, v) in max.iter_mut().zip(px) {
                                *m = (*m).max(*v);
                            }
                        }
                    }
                }
                buffer[(i, j)] = max.map(|m| m.max(low).min(high));
            }
        }
        #[cfg(feature = "profiling")]
        crate::profile::record(crate::profile::OP_MAXPOOL, _prof_start);
        return;
    }
    for j in 0..OUTPUT_COLS {
        for i in 0..OUTPUT_ROWS {
            // Extract the view using the view extraction algorithm
            let view: TensorView<T, FILTER_ROWS, FILTER_COLS, INPUT_CHANS> =
                input.view((i, j), 0, options.view_padding, options.strides);
            // Compute the max pooling for each channel
            buffer[(i, j)] = array::from_fn(|c| {
                let x = view.buffer.zip_fold(&view.mask, i32::MIN, |acc, a, m| {
                    if m {
                        acc.max(i32::from_subset(&a[c]))
                    } else {
                        acc
                    }
                }) as f32;
                let y = requantize::<T>(constants.0 * x + constants.1);
                // Apply the fused activation function (if any)
                match options.fused_activation {
                    FusedActivation::None => y,
                    FusedActivation::Relu => relu(y, output_zero_point[0]),
                    FusedActivation::Relu6 => relu6(y, output_zero_point[0], relu6_max),
                }
            });
        }
    }

    #[cfg(feature = "profiling")]
    crate::profile::record(crate::profile::OP_MAXPOOL, _prof_start);
}

#[cfg(test)]
mod tests {
    use nalgebra::matrix;

    use super::*;

    const INPUT: Tensor4D<i8, 1, 2, 3, 2, 1> = Tensor4D {
        buffer: [matrix![
            [1, 2], [3, 4],  [5,  6];
            [7, 8], [9, 10], [11, 12]
        ]],
        scale: [0.13],
        zero_point: [14],
    };
    const FILTER_SHAPE: (Const<2>, Const<3>) = (Const, Const);
    const OUTPUT_SCALE: [f32; 1] = [0.15];
    const OUTPUT_ZERO_POINT: [i8; 1] = [16];
    const OPTIONS: MaxPool2DOptions = MaxPool2DOptions {
        fused_activation: FusedActivation::None,
        view_padding: TensorViewPadding::Same,
        strides: (1, 1),
    };
    const CONSTANTS: (f32, f32) = (0.866_666_7, 3.866_666_6);
    // Expected: max pooling over the (same-padded) 2×3 view for each output position.
    // For strides (1,1) with Same padding the view at (0,1) covers the full 2×3 input,
    // so the max picks the largest value in each channel across valid cells.
    // Channel 0 values: 1,3,5,7,9,11 → max=11; channel 1: 2,4,6,8,10,12 → max=12
    // Requantized: round(0.8667 * 11 + 3.867) = round(13.401) = 13 (ch0)
    //              round(0.8667 * 12 + 3.867) = round(14.267) = 14 (ch1)
    const OUTPUT: Tensor4D<i8, 1, 2, 3, 2, 1> = Tensor4D {
        buffer: [matrix![
            [12, 13], [13, 14], [13, 14];
            [12, 13], [13, 14], [13, 14]
        ]],
        scale: [0.15],
        zero_point: [16],
    };

    #[test]
    fn max_pool_2d_layer() {
        assert_eq!(
            max_pool_2d(
                INPUT,
                FILTER_SHAPE,
                OUTPUT_SCALE,
                OUTPUT_ZERO_POINT,
                OPTIONS,
                CONSTANTS,
            ),
            OUTPUT
        );
    }
}
