mod add;
mod average_pool_2d;
mod channel_split;
mod concat;
mod conv_2d;
mod depthwise_conv_2d;
mod fully_connected;
mod hard_swish;
mod leaky_relu;
mod max_pool_2d;
mod mul;
mod reduce_mean;
mod relu;
mod reshape;
mod resize_bilinear;
mod resize_nearest_neighbor;
mod sigmoid;
mod softmax;
mod tanh;
mod transpose_conv_2d;

pub use add::*;
pub use average_pool_2d::*;
pub use channel_split::*;
pub use concat::*;
pub use conv_2d::*;
pub use depthwise_conv_2d::*;
pub use fully_connected::*;
pub use hard_swish::*;
pub use leaky_relu::*;
pub use max_pool_2d::*;
pub use mul::*;
pub use reduce_mean::*;
pub use relu::*;
pub use reshape::*;
pub use resize_bilinear::*;
pub use resize_nearest_neighbor::*;
pub use sigmoid::*;
pub use softmax::*;
pub use tanh::*;
pub use transpose_conv_2d::*;

use crate::buffer::Buffer2D;
use crate::quantize::Quantized;

/// Writes `pixel(i, j)` to every output position, column by column (the buffer's order).
/// Under `multicore` the output rows are split across both cores.
#[inline(always)]
pub(crate) fn fill_pixels<T: Quantized, const ROWS: usize, const COLS: usize, const CHANS: usize>(
    output: &mut Buffer2D<[T; CHANS], ROWS, COLS>,
    pixel: impl Fn(usize, usize) -> [T; CHANS] + Sync,
) {
    fill_pixels_in_place(output, |i, j, out| *out = pixel(i, j));
}

/// [`fill_pixels`] with `pixel(i, j, out)` writing its output slot itself (a returned array
/// was copied twice per pixel, by memcpy calls).
#[inline(always)]
pub(crate) fn fill_pixels_in_place<T: Quantized, const ROWS: usize, const COLS: usize, const CHANS: usize>(
    output: &mut Buffer2D<[T; CHANS], ROWS, COLS>,
    pixel: impl Fn(usize, usize, &mut [T; CHANS]) + Sync,
) {
    #[cfg(not(feature = "multicore"))]
    for j in 0..COLS {
        for i in 0..ROWS {
            pixel(i, j, &mut output[(i, j)]);
        }
    }

    // Dual-core: each core writes its own disjoint band of rows directly into the
    // caller-owned output (a reused ping-pong slot under `buffer-reuse`) via a shared raw
    // pointer. The join barrier in `parallel_for_rows` orders all writes before the
    // result is read.
    #[cfg(feature = "multicore")]
    {
        let base: crate::multicore::SharedRows<[T; CHANS]> =
            crate::multicore::SharedRows(output.as_mut_slice().as_mut_ptr());
        crate::multicore::parallel_for_rows(ROWS, |r0, r1| {
            // Capture the whole `SharedRows` (Copy, Sync), not the bare `*mut`.
            let base = base;
            for i in r0..r1 {
                for j in 0..COLS {
                    // SAFETY: column-major index `j*ROWS + i` is in bounds (i < ROWS,
                    // j < COLS); the two cores cover disjoint row bands, so the `&mut`s
                    // never alias.
                    pixel(i, j, unsafe { &mut *base.0.add(j * ROWS + i) });
                }
            }
        });
    }
}
