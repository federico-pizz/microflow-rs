//! [![crates.io](https://img.shields.io/crates/v/microflow)](https://crates.io/crates/microflow)
//! [![docs.rs](https://img.shields.io/docsrs/microflow)](https://docs.rs/microflow)
//! [![github](https://img.shields.io/github/actions/workflow/status/matteocarnelos/microflow-rs/cargo.yml?branch=main)](https://github.com/matteocarnelos/microflow-rs/actions/workflows/cargo.yml)
//!
//! A robust and efficient TinyML inference engine for embedded systems.

#![no_std]
// Unsafe code lives only behind opt-in features: the default build is checked free of it.
#![cfg_attr(not(any(feature = "simd", feature = "multicore", feature = "profiling")), forbid(unsafe_code))]
#![cfg_attr(target_arch = "xtensa", feature(asm_experimental_arch))]

pub use microflow_macros::*;

pub mod activation;
pub mod buffer;
#[cfg(feature = "multicore")]
pub mod multicore;
pub mod ops;
#[cfg(feature = "profiling")]
pub mod profile;
pub mod quantize;
pub mod simd;
pub mod tensor;
