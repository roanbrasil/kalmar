//! Umbrella crate for **Kalmar**, the Rust AI/ML Swiss Army knife.
//!
//! Polars, NPZ and ONNX support are opt-in features. To compile only some, use for
//! example `cargo add kalmar --no-default-features --features ml,metrics`.

pub use kalmar_core as core;

#[cfg(feature = "metrics")]
pub use kalmar_metrics as metrics;

#[cfg(feature = "stats")]
pub use kalmar_stats as stats;

#[cfg(feature = "pipeline")]
pub use kalmar_pipeline as pipeline;

#[cfg(feature = "viz")]
pub use kalmar_viz as viz;

#[cfg(feature = "ml")]
pub use kalmar_ml as ml;

#[cfg(feature = "tensor")]
pub use kalmar_tensor as tensor;

#[cfg(feature = "opt")]
pub use kalmar_opt as opt;

#[cfg(feature = "xai")]
pub use kalmar_xai as xai;

#[cfg(feature = "track")]
pub use kalmar_track as track;

#[cfg(feature = "io")]
pub use kalmar_io as io;

#[cfg(feature = "text")]
pub use kalmar_text as text;

#[cfg(feature = "ts")]
pub use kalmar_ts as ts;

#[cfg(feature = "notebook")]
pub use kalmar_notebook as notebook;

/// Compiles and runs the examples of the README files.
#[cfg(all(doctest, feature = "default"))]
mod readme {
    #[doc = include_str!("../../../README.md")]
    struct Workspace;
    #[doc = include_str!("../README.md")]
    struct Crate;
}

#[cfg(feature = "onnx")]
pub use kalmar_onnx as onnx;
