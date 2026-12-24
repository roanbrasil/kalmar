//! Umbrella crate for **Kalmar**, the Rust AI/ML Swiss Army knife.

pub use kalmar_core as core;

#[cfg(feature = "metrics")]
pub use kalmar_metrics as metrics;

#[cfg(feature = "stats")]
pub use kalmar_stats as stats;

#[cfg(feature = "pipeline")]
pub use kalmar_pipeline as pipeline;

#[cfg(feature = "viz")]
pub use kalmar_viz as viz;
