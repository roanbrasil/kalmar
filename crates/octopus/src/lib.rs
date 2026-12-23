//! Umbrella crate for **Octopus**, the Rust AI/ML Swiss Army knife.

pub use octopus_core as core;

#[cfg(feature = "metrics")]
pub use octopus_metrics as metrics;

#[cfg(feature = "stats")]
pub use octopus_stats as stats;

#[cfg(feature = "pipeline")]
pub use octopus_pipeline as pipeline;

#[cfg(feature = "viz")]
pub use octopus_viz as viz;
