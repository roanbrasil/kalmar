//! Execution backend descriptors for optional GPU acceleration (`burn` / `candle` / `wgpu`).

/// Target execution device for tensor operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    #[default]
    Cpu,
    Wgpu,
    Cuda(usize),
    Metal(usize),
}

impl Device {
    /// Returns `true` when the device represents a GPU accelerator.
    pub fn is_gpu(self) -> bool {
        !matches!(self, Self::Cpu)
    }

    /// Returns a human-readable backend label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Wgpu => "wgpu",
            Self::Cuda(_) => "cuda",
            Self::Metal(_) => "metal",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_labels_and_gpu_flag() {
        assert!(!Device::Cpu.is_gpu());
        assert!(Device::Wgpu.is_gpu());
        assert_eq!(Device::Cuda(0).label(), "cuda");
        assert_eq!(Device::Metal(0).label(), "metal");
    }
}
