//! Execution backend descriptors and NVIDIA GPU discovery/validation helpers.

use std::process::Command;

use kalmar_core::{KalmarError, Result};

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

/// GPU information parsed from `nvidia-smi`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    pub total_mib: u64,
    pub free_mib: u64,
}

/// Model filter matching common cloud GPU tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuFilter {
    AnyNvidia,
    G4,
    A100,
    G4OrA100,
    L4,
    T4,
}

impl GpuFilter {
    /// Returns `true` if `gpu_name` satisfies this filter.
    pub fn matches(self, gpu_name: &str) -> bool {
        let upper = gpu_name.to_uppercase();
        let is_g4 = upper.contains("RTX PRO 6000") && upper.contains("BLACKWELL");
        let is_a100 = upper.contains("A100");
        match self {
            Self::AnyNvidia => true,
            Self::G4 => is_g4,
            Self::A100 => is_a100,
            Self::G4OrA100 => is_g4 || is_a100,
            Self::L4 => upper.split_whitespace().any(|tok| tok == "L4"),
            Self::T4 => upper.split_whitespace().any(|tok| tok == "T4"),
        }
    }
}

/// Parses `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(csv: &str) -> Result<Vec<GpuInfo>> {
    let mut gpus = Vec::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if parts.len() != 3 {
            return Err(KalmarError::InvalidParameter {
                name: "nvidia_smi_csv",
                reason: format!("expected 3 comma-separated fields, got: {trimmed}"),
            });
        }
        let total_mib = parts[1]
            .parse::<u64>()
            .map_err(|_| KalmarError::InvalidParameter {
                name: "memory.total",
                reason: format!("invalid MiB value: {}", parts[1]),
            })?;
        let free_mib = parts[2]
            .parse::<u64>()
            .map_err(|_| KalmarError::InvalidParameter {
                name: "memory.free",
                reason: format!("invalid MiB value: {}", parts[2]),
            })?;
        gpus.push(GpuInfo {
            name: parts[0].to_string(),
            total_mib,
            free_mib,
        });
    }
    if gpus.is_empty() {
        return Err(KalmarError::EmptyInput("nvidia-smi output"));
    }
    Ok(gpus)
}

/// Queries local NVIDIA GPUs via `nvidia-smi`.
pub fn probe_nvidia() -> Result<Vec<GpuInfo>> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|err| KalmarError::InvalidParameter {
            name: "nvidia-smi",
            reason: format!("failed to run nvidia-smi: {err}"),
        })?;
    if !output.status.success() {
        return Err(KalmarError::InvalidParameter {
            name: "nvidia-smi",
            reason: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    parse_nvidia_smi_csv(&String::from_utf8_lossy(&output.stdout))
}

/// Validates that `info` matches `filter` and has at least `min_free_mib` free VRAM.
pub fn validate_gpu(info: &GpuInfo, filter: GpuFilter, min_free_mib: u64) -> Result<()> {
    if !filter.matches(&info.name) {
        return Err(KalmarError::InvalidParameter {
            name: "gpu_filter",
            reason: format!("GPU '{}' does not match {:?}", info.name, filter),
        });
    }
    if info.free_mib < min_free_mib {
        return Err(KalmarError::InvalidParameter {
            name: "free_mib",
            reason: format!(
                "insufficient VRAM: {} MiB free, need at least {min_free_mib} MiB",
                info.free_mib
            ),
        });
    }
    Ok(())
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

    #[test]
    fn parses_nvidia_smi_csv_and_validates_filters() {
        let sample = "NVIDIA L4, 23034, 22400\nNVIDIA A100-SXM4-40GB, 40960, 1024\n";
        let gpus = parse_nvidia_smi_csv(sample).unwrap();
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA L4");
        assert_eq!(gpus[0].total_mib, 23034);
        assert_eq!(gpus[0].free_mib, 22400);

        assert!(validate_gpu(&gpus[0], GpuFilter::L4, 2048).is_ok());
        assert!(validate_gpu(&gpus[0], GpuFilter::T4, 2048).is_err());
        assert!(validate_gpu(&gpus[0], GpuFilter::AnyNvidia, 2048).is_ok());
        assert!(validate_gpu(&gpus[1], GpuFilter::A100, 2048).is_err());

        assert!(GpuFilter::G4.matches("NVIDIA RTX PRO 6000 Blackwell"));
        assert!(GpuFilter::G4OrA100.matches("NVIDIA A100-SXM4-80GB"));
    }
}
