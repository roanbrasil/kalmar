use serde_json::{json, Value};
use std::{fs, process::Command, time::Duration};

fn cpu() -> Option<(u64, u64)> {
    let text = fs::read_to_string("/proc/stat").ok()?;
    let ticks: Vec<u64> = text
        .lines()
        .next()?
        .split_whitespace()
        .skip(1)
        .take(8)
        .map(str::parse)
        .collect::<Result<_, _>>()
        .ok()?;
    Some((ticks.iter().sum(), ticks.get(3)? + ticks.get(4)?))
}

pub fn sample(container: Option<String>) -> Value {
    let first = cpu();
    let mut cmd = Command::new("timeout");
    cmd.arg("3");
    if let Some(name) = container {
        cmd.args(["docker", "exec", &name]);
    }
    let result = cmd
        .args([
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let gpus: Vec<_> = result
        .ok()
        .filter(|v| v.status.success())
        .map(|v| {
            String::from_utf8_lossy(&v.stdout)
                .lines()
                .filter_map(parse_gpu)
                .collect()
        })
        .unwrap_or_default();
    std::thread::sleep(Duration::from_millis(180));
    let percent = first.zip(cpu()).and_then(|((a, b), (c, d))| {
        let total = c.saturating_sub(a);
        (total > 0).then(|| 100 * total.saturating_sub(d.saturating_sub(b)) / total)
    });
    let problem = gpus.is_empty().then(crate::gpu::driver_problem).flatten();
    json!({"cpu":percent,"gpus":gpus,"gpuError":problem})
}

fn parse_gpu(line: &str) -> Option<Value> {
    let fields: Vec<_> = line.split(',').map(str::trim).collect();
    let [name, load, used, total] = fields.as_slice() else {
        return None;
    };
    Some(
        json!({"name":name,"load":load.parse::<u32>().ok(),"used":used.parse::<u32>().ok(),"total":total.parse::<u32>().ok()}),
    )
}

#[test]
fn gpu_sample() {
    assert_eq!(parse_gpu("RTX, 25, 111, 456").unwrap()["used"], 111);
    assert!(parse_gpu("driver failed").is_none());
}
