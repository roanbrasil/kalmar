//! Explicit hardware check. No user code, notebook contents or credentials are sent.
use serde_json::{json, Value};
use std::process::Command;

pub(super) fn target(body: &[u8]) -> Result<&str, String> {
    let host = std::str::from_utf8(body)
        .map_err(|_| "Invalid SSH host")?
        .trim();
    if host.len() > 253
        || !host
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err("Enter an SSH alias, hostname or IPv4 address".into());
    }
    Ok(host)
}

pub fn verify(body: &[u8]) -> Result<Value, String> {
    if std::env::var("KALMAR_SPARK_CHECKS").as_deref() != Ok("1") {
        return Err("Start with KALMAR_SPARK_CHECKS=1 to enable SSH checks".into());
    }
    let host = target(body)?;
    let output = Command::new("timeout")
        .args([
            "-k",
            "2",
            "60",
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oConnectTimeout=8",
            "-oClearAllForwardings=yes",
            "--",
            host,
            "./.local/lib/kalmar/v02/compute gemm 37",
        ])
        .output()
        .map_err(|e| e.to_string())?;
    let report = String::from_utf8_lossy(&output.stdout);
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    let device = diagnostic
        .lines()
        .find(|s| s.starts_with("GPU 0"))
        .unwrap_or("");
    if !output.status.success()
        || device.is_empty()
        || !["gemm", "tiled", "cuBLAS SGEMM"]
            .iter()
            .all(|op| report.contains(&format!("{op} · 1443 valores")))
    {
        return Err(format!(
            "{host}: CUDA verification failed ({})",
            output.status
        ));
    }
    Ok(json!({"host":host,"device":device,"report":report}))
}

#[test]
fn restrict_workers() {
    assert!(target(b"compute-01").is_ok());
    assert!(target(b"192.168.0.42").is_ok());
    for invalid in [
        "",
        "-option",
        "a b",
        "a;cmd",
        "user@example.com",
        "https://server",
    ] {
        assert!(target(invalid.as_bytes()).is_err());
    }
}
