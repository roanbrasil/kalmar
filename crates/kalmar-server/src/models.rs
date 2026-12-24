use serde_json::{json, Value};
use std::{
    io::Write,
    process::{Command, Stdio},
    time::Instant,
};

fn target(id: &str) -> Result<(&'static str, &'static str, &'static str), String> {
    match id {
        "spark2" => Ok((
            "spark-2",
            "http://127.0.0.1:8030/v1/chat/completions",
            "qwen4-35b-a3b",
        )),
        "spark1" => Ok((
            "spark-1",
            "http://127.0.0.1:11434/v1/chat/completions",
            "qwen3:30b-a3b-instruct-2507-q4_K_M",
        )),
        "nvidia" => Ok((
            "",
            "https://integrate.api.nvidia.com/v1/chat/completions",
            "nvidia/nemotron-3-nano-30b-a3b",
        )),
        _ => Err("Destino desconhecido".into()),
    }
}
fn endpoint(base: &str) -> Result<String, String> {
    let uri = base
        .parse::<axum::http::Uri>()
        .map_err(|_| "URL inválida")?;
    let host = uri.host().ok_or("Falta o host")?;
    let local = host
        .parse::<std::net::Ipv4Addr>()
        .is_ok_and(|ip| ip.is_private() || ip.is_loopback())
        || host == "localhost";
    if !(uri.scheme_str() == Some("https") || (uri.scheme_str() == Some("http") && local))
        || base.contains(['@', '#', '?', '\\', '{', '}', '[', ']'])
        || base.chars().any(char::is_whitespace)
        || uri.port().is_some() && uri.port_u16().is_none()
    {
        return Err(
            "Use HTTPS externo ou HTTP com IPv4 privado, sem credenciais ou parâmetros".into(),
        );
    }
    let root = base.trim_end_matches('/');
    Ok(if root.ends_with("/chat/completions") {
        root.into()
    } else if uri.path() == "/" {
        format!("{root}/v1/chat/completions")
    } else {
        format!("{root}/chat/completions")
    })
}
fn response(v: &Value) -> Result<&str, String> {
    v["choices"][0]["message"]["content"]
        .as_str()
        .filter(|t| !t.trim().is_empty())
        .ok_or_else(|| "Resposta sem texto. Verifique o modelo e o limite de tokens.".into())
}

pub fn chat(body: &[u8]) -> Result<Value, String> {
    if std::env::var("KALMAR_MODELS").as_deref() != Ok("1") {
        return Err("Inicie o servidor com KALMAR_MODELS=1 para habilitar inferência.".into());
    }
    if body.len() > 32768 {
        return Err("Pedido muito grande".into());
    }
    let req: Value = serde_json::from_slice(body).map_err(|_| "Pedido inválido")?;
    let dest = req["target"].as_str().unwrap_or("");
    let custom_url;
    let (host, url, model) = if dest == "custom" {
        if std::env::var("KALMAR_CUSTOM_URLS").as_deref() != Ok("1") {
            return Err("Ative KALMAR_CUSTOM_URLS=1 no servidor.".into());
        }
        custom_url = endpoint(req["url"].as_str().unwrap_or(""))?;
        let model = req["model"]
            .as_str()
            .filter(|s| !s.trim().is_empty() && s.len() <= 180 && !s.chars().any(char::is_control))
            .ok_or("Informe o modelo")?;
        ("", custom_url.as_str(), model)
    } else {
        target(dest)?
    };
    let model = if dest == "spark1" {
        let selected = req["model"]
            .as_str()
            .filter(|s| !s.is_empty())
            .unwrap_or(model);
        if selected.len() > 180
            || !selected
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b".-_:/".contains(&b))
        {
            return Err("Nome de modelo Ollama inválido".into());
        }
        selected
    } else {
        model
    };
    let prompt = req["prompt"]
        .as_str()
        .filter(|s| !s.trim().is_empty() && s.len() <= 4096)
        .ok_or("Use de 1 a 4096 bytes no prompt")?;
    let mut payload = json!({"model":model,"messages":[{"role":"user","content":prompt}],"max_tokens":512,"stream":false,"temperature":0.2});
    if host == "spark-2" {
        payload["chat_template_kwargs"] = json!({"enable_thinking":false});
    }
    let start = Instant::now();
    let mut config = String::new();
    let mut cmd = if host.is_empty() {
        let key = if dest == "nvidia" {
            Some(
                std::env::var("NVIDIA_API_KEY")
                    .map_err(|_| "NVIDIA_API_KEY ausente no servidor")?,
            )
        } else if url.starts_with("https://")
            && std::env::var("KALMAR_API_URL").as_deref() == Ok(url)
        {
            std::env::var("KALMAR_API_KEY").ok()
        } else {
            None
        };
        if let Some(key) = key {
            if key.is_empty()
                || !key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            {
                return Err("Chave inválida".into());
            }
            config.push_str(&format!("header = \"Authorization: Bearer {key}\"\n"));
        }
        Command::new("curl")
    } else {
        let mut ssh = Command::new("ssh");
        ssh.args([
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=2",
            host,
            "curl",
        ]);
        ssh
    };
    // curl reads a quoted JSON argument and credentials from stdin, never from argv.
    config.push_str(&format!(
        "header = \"Content-Type: application/json\"\ndata-binary = {}\n",
        Value::String(payload.to_string())
    ));
    let mut child = cmd
        .env_remove("NVIDIA_API_KEY")
        .env_remove("KALMAR_API_KEY")
        .args([
            "-q",
            "--globoff",
            "--silent",
            "--fail",
            "--max-time",
            "120",
            "--max-filesize",
            "1048576",
            "--config",
            "-",
            url,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "Verifique curl e SSH")?;
    let sent = child.stdin.take().unwrap().write_all(config.as_bytes());
    let out = child
        .wait_with_output()
        .map_err(|_| "Falha de comunicação")?;
    if sent.is_err() || !out.status.success() {
        return Err(format!(
            "Falha ao consultar {model}. Verifique disponibilidade, autenticação e cota."
        ));
    }
    let v: Value = serde_json::from_slice(&out.stdout).map_err(|_| "Resposta inválida")?;
    Ok(
        json!({"model":model,"text":response(&v)?,"ms":start.elapsed().as_millis(),"tokens":v["usage"]["completion_tokens"]}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate_endpoint() {
        assert_eq!(
            endpoint("http://192.168.0.4:8000").unwrap(),
            "http://192.168.0.4:8000/v1/chat/completions"
        );
        assert_eq!(
            endpoint("https://example.org/v1/").unwrap(),
            "https://example.org/v1/chat/completions"
        );
        for bad in [
            "http://example.org",
            "file:///etc/hosts",
            "https://u:p@example.org",
            "https://example.org/?secret=x",
            "http://169.254.169.254",
        ] {
            assert!(endpoint(bad).is_err())
        }
    }
    #[test]
    fn only_named_models() {
        assert!(target("https://example.org").is_err());
        assert_eq!(target("spark2").unwrap().2, "qwen4-35b-a3b");
        assert_eq!(
            target("nvidia").unwrap().2,
            "nvidia/nemotron-3-nano-30b-a3b"
        );
        assert!(response(&json!({"choices":[]})).is_err());
        let v = json!({"choices":[{"message":{"content":"texto"}}]});
        assert_eq!(response(&v).unwrap(), "texto");
    }
}
