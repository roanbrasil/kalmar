use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Read, Write},
    process::{Command, Stdio},
};

type Result<T> = std::io::Result<T>;
fn send(out: &mut impl Write, mut msg: Value) -> Result<()> {
    msg["jsonrpc"] = json!("2.0");
    let s = msg.to_string();
    write!(out, "Content-Length: {}\r\n\r\n{}", s.len(), s)?;
    out.flush()
}
fn read(reader: &mut impl BufRead) -> Result<Value> {
    let mut len = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        if line.trim().is_empty() {
            break;
        }
        if let Some(size) = line.strip_prefix("Content-Length:") {
            len = size.trim().parse::<usize>().ok();
        }
    }
    let mut buf = vec![
        0;
        len.filter(|&v| v <= 16_000_000)
            .ok_or(std::io::ErrorKind::InvalidData)?
    ];
    reader.read_exact(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

pub fn run(op: &str, body: &[u8]) -> Result<Value> {
    let req: Value = serde_json::from_slice(body)?;
    let source = req["source"]
        .as_str()
        .filter(|s| s.len() < 128000)
        .ok_or(std::io::ErrorKind::InvalidInput)?;
    let mut cmd = Command::new("bash");
    #[cfg(test)]
    cmd.current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    cmd.arg("notebook/tool.sh")
        .arg(op)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    if op == "debug" {
        let line = req["line"]
            .as_u64()
            .filter(|&v| v > 0 && v <= source.lines().count() as u64)
            .ok_or(std::io::ErrorKind::InvalidInput)?;
        let mut child = cmd.arg(line.to_string()).spawn()?;
        child.stdin.take().unwrap().write_all(source.as_bytes())?;
        let mut buf = vec![];
        child
            .stdout
            .take()
            .unwrap()
            .take(65536)
            .read_to_end(&mut buf)?;
        let status = child.wait()?;
        if buf.is_empty() && !status.success() {
            return Err(std::io::Error::other("Debug replay failed or timed out"));
        }
        return Ok(json!(String::from_utf8_lossy(&buf)));
    }
    let mut child = cmd.spawn()?;
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut out = child.stdin.take().unwrap();
    let result = (|| {
        let uri = "file:///tmp/src/main.rs";
        send(
            &mut out,
            json!({"id":1,"method":"initialize","params":{"processId":null,"rootUri":"file:///tmp","capabilities":{"experimental":{"serverStatusNotification":true}},"initializationOptions":{"checkOnSave":false,"procMacro":{"enable":false},"cargo":{"buildScripts":{"enable":false}}}}}),
        )?;
        let mut pending = false;
        loop {
            let msg = read(&mut reader)?;
            if msg["method"].is_string() && !msg["id"].is_null() {
                send(&mut out, json!({"id":msg["id"],"result":null}))?;
            } else if msg["id"] == 1 {
                send(&mut out, json!({"method":"initialized","params":{}}))?;
                send(
                    &mut out,
                    json!({"method":"textDocument/didOpen","params":{"textDocument":{"uri":uri,"version":1,"languageId":"rust","text":source}}}),
                )?;
            } else if !pending
                && msg["method"] == "experimental/serverStatus"
                && msg["params"]["quiescent"] == true
            {
                send(
                    &mut out,
                    json!({"id":2,"method":"textDocument/completion","params":{"textDocument":{"uri":uri},"position":req["position"]}}),
                )?;
                pending = true;
            } else if msg["id"] == 2 {
                let items = &msg["result"]["items"];
                let rows:Vec<_>=items.as_array().into_iter().flatten().take(200).map(|i|{
                    let name=i["filterText"].as_str().or_else(||i["label"].as_str()).unwrap_or("").split('(').next().unwrap_or("");
                    json!({"name":name,"signature":i["detail"].as_str().unwrap_or("rust-analyzer"),"variable":!matches!(i["kind"].as_u64(),Some(2|3))})
                }).collect();
                return Ok(json!(rows));
            }
        }
    })();
    drop(out);
    let _ = child.kill();
    let _ = child.wait();
    result
}

#[test]
#[ignore = "requires local rust-analyzer and bwrap"]
fn semantic() {
    let req = json!({"source":"fn main(){\nstruct Bucket; impl Bucket {fn push(&self) {}} let items=Bucket;\nitems.pu\n}","position":{"line":2,"character":8}});
    let rows = run("lsp", req.to_string().as_bytes()).unwrap();
    assert!(
        rows.as_array().unwrap().iter().any(|v| v["name"] == "push"),
        "{rows}"
    );
}
