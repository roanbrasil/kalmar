fn main() -> kalmar_llm::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("Expected model directory")?;
    let prompt = args.next().ok_or("Expected prompt")?;
    let count = args.next().unwrap_or_else(|| "8".into()).parse()?;
    println!(
        "{}",
        serde_json::to_string(&kalmar_llm::stream_on(
            std::path::Path::new(&dir),
            &prompt,
            count,
            args.next().map(|s| s.parse()).transpose()?,
            |_, _| true
        )?)?
    );
    Ok(())
}
