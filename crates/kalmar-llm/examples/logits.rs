//! Reference harness for numerical comparisons without a tokenizer.
fn main() -> kalmar_llm::Result<()> {
    let dir = std::env::args().nth(1).ok_or("Expected model directory")?;
    let mut model = kalmar_llm::Decoder::open(std::path::Path::new(&dir))?;
    #[cfg(feature = "cuda")]
    if let Some(device) = std::env::args().nth(2) {
        model.use_cuda(device.parse()?)?;
    }
    let (ids, logits) = model.generate(&[1, 4, 16, 3, 1], 6)?;
    println!("{}", serde_json::json!({"ids":ids,"logits":logits}));
    Ok(())
}
