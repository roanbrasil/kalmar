use std::io::{Read, Write};
type Reply<T> = Result<T, Box<dyn std::error::Error>>;
pub fn serve(
    run: impl FnOnce(&str, usize, u32, u32, u32, &[f32], &[f32]) -> Reply<Vec<f32>>,
) -> Reply<()> {
    let mut args = std::env::args().skip(1);
    let op = args.next().ok_or("operation")?;
    let id = args.next().ok_or("device")?.parse()?;
    let mut dim = || -> Reply<u32> {
        let d = args.next().ok_or("dimension")?.parse()?;
        if !(1..=4096).contains(&d) {
            return Err("dimensions must be 1..4096".into());
        }
        Ok(d)
    };
    let (m, k, n) = (dim()?, dim()?, dim()?);
    let len = match op.as_str() {
        "flash" if k % n == 0 && k / n <= 32 => 3 * m * k,
        "tensor" | "fp16" | "bf16" => m * k + k * n,
        _ => return Err("invalid shape or operation".into()),
    };
    let mut buf = vec![0; len as usize * 4];
    std::io::stdin().read_exact(&mut buf)?;
    let x: Vec<_> = buf
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let (a, b) = x.split_at((m * k) as usize);
    let y = run(&op, id, m, k, n, a, b)?;
    let mut w = std::io::BufWriter::new(std::io::stdout().lock());
    for v in y {
        w.write_all(&v.to_le_bytes())?
    }
    w.flush()?;
    Ok(())
}
