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
        "adam" if n == 1 => 4 * m * k + 7,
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

/// One signed byte per operand, little-endian i32 sums. Scales stay on the caller.
pub fn serve_int8(run: impl FnOnce(usize, [u32; 3], &[i8], &[i8]) -> Reply<Vec<i32>>) -> Reply<()> {
    let mut args = std::env::args().skip(2);
    let id = args.next().ok_or("device")?.parse()?;
    let mut dims = [0u32; 3];
    for d in &mut dims {
        *d = args.next().ok_or("dimension")?.parse()?;
        if !(1..=4096).contains(d) {
            return Err("dimensions must be 1..4096".into());
        }
    }
    let [m, k, n] = dims;
    let mut buf = vec![0u8; ((m + n) * k) as usize];
    std::io::stdin().read_exact(&mut buf)?;
    let values: Vec<i8> = buf.into_iter().map(|x| x as i8).collect();
    let (a, b) = values.split_at((m * k) as usize);
    let sums = run(id, dims, a, b)?;
    if sums.len() != (m * n) as usize {
        return Err("invalid result length".into());
    }
    let mut w = std::io::BufWriter::new(std::io::stdout().lock());
    for sum in sums {
        w.write_all(&sum.to_le_bytes())?
    }
    w.flush()?;
    Ok(())
}
