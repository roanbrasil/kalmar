// Standalone worker, also built directly with rustc for ARM Linux.
#[path = "../protocol.rs"]
mod protocol;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    protocol::serve(|op, _, m, k, n, a, b| {
        if op != "tensor" {
            return Err("expected tensor".into());
        }
        let mut y = vec![0.; (m * n) as usize];
        for i in 0..m {
            for p in 0..k {
                let x = a[(i * k + p) as usize];
                for j in 0..n {
                    y[(i * n + j) as usize] += x * b[(p * n + j) as usize];
                }
            }
        }
        Ok(y)
    })
}
