// Standalone worker, also built directly with rustc for ARM Linux.
#[path = "../protocol.rs"]
mod protocol;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().nth(1).as_deref() == Some("int8") {
        return protocol::serve_int8(|_, [m, k, n], a, b| {
            let mut sums = vec![0i32; (m * n) as usize];
            for i in 0..m {
                for p in 0..k {
                    for j in 0..n {
                        sums[(i * n + j) as usize] +=
                            i32::from(a[(i * k + p) as usize]) * i32::from(b[(p * n + j) as usize]);
                    }
                }
            }
            Ok(sums)
        });
    }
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
