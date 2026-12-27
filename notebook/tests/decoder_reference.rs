//! Emit the exact decoder-v3 request and the expected CPU token IDs per case.
#[allow(dead_code)]
#[path = "../../crates/kalmar-compute/device/decoder.rs"]
mod decoder;

use std::io::{self, BufRead, Write};

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let weights = decoder::initial();
    for line in io::stdin().lock().lines() {
        let args: Vec<usize> = line?
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let [heads, bf, length, vocab] = args[..] else {
            panic!("invalid case")
        };
        assert!(
            matches!(heads, 1 | 2 | 4)
                && bf <= 1
                && (1..=4096).contains(&length)
                && (2..=288).contains(&vocab)
        );
        let mut prompt: Vec<_> = (0..length).map(|i| i % vocab).collect();
        let mut packet = weights.to_vec();
        packet.extend([heads as f32, bf as f32, vocab as f32, length as f32, 128.]);
        packet.extend(
            prompt[length.saturating_sub(128)..]
                .iter()
                .map(|&v| v as f32),
        );
        packet.resize(decoder::OUTPUT, 0.);
        for word in packet {
            out.write_all(&word.to_le_bytes())?;
        }
        let stream = decoder::cached_tokens(&weights, heads, bf != 0, vocab, &prompt);
        for (i, id) in stream.take(128).enumerate() {
            // Rebuild the retained window from scratch across wrap boundaries.
            if matches!(i, 1 | 31 | 32 | 63 | 127) {
                let mut replay = decoder::cached_tokens(&weights, heads, bf != 0, vocab, &prompt);
                assert_eq!(replay.next(), Some(id), "case {args:?}, token {i}");
            }
            prompt.push(id);
            out.write_all(&(id as u32).to_le_bytes())?;
        }
    }
    out.flush()
}
