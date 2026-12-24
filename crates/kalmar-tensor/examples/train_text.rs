//! Character-level next-token training on a local UTF-8 corpus.
use kalmar_tensor::{
    nn::{Adam, Optimizer, Params},
    transformer::Decoder,
};
use std::{env, error::Error, fs};
fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let corpus = fs::read_to_string(args.next().ok_or("train_text FILE [steps]")?)?;
    let steps: usize = args.next().unwrap_or_else(|| "100".into()).parse()?;
    let mut alphabet: Vec<_> = corpus.chars().collect();
    alphabet.sort_unstable();
    alphabet.dedup();
    let tokens: Vec<_> = corpus
        .chars()
        .map(|c| alphabet.binary_search(&c).unwrap())
        .collect();
    if tokens.len() < 9 || !(2..=512).contains(&alphabet.len()) || steps == 0 {
        return Err("expected 9+ characters, 2..512 distinct characters and positive steps".into());
    }
    let split = tokens.len() * 4 / 5;
    let context = 32.min(split - 1);
    let mut p = Params::new(42);
    let model = Decoder::new(&mut p, alphabet.len(), context, 32, 4)?;
    let mut opt = Optimizer::Adam(Adam::new(p.numel(), 0.005));
    let mut start = 0;
    for step in 1..=steps {
        let loss = model.train(&mut p, &mut opt, &tokens[start..=start + context])?;
        if step == 1 || step % 25 == 0 || step == steps {
            println!("step {step} train loss {loss:.5}");
        }
        start = (start + context) % (split - context);
    }
    let mut total = 0.;
    let mut count = 0;
    for window in tokens[split..].windows(context + 1).step_by(context) {
        let mut tape = kalmar_tensor::autograd::Tape::with_params(&p);
        let y = model.logits(&mut tape, &window[..context])?;
        let loss = tape.cross_entropy(y, &window[1..])?;
        total += tape.value(loss).data()[0];
        count += 1;
    }
    if count > 0 {
        println!("holdout loss {:.5}", total / count as f64);
    }
    let mut generated = tokens[..context].to_vec();
    for _ in 0..64 {
        let token = model.next(&p, &generated[generated.len() - context..])?;
        generated.push(token);
    }
    println!(
        "{:?}",
        generated.iter().map(|&i| alphabet[i]).collect::<String>()
    );
    Ok(())
}
