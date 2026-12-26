use super::{Optimizer, Result, Tensor, TrainingState};
use crate::execution::{error, Engine, Precision::F32};

impl TrainingState {
    /// Full batch MSE with one weight matrix per layer, tanh hidden activations
    /// and linear output. CUDA executes forward/backward GEMMs and AdamW.
    pub fn dense_epoch(&mut self, engine: Engine, x: &Tensor, y: &Tensor) -> Result<f64> {
        if self.params.is_empty()
            || x.shape.len() != 2
            || y.shape.len() != 2
            || y.numel() == 0
            || x.shape[0] != y.shape[0]
            || !matches!(engine, Engine::Cpu | Engine::Cuda(_))
        {
            return Err(error(
                "expected CPU/CUDA, nonempty matrices and matching batches",
            ));
        }
        self.validate()?;
        let (loss, grads) = self
            .dense_gradients(&engine, x, y, F32, 1.)?
            .ok_or_else(|| error("gradient overflow"))?;
        // Stage updates so a failed layer cannot advance only part of the model.
        let mut next = self.clone();
        let Optimizer::Adam(a) = &mut next.optimizer else {
            unreachable!()
        };
        a.t += 1;
        let h = [
            a.beta1,
            a.beta2,
            1. - a.beta1.powf(a.t as f64),
            1. - a.beta2.powf(a.t as f64),
            a.lr,
            a.eps,
            1. - a.lr * a.weight_decay,
        ]
        .map(|v| v as f32);
        let mut offset = 0;
        for (w, g) in next.params.tensors.iter_mut().zip(grads.iter().rev()) {
            let end = offset + w.numel();
            if matches!(engine, Engine::Cpu) {
                a.update(offset, &mut w.data, &g.data);
            } else {
                let m = &mut a.m[offset..end];
                let v = &mut a.v[offset..end];
                let out = engine.adam_update(w, g, m, v, h)?;
                for (dst, src) in w.data.iter_mut().chain(m).chain(v).zip(out) {
                    *dst = src.into();
                }
            }
            offset = end;
        }
        next.finish_epoch(loss)?;
        next.validate()?;
        *self = next;
        Ok(loss)
    }
}

impl TrainingState {
    /// Run up to 1024 full-batch epochs as one transaction. CUDA retains all
    /// intermediate tensors in one device allocation until the block completes.
    pub fn dense_epochs(
        &mut self,
        engine: Engine,
        x: &Tensor,
        y: &Tensor,
        epochs: usize,
    ) -> Result<()> {
        self.dense_batches(
            engine,
            x,
            y,
            epochs,
            x.shape().first().copied().unwrap_or(0),
            F32,
        )
    }

    /// Contiguous mini-batches, including the final partial batch. Each batch
    /// advances Adam once. Epoch losses are weighted by the number of rows.
    pub fn dense_batches(
        &mut self,
        engine: Engine,
        x: &Tensor,
        y: &Tensor,
        epochs: usize,
        mini: usize,
        precision: crate::execution::Precision,
    ) -> Result<()> {
        use crate::execution::{cuda, invoke, Precision};
        let [rows, cols] = *x.shape() else {
            return Err(error("expected input matrix"));
        };
        if !(1..=1024).contains(&epochs)
            || mini == 0
            || mini > rows
            || rows > 4096
            || y.shape().len() != 2
            || y.shape()[0] != rows
            || y.numel() == 0
            || cols == 0
        {
            return Err(error("invalid epochs, batch or data shape"));
        }
        let steps = epochs * rows.div_ceil(mini);
        if steps > 65536 {
            return Err(error("too many optimizer steps"));
        }
        let format: u32 = match precision {
            F32 => 0,
            Precision::F16 => 1,
            Precision::BF16 => 2,
            _ => return Err(error("training requires floating point")),
        };
        if matches!(engine, Engine::Cpu) {
            if format != 0 {
                return Err(error("mixed training requires CUDA"));
            }
            let mut next = self.clone();
            for _ in 0..epochs {
                let mut loss = 0.;
                for start in (0..rows).step_by(mini) {
                    let end = (start + mini).min(rows);
                    let slice = |t: &Tensor| {
                        let width = t.shape()[1];
                        Tensor::from_vec(
                            vec![end - start, width],
                            t.data()[start * width..end * width].to_vec(),
                        )
                    };
                    let value = next.dense_epoch(Engine::Cpu, &slice(x)?, &slice(y)?)?;
                    next.losses.pop();
                    loss += value * ((end - start) as f64 / rows as f64);
                }
                next.finish_epoch(loss)?;
            }
            *self = next;
            return Ok(());
        }
        let Engine::Cuda(id) = engine else {
            return Err(error("expected CPU or local CUDA"));
        };
        let a = self.validate()?;
        let [batch, input] = *x.shape() else {
            return Err(error("expected input matrix"));
        };
        let valid = |n: usize| (1..=4096).contains(&n);
        if !valid(batch) || !valid(input) || !(1..=64).contains(&self.params.len()) {
            return Err(error("invalid dense dimensions"));
        }
        let mut widths = vec![input];
        for w in &self.params.tensors {
            let [k, n] = *w.shape() else {
                return Err(error("expected weight matrix"));
            };
            if Some(&k) != widths.last() || !valid(n) {
                return Err(error("incompatible weight matrix"));
            }
            widths.push(n);
        }
        if y.shape() != [batch, *widths.last().unwrap()] {
            return Err(error("target shape mismatch"));
        }
        let n = a.m.len();
        let gradient = widths.windows(2).map(|s| s[0] * s[1]).max().unwrap();
        let capacity = if format == 0 {
            1
        } else {
            gradient.max(mini * widths.iter().max().unwrap())
        };
        if 3 * n
            + epochs
            + 7 * steps
            + gradient
            + capacity
            + y.numel()
            + 2 * batch * widths.iter().sum::<usize>()
            > 64 * 1024 * 1024
        {
            return Err(error("dense arena exceeds 256 MiB"));
        }
        let data = || {
            self.params
                .tensors
                .iter()
                .flat_map(|w| w.data())
                .chain(&a.m)
                .chain(&a.v)
        };
        let constants = |step: u64| {
            [
                // Compute complements before narrowing to FP32 to avoid cancellation.
                1. - a.beta1,
                1. - a.beta2,
                1. - a.beta1.powf(step as f64),
                1. - a.beta2.powf(step as f64),
                a.lr,
                a.eps,
                1. - a.lr * a.weight_decay,
            ]
            .map(|v| v as f32)
        };
        if data()
            .chain(x.data())
            .chain(y.data())
            .any(|v| !(*v as f32).is_finite())
            || constants(a.t + 1).iter().any(|v| !v.is_finite())
            || a.beta1 as f32 >= 1.
            || a.beta2 as f32 >= 1.
            || a.eps as f32 <= 0.
            || a.lr as f32 <= 0.
        {
            return Err(error("dense input outside FP32 range"));
        }
        let bytes = invoke(
            cuda(),
            "dense-v2",
            id,
            [batch, self.params.len(), epochs],
            3 * n + epochs,
            |out| {
                out.write_all(&(mini as u32).to_le_bytes())?;
                out.write_all(&format.to_le_bytes())?;
                for &width in &widths {
                    out.write_all(&(width as u32).to_le_bytes())?;
                }
                for &v in data() {
                    out.write_all(&(v as f32).to_le_bytes())?;
                }
                for step in 1..=steps {
                    for v in constants(a.t + step as u64) {
                        out.write_all(&v.to_le_bytes())?;
                    }
                }
                for &v in y.data().iter().chain(x.data()) {
                    out.write_all(&(v as f32).to_le_bytes())?;
                }
                Ok(())
            },
        )?;
        let mut next = self.clone();
        let Optimizer::Adam(adam) = &mut next.optimizer else {
            unreachable!()
        };
        let mut values = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b) as f64);
        for dst in next
            .params
            .tensors
            .iter_mut()
            .flat_map(|t| &mut t.data)
            .chain(&mut adam.m)
            .chain(&mut adam.v)
        {
            *dst = values.next().unwrap();
        }
        adam.t += steps as u64;
        next.losses.extend(values);
        next.validate()?;
        *self = next;
        Ok(())
    }
}

impl TrainingState {
    pub(super) fn dense_gradients(
        &self,
        engine: &Engine,
        x: &Tensor,
        y: &Tensor,
        precision: crate::execution::Precision,
        scale: f64,
    ) -> Result<Option<(f64, Vec<Tensor>)>> {
        let weights = &self.params.tensors;
        let mut activations = vec![x.clone()];
        for (i, w) in weights.iter().enumerate() {
            let z = engine.matmul(&activations[i], w, precision)?;
            activations.push(if i + 1 == weights.len() {
                z
            } else {
                z.map(f64::tanh)
            });
        }
        let pred = activations.pop().unwrap();
        if pred.shape() != y.shape() {
            return Err(error("target shape mismatch"));
        }
        let diff = pred.sub(y)?;
        let loss = diff.data.iter().map(|x| x * x).sum::<f64>() / y.numel() as f64;
        let mut delta = diff.scale(scale * 2. / y.numel() as f64);
        let mut grads = Vec::new();
        for i in (0..weights.len()).rev() {
            if delta.data.iter().any(|v| {
                !(*v as f32).is_finite()
                    || (matches!(precision, crate::execution::Precision::F16) && v.abs() > 65504.)
            }) {
                return Ok(None);
            }
            let input = &activations[i];
            grads.push(engine.matmul(&input.transpose()?, &delta, precision)?);
            if i > 0 {
                delta = engine
                    .matmul(&delta, &weights[i].transpose()?, precision)?
                    .mul(&input.map(|a| 1. - a * a))?;
            }
        }
        if !loss.is_finite() {
            return Err(error("nonfinite forward pass"));
        }
        if grads.iter().flat_map(|t| t.data()).any(|v| !v.is_finite()) {
            return Ok(None);
        }
        Ok(Some((loss, grads)))
    }
}
