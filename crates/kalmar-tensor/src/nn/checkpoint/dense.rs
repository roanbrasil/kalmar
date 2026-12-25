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
        let weights = &self.params.tensors;
        let mut activations = vec![x.clone()];
        for (i, w) in weights.iter().enumerate() {
            let z = engine.matmul(&activations[i], w, F32)?;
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
        let mut delta = diff.scale(2. / y.numel() as f64);
        let mut grads = Vec::new();
        for i in (0..weights.len()).rev() {
            let input = &activations[i];
            grads.push(engine.matmul(&input.transpose()?, &delta, F32)?);
            if i > 0 {
                delta = engine
                    .matmul(&delta, &weights[i].transpose()?, F32)?
                    .mul(&input.map(|a| 1. - a * a))?;
            }
        }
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
