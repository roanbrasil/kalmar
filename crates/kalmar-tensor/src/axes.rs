use super::*;
fn invalid() -> KalmarError {
    KalmarError::InvalidParameter {
        name: "axes",
        reason: "invalid dimensions or indices".into(),
    }
}
pub(super) fn size(s: &[usize]) -> Result<usize> {
    s.iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n <= isize::MAX as usize / 8)
        .ok_or_else(invalid)
}
fn indices(mut i: usize, s: &[usize]) -> Vec<usize> {
    let mut a = s.to_vec();
    for d in a.iter_mut().rev() {
        let n = *d;
        *d = i % n;
        i /= n;
    }
    a
}
fn offset(s: &[usize], a: &[usize]) -> usize {
    s.iter().zip(a).fold(0, |i, (n, x)| i * n + x)
}
impl Tensor {
    pub fn get(&self, a: &[usize]) -> Result<f64> {
        if a.len() != self.shape.len() || a.iter().zip(&self.shape).any(|(i, n)| i >= n) {
            return Err(invalid());
        }
        Ok(self.data[offset(&self.shape, a)])
    }
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        let mut sorted = axes.to_vec();
        sorted.sort_unstable();
        if !sorted.into_iter().eq(0..self.shape.len()) {
            return Err(invalid());
        }
        let shape = axes.iter().map(|&i| self.shape[i]).collect::<Vec<_>>();
        let mut out = Self::zeros(shape);
        for (i, &x) in self.data.iter().enumerate() {
            let a = indices(i, &self.shape);
            let b = axes.iter().map(|&j| a[j]).collect::<Vec<_>>();
            out.data[offset(&out.shape, &b)] = x;
        }
        Ok(out)
    }
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        let skip = shape
            .len()
            .checked_sub(self.shape.len())
            .ok_or_else(invalid)?;
        if self
            .shape
            .iter()
            .zip(&shape[skip..])
            .any(|(&n, &m)| n != 1 && n != m)
        {
            return Err(invalid());
        }
        let data = (0..size(shape)?)
            .map(|i| {
                let a = indices(i, shape);
                let j = self
                    .shape
                    .iter()
                    .zip(&a[skip..])
                    .fold(0, |j, (n, x)| j * n + x % n);
                self.data[j]
            })
            .collect();
        Self::from_vec(shape.to_vec(), data)
    }
    pub fn sum_axis(&self, axis: usize) -> Result<Self> {
        let mut shape = self.shape.clone();
        if axis >= shape.len() {
            return Err(invalid());
        }
        shape.remove(axis);
        size(&shape)?;
        let mut out = Self::zeros(shape);
        for (i, x) in self.data.iter().enumerate() {
            let mut a = indices(i, &self.shape);
            a.remove(axis);
            out.data[offset(&out.shape, &a)] += x;
        }
        Ok(out)
    }
    pub fn batch_matmul(&self, b: &Self) -> Result<Self> {
        let d = self.shape.len().checked_sub(2).ok_or_else(invalid)?;
        if b.shape.len() != d + 2
            || self.shape[..d] != b.shape[..d]
            || self.shape[d + 1] != b.shape[d]
        {
            return Err(invalid());
        }
        let (m, k, n) = (self.shape[d], b.shape[d], b.shape[d + 1]);
        let mut shape = self.shape.clone();
        shape[d + 1] = n;
        size(&shape)?;
        let mut out = Self::zeros(shape);
        if out.numel() == 0 || k == 0 {
            return Ok(out);
        }
        for t in 0..size(&self.shape[..d])? {
            for i in 0..m {
                for l in 0..k {
                    for j in 0..n {
                        out.data[(t * m + i) * n + j] +=
                            self.data[(t * m + i) * k + l] * b.data[(t * k + l) * n + j];
                    }
                }
            }
        }
        Ok(out)
    }
}
#[test]
fn axes() {
    let x = Tensor::from_vec(vec![2, 1, 2], vec![1., 2., 3., 4.]).unwrap();
    let y = x.permute(&[0, 2, 1]).unwrap();
    assert_eq!(x.batch_matmul(&y).unwrap().data(), [5., 25.]);
    assert_eq!(
        x.broadcast_to(&[2, 3, 2])
            .unwrap()
            .sum_axis(1)
            .unwrap()
            .data(),
        [3., 6., 9., 12.]
    );
    assert!(x.permute(&[0, 1, 1]).is_err());
    assert!(x.get(&[2, 0, 0]).is_err());
    assert!(x.broadcast_to(&[2, 3, 3]).is_err());
}

impl Tensor {
    /// Softmax over an arbitrary nonempty dimension, stabilized by the slice maximum.
    pub fn softmax_axis(&self, axis: usize) -> Result<Self> {
        let n = *self.shape.get(axis).ok_or_else(invalid)?;
        if n == 0 || self.data.iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        let stride = size(&self.shape[axis + 1..])?;
        let mut out = self.clone();
        if self.numel() == 0 {
            return Ok(out);
        }
        for block in out.data.chunks_mut(n * stride) {
            for lane in 0..stride {
                let max = block[lane..]
                    .iter()
                    .step_by(stride)
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.;
                for x in block[lane..].iter_mut().step_by(stride) {
                    *x = (*x - max).exp();
                    sum += *x;
                }
                for x in block[lane..].iter_mut().step_by(stride) {
                    *x /= sum;
                }
            }
        }
        Ok(out)
    }

    /// Vector-Jacobian product for C = A B with matching batch dimensions.
    pub fn batch_matmul_backward(&self, b: &Self, grad: &Self) -> Result<(Self, Self)> {
        let n = self.shape.len();
        if n < 2
            || b.shape.len() != n
            || grad.shape.len() != n
            || self.shape[n - 1] != b.shape[n - 2]
        {
            return Err(invalid());
        }
        let mut axes: Vec<_> = (0..n).collect();
        axes.swap(n - 1, n - 2);
        Ok((
            grad.batch_matmul(&b.permute(&axes)?)?,
            self.permute(&axes)?.batch_matmul(grad)?,
        ))
    }
    pub fn slice_axis(&self, axis: usize, range: std::ops::Range<usize>) -> Result<Self> {
        let mut shape = self.shape.clone();
        let n = *shape.get(axis).ok_or_else(invalid)?;
        if range.start > range.end || range.end > n {
            return Err(invalid());
        }
        shape[axis] = range.len();
        let mut data = Vec::with_capacity(size(&shape)?);
        if !self.data.is_empty() {
            let stride = size(&shape[axis + 1..])?;
            for block in self.data.chunks(n * stride) {
                data.extend_from_slice(&block[range.start * stride..range.end * stride]);
            }
        }
        Self::from_vec(shape, data)
    }
}
#[test]
fn gradients_and_softmax() {
    let a = Tensor::from_vec(vec![1, 1, 2], vec![2., 3.]).unwrap();
    let b = Tensor::from_vec(vec![1, 2, 1], vec![4., 5.]).unwrap();
    let (da, db) = a
        .batch_matmul_backward(&b, &Tensor::ones(vec![1, 1, 1]))
        .unwrap();
    assert_eq!(da.data(), [4., 5.]);
    assert_eq!(db.data(), [2., 3.]);
    let z = Tensor::from_vec(vec![2, 2], vec![1000., -500., 1000., -500.]).unwrap();
    assert_eq!(z.softmax_axis(0).unwrap().data(), [0.5; 4]);
    assert_eq!(z.slice_axis(1, 1..2).unwrap().data(), [-500.; 2]);
    assert!(Tensor::from_vec(vec![usize::MAX, 2], vec![]).is_err());
}
