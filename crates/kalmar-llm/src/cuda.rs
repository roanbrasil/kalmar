//! Row-major projections with weights retained for the decoder lifetime.
use crate::Result;
use cudarc::{
    cublas::{
        sys::cublasOperation_t::{CUBLAS_OP_N, CUBLAS_OP_T},
        CudaBlas, Gemm, GemmConfig,
    },
    driver::{CudaContext, CudaSlice, CudaStream},
};
use std::{collections::HashMap, sync::Arc};

pub(crate) struct Gpu {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    pub weights: HashMap<String, CudaSlice<f32>>,
}

impl Gpu {
    pub fn new(index: usize) -> Result<Self> {
        let stream = CudaContext::new(index)?.default_stream();
        let blas = CudaBlas::new(stream.clone())?;
        Ok(Self {
            stream,
            blas,
            weights: HashMap::new(),
        })
    }
    pub fn upload(&mut self, key: &str, data: &[f32]) -> Result<()> {
        self.weights
            .insert(key.into(), self.stream.clone_htod(data)?);
        Ok(())
    }
    pub fn linear(&self, key: &str, x: &[f32], cols: usize, rows: usize) -> Result<Vec<f32>> {
        let w = &self.weights[key];
        let batch = x.len() / cols;
        if w.len() != rows * cols || x.len() != batch * cols || batch == 0 {
            return Err("Invalid CUDA projection shape".into());
        }
        let input = self.stream.clone_htod(x)?;
        let mut out = self.stream.alloc_zeros::<f32>(batch * rows)?;
        let cfg = GemmConfig {
            transa: CUBLAS_OP_T,
            transb: CUBLAS_OP_N,
            m: rows.try_into()?,
            n: batch.try_into()?,
            k: cols.try_into()?,
            lda: cols.try_into()?,
            ldb: cols.try_into()?,
            ldc: rows.try_into()?,
            alpha: 1.,
            beta: 0.,
        };
        // SAFETY: contiguous buffers above implement W^T [rows,cols] * X [cols,batch]
        // in column-major order on a single stream, with independent output storage.
        unsafe { self.blas.gemm(cfg, w, &input, &mut out) }?;
        Ok(self.stream.clone_dtoh(&out)?)
    }
}
