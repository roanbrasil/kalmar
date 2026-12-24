use kalmar_core::{KalmarError, Matrix, Result};
use ndarray::{IxDyn, OwnedRepr};
use ndarray_npy::{NpzReader, ReadNpyError, ReadNpzError};
use std::{fs::File, path::Path};

fn invalid(reason: impl ToString) -> KalmarError {
    KalmarError::InvalidParameter {
        name: "npz",
        reason: reason.to_string(),
    }
}

/// List members of a NumPy archive without extracting them.
pub fn npz_names(path: impl AsRef<Path>) -> Result<Vec<String>> {
    NpzReader::new(File::open(path).map_err(invalid)?)
        .map_err(invalid)?
        .names()
        .map_err(invalid)
}

/// Load one numeric NumPy vector or matrix. Vectors become a single column.
/// Iterating in logical order also handles archives saved from Fortran-contiguous arrays.
pub fn read_npz(path: impl AsRef<Path>, key: &str) -> Result<Matrix> {
    let mut file = NpzReader::new(File::open(path).map_err(invalid)?).map_err(invalid)?;
    macro_rules! load {
        ($($ty:ty),*)=>{$(
            match file.by_name::<OwnedRepr<$ty>,IxDyn>(key){
                Ok(array)=>{
                    let (rows,cols)=match array.shape(){[rows]=>(*rows,1),[rows,cols]=>(*rows,*cols),_=>return Err(invalid("expected a vector or 2D array"))};
                    return Matrix::new(rows,cols,array.iter().map(|&v|v as f64).collect())
                }
                Err(ReadNpzError::Npy(ReadNpyError::WrongDescriptor(_)))=>{},
                Err(e)=>return Err(invalid(e))
            }
        )*};
    }
    load!(f64, f32, i64, i32, i16, i8, u64, u32, u16, u8);
    Err(invalid(format!("unsupported dtype in {key}")))
}
