//! Pure-Rust NumPy `.npy` v1.0 serializer/deserializer for dense `f64` (`<f8`) tensors.

use kalmar_core::{KalmarError, Result};

use crate::Tensor;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Serializes a C-contiguous `f64` [`Tensor`] to NumPy `.npy` v1.0 bytes.
pub fn to_npy_bytes(tensor: &Tensor) -> Vec<u8> {
    let shape_str = if tensor.shape().len() == 1 {
        format!("({},)", tensor.shape()[0])
    } else {
        let parts: Vec<String> = tensor.shape().iter().map(|d| d.to_string()).collect();
        format!("({})", parts.join(", "))
    };
    let mut header = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': {shape_str}, }}");
    // Align (6 magic + 2 version + 2 header_len + header.len() + 1 newline) to 64 bytes.
    let prefix = 10 + header.len() + 1;
    let pad = (64 - (prefix % 64)) % 64;
    for _ in 0..pad {
        header.push(' ');
    }
    header.push('\n');

    let mut out = Vec::with_capacity(10 + header.len() + tensor.data().len() * 8);
    out.extend_from_slice(NPY_MAGIC);
    out.push(1); // major version
    out.push(0); // minor version
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in tensor.data() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Moves values stored in Fortran order (first index fastest) to C order (last index fastest).
fn fortran_to_c(shape: &[usize], data: &[f64]) -> Vec<f64> {
    (0..data.len())
        .map(|i| {
            let (mut rest, mut source, mut stride) = (i, 0, data.len());
            for &dim in shape.iter().rev() {
                stride /= dim;
                source += rest % dim * stride;
                rest /= dim;
            }
            data[source]
        })
        .collect()
}

/// Deserializes an `f64` (`<f8`) NumPy `.npy` v1.0 byte slice into a [`Tensor`]. Arrays in Fortran
/// order are converted to C order.
pub fn from_npy_bytes(bytes: &[u8]) -> Result<Tensor> {
    if bytes.len() < 10 || &bytes[..6] != NPY_MAGIC {
        return Err(KalmarError::InvalidParameter {
            name: "npy",
            reason: "invalid .npy magic header".into(),
        });
    }
    if bytes[6] != 1 {
        return Err(KalmarError::InvalidParameter {
            name: "npy",
            reason: format!("unsupported .npy version: {}.{}", bytes[6], bytes[7]),
        });
    }
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let data_start = 10 + header_len;
    if bytes.len() < data_start {
        return Err(KalmarError::InvalidParameter {
            name: "npy",
            reason: "truncated .npy header".into(),
        });
    }
    let header =
        std::str::from_utf8(&bytes[10..data_start]).map_err(|_| KalmarError::InvalidParameter {
            name: "npy",
            reason: "header is not valid UTF-8".into(),
        })?;
    if !header.contains("'<f8'") {
        return Err(KalmarError::InvalidParameter {
            name: "npy",
            reason: "only little-endian f64 ('<f8') is currently supported".into(),
        });
    }
    let fortran_order = match header.split_once("'fortran_order':") {
        Some((_, v)) if v.trim_start().starts_with("True") => true,
        Some((_, v)) if v.trim_start().starts_with("False") => false,
        _ => {
            return Err(KalmarError::InvalidParameter {
                name: "npy",
                reason: "missing or invalid 'fortran_order' field in header".into(),
            });
        }
    };
    let shape_key = header
        .find("'shape':")
        .ok_or_else(|| KalmarError::InvalidParameter {
            name: "npy",
            reason: "missing 'shape' field in header".into(),
        })?;
    let open = header[shape_key..]
        .find('(')
        .ok_or_else(|| KalmarError::InvalidParameter {
            name: "npy",
            reason: "missing '(' in shape".into(),
        })?
        + shape_key
        + 1;
    let close = header[open..]
        .find(')')
        .ok_or_else(|| KalmarError::InvalidParameter {
            name: "npy",
            reason: "missing ')' in shape".into(),
        })?
        + open;
    let shape: Vec<usize> = header[open..close]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| KalmarError::InvalidParameter {
                    name: "npy",
                    reason: format!("invalid shape dimension `{s}`"),
                })
        })
        .collect::<Result<Vec<_>>>()?;

    let payload = &bytes[data_start..];
    if !payload.len().is_multiple_of(8) {
        return Err(KalmarError::InvalidParameter {
            name: "npy",
            reason: "payload byte length is not a multiple of 8".into(),
        });
    }
    let data: Vec<f64> = payload
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    let tensor = Tensor::from_vec(shape, data)?;
    if fortran_order {
        let data = fortran_to_c(tensor.shape(), tensor.data());
        return Tensor::from_vec(tensor.shape().to_vec(), data);
    }
    Ok(tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_roundtrip_preserves_shape_and_values() {
        let t = Tensor::from_vec(vec![2, 3], vec![1.0, 2.5, -3.0, 4.0, 5.25, 6.0]).unwrap();
        let bytes = to_npy_bytes(&t);
        assert_eq!(&bytes[..6], NPY_MAGIC);
        let back = from_npy_bytes(&bytes).unwrap();
        assert_eq!(back, t);
    }

    /// Files written by `np.save`, in Fortran order (`f_*`) and in C order (`c_*`).
    #[test]
    fn npy_files_from_numpy_load_in_both_orders() {
        let expected = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let f2 = include_bytes!("../tests/data/f_2d.npy");
        assert_eq!(from_npy_bytes(f2).unwrap(), expected);
        let c2 = include_bytes!("../tests/data/c_2d.npy");
        assert_eq!(from_npy_bytes(c2).unwrap(), expected);
        let f3 = from_npy_bytes(include_bytes!("../tests/data/f_3d.npy")).unwrap();
        let counted = (0..24).map(f64::from).collect();
        assert_eq!(f3, Tensor::from_vec(vec![2, 3, 4], counted).unwrap());
    }

    #[test]
    fn npy_requires_a_valid_fortran_order() {
        let good = to_npy_bytes(&Tensor::zeros(vec![2]));
        for (from, to) in [("False", "Maybe"), ("fortran_order", "fortran_ardor")] {
            let at = good
                .windows(from.len())
                .position(|w| w == from.as_bytes())
                .unwrap();
            let mut bad = good.clone();
            bad[at..at + to.len()].copy_from_slice(to.as_bytes());
            assert!(from_npy_bytes(&bad).is_err(), "{to}");
        }
    }
}
