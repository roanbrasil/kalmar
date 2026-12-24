"""Rebuild the small interoperability fixtures with NumPy and PyArrow."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

root = Path(__file__).parent
x = np.array([[1.25, 2.0], [3.5, -4.0], [0.0, 6.0]], dtype=np.float32)
np.savez_compressed(root / "samples.npz", x=np.asfortranarray(x),
                    y=np.arange(3, dtype=np.int64), z=x.astype(np.float64),
                    invalid=x.reshape(1, 3, 2))
np.savez(root / "plain.npz", x)
pq.write_table(pa.table({"left": x[:, 0], "right": x[:, 1].astype(np.int32)}),
               root / "samples.parquet", compression="snappy")
