"""Train a small affine regressor in Python and export a portable ONNX graph."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from sklearn.linear_model import LinearRegression

x = np.array([[0, 0], [1, 0], [0, 1], [2, 3], [-1, 1]], dtype=np.float64)
model = LinearRegression().fit(x, 2 * x[:, 0] - 3 * x[:, 1] + 1)
np.testing.assert_allclose(model.predict([[1, 2], [3, -1]]), [-3, 10])
for dtype, kind, name in [(np.float32, TensorProto.FLOAT, "linear"), (np.float64, TensorProto.DOUBLE, "double")]:
    graph = helper.make_graph([
        helper.make_node("MatMul", ["features", "weights"], ["product"]),
        helper.make_node("Add", ["product", "bias"], ["scores"]),
    ], "regression",
        [helper.make_tensor_value_info("features", kind, ["batch", 2])],
        [helper.make_tensor_value_info("scores", kind, ["batch", 1])],
        [numpy_helper.from_array(model.coef_.astype(dtype).reshape(2, 1), "weights"),
         numpy_helper.from_array(np.array([model.intercept_], dtype=dtype), "bias")])
    artifact = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(artifact)
    onnx.save(artifact, Path(__file__).parent / (name + ".onnx"))
