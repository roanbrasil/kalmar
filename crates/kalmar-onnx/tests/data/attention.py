"""Generate a deterministic single-head scaled dot-product attention fixture."""
from pathlib import Path
import onnx
from onnx import helper as h, TensorProto as T

def tensor(name):
    return h.make_tensor_value_info(name, T.FLOAT, [1, 2, 2])

graph = h.make_graph([
    h.make_node("Transpose", ["k"], ["kt"], perm=[0, 2, 1]),
    h.make_node("MatMul", ["q", "kt"], ["scores"]),
    h.make_node("Div", ["scores", "scale"], ["scaled"]),
    h.make_node("Add", ["scaled", "mask"], ["masked"]),
    h.make_node("Softmax", ["masked"], ["weights"], axis=-1),
    h.make_node("MatMul", ["weights", "v"], ["context"]),
], "attention", list(map(tensor, ["q", "k", "v", "mask"])),
    [tensor("context"), tensor("weights")],
    [h.make_tensor("scale", T.FLOAT, [], [2**0.5])])
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).with_suffix(".onnx"))
