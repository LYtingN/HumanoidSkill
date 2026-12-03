"""LoraOnnx: the graph is unchanged at the start, only the adapters train, and the merged matrices reproduce it."""
import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from hskill.s0.onnx_torch import LoraOnnx, OnnxTorch, TrainableOnnx


def tiny():
    rng = np.random.default_rng(0)
    init = [numpy_helper.from_array(rng.normal(size=(6, 5)).astype(np.float32), "policy.decoder.net.0.weight"),
            numpy_helper.from_array(rng.normal(size=(6,)).astype(np.float32), "policy.decoder.net.0.bias"),
            numpy_helper.from_array(rng.normal(size=(3, 6)).astype(np.float32), "policy.decoder.net.2.weight"),
            numpy_helper.from_array(rng.normal(size=(3,)).astype(np.float32), "policy.decoder.net.2.bias")]
    nodes = [helper.make_node("Gemm", ["x", "policy.decoder.net.0.weight", "policy.decoder.net.0.bias"], ["h"], transB=1),
             helper.make_node("Elu", ["h"], ["r"]),
             helper.make_node("Gemm", ["r", "policy.decoder.net.2.weight", "policy.decoder.net.2.bias"], ["y"], transB=1)]
    graph = helper.make_graph(nodes, "tiny", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 5])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 3])], init)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


def test_adapters_start_as_the_graph_and_merge_back():
    torch.manual_seed(0)
    graph, x = OnnxTorch(tiny(), "cpu"), torch.randn(7, 5)
    before = graph.evaluate(["y"], {"x": x})[0].clone()
    released = {k: v.clone() for k, v in graph.constants.items()}
    lora = LoraOnnx(graph, ("policy.decoder.",), rank=2)
    assert lora.names == ["policy.decoder.net.0.weight", "policy.decoder.net.2.weight"]
    assert torch.equal(lora(["y"], {"x": x})[0], before)

    opt = torch.optim.Adam(lora.parameters(), lr=0.05)
    target = torch.randn(7, 3)
    first = None
    for _ in range(60):
        loss = (lora(["y"], {"x": x})[0] - target).square().mean()
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        lora.refresh()
    assert loss.item() < 0.7 * first
    # The released matrices and the biases are untouched; inference reads the merged matrices.
    assert all(torch.equal(base, released[name]) for name, base in zip(lora.names, lora.base))
    assert torch.equal(graph.constants["policy.decoder.net.0.bias"], released["policy.decoder.net.0.bias"])
    with torch.no_grad():
        trained = graph.evaluate(["y"], {"x": x})[0]
    assert not graph.constants["policy.decoder.net.0.weight"].requires_grad
    assert not torch.allclose(trained, before)

    # The saved (merged) weights reproduce the adapted graph in a fresh one, as --tracker-weights loads them.
    fresh = OnnxTorch(tiny(), "cpu")
    TrainableOnnx(fresh, ("policy.decoder.",)).load_weights_dict(lora.weights_dict())
    with torch.no_grad():
        assert torch.allclose(fresh.evaluate(["y"], {"x": x})[0], trained, atol=1e-6)

    # A resumed run restores the adapters.
    again = LoraOnnx(OnnxTorch(tiny(), "cpu"), ("policy.decoder.",), rank=2)
    again.load_state_dict(lora.state_dict())
    again.refresh()
    with torch.no_grad():
        assert torch.allclose(again.graph.evaluate(["y"], {"x": x})[0], trained, atol=1e-6)
