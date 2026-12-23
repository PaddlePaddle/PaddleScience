import numpy as np
import paddle
import pytest

from ppsci import loss

__all__ = []


def test_non_tensor_return_type():
    """Test for custom functional loss return types."""

    def loss_func_return_tensor(input_dict, label_dict, weight_dict):
        return {"x": (0.5 * (input_dict["x"] - label_dict["x"]) ** 2).sum()}

    def loss_func_return_builtin_float(input_dict, label_dict, weight_dict):
        return {"x": (0.5 * (input_dict["x"] - label_dict["x"]) ** 2).sum().item()}

    wrapped_loss1 = loss.FunctionalLoss(loss_func_return_tensor)
    wrapped_loss2 = loss.FunctionalLoss(loss_func_return_builtin_float)

    input_dict = {"x": paddle.randn([10, 1])}
    label_dict = {"x": paddle.zeros([10, 1])}

    result = wrapped_loss1(input_dict, label_dict)
    assert isinstance(result, dict)
    assert paddle.is_tensor(result["x"])
    with pytest.raises(AssertionError):
        wrapped_loss2(input_dict, label_dict)


def test_functional_loss_weights_and_non_mutation(device):
    """FunctionalLoss applies scalar/dict self.weight out-of-place without mutating caller dicts."""
    ta = paddle.to_tensor(4.0, stop_gradient=False)
    tb = paddle.to_tensor(6.0, stop_gradient=False)
    shared = {"a": ta, "b": tb}

    def return_shared(output_dict, label_dict, weight_dict):
        return shared

    # 1) weight=None returns unscaled losses.
    res_none = loss.FunctionalLoss(return_shared, weight=None)({})
    np.testing.assert_allclose(res_none["a"].numpy(), 4.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(res_none["b"].numpy(), 6.0, rtol=0.0, atol=0.0)

    # 2) Scalar float weight scales every key without mutating `shared`.
    res_float = loss.FunctionalLoss(return_shared, weight=0.5)({})
    assert res_float is not shared
    np.testing.assert_allclose(res_float["a"].numpy(), 2.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(res_float["b"].numpy(), 3.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["a"].numpy(), 4.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["b"].numpy(), 6.0, rtol=0.0, atol=0.0)

    # 3) Scalar int weight scales every key without mutating `shared`.
    res_int = loss.FunctionalLoss(return_shared, weight=2)({})
    assert res_int is not shared
    np.testing.assert_allclose(res_int["a"].numpy(), 8.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(res_int["b"].numpy(), 12.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["a"].numpy(), 4.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["b"].numpy(), 6.0, rtol=0.0, atol=0.0)

    # 3b) Zero scalar and dict weights apply 0.0 scaling instead of being ignored as falsy.
    res_zero = loss.FunctionalLoss(return_shared, weight=0.0)({})
    assert res_zero is not shared
    np.testing.assert_allclose(res_zero["a"].numpy(), 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(res_zero["b"].numpy(), 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["a"].numpy(), 4.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["b"].numpy(), 6.0, rtol=0.0, atol=0.0)

    res_dict_zero = loss.FunctionalLoss(return_shared, weight={"a": 0.0})({})
    assert res_dict_zero is not shared
    np.testing.assert_allclose(res_dict_zero["a"].numpy(), 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(res_dict_zero["b"].numpy(), 6.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["a"].numpy(), 4.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["b"].numpy(), 6.0, rtol=0.0, atol=0.0)

    # 4) Dict weight scales matching keys, leaves absent keys unchanged, and preserves grads.
    res_dict = loss.FunctionalLoss(return_shared, weight={"a": 0.25, "unused": 9.0})({})
    assert res_dict is not shared
    np.testing.assert_allclose(res_dict["a"].numpy(), 1.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(res_dict["b"].numpy(), 6.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["a"].numpy(), 4.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(shared["b"].numpy(), 6.0, rtol=0.0, atol=0.0)

    (res_dict["a"] + res_dict["b"]).backward()
    np.testing.assert_allclose(ta.grad.numpy(), 0.25, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(tb.grad.numpy(), 1.0, rtol=0.0, atol=0.0)

    # 5) Return-type validation still fires when weight is configured.
    with pytest.raises(AssertionError):
        loss.FunctionalLoss(lambda o, l, w: paddle.to_tensor(1.0), weight=2.0)({})
    with pytest.raises(AssertionError):
        loss.FunctionalLoss(lambda o, l, w: {"a": 1.0}, weight={"a": 2.0})({})


if __name__ == "__main__":
    pytest.main()
