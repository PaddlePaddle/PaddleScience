import numpy as np
import paddle
import pytest

from ppsci import loss

__all__ = []


def test_chamfer_loss():
    """Test for chamfer distance loss."""
    N1 = 100
    N2 = 50
    output_dict = {"s1": paddle.randn([1, N1, 3])}
    label_dict = {"s1": paddle.randn([1, N2, 3])}
    chamfer_loss = loss.ChamferLoss()
    result = chamfer_loss(output_dict, label_dict)

    loss_cd_s1 = 0.0
    for i in range(N1):
        min_i = None
        for j in range(N2):
            disij = ((output_dict["s1"][0, i] - label_dict["s1"][0, j]) ** 2).sum()
            if min_i is None or disij < min_i:
                min_i = disij
        loss_cd_s1 += min_i
    loss_cd_s1 /= N1

    loss_cd_s2 = 0.0
    for j in range(N2):
        min_j = None
        for i in range(N1):
            disij = ((output_dict["s1"][0, i] - label_dict["s1"][0, j]) ** 2).sum()
            if min_j is None or disij < min_j:
                min_j = disij
        loss_cd_s2 += min_j
    loss_cd_s2 /= N2

    expected = loss_cd_s1 + loss_cd_s2
    np.testing.assert_allclose(
        expected.item(), result["s1"].item(), rtol=1e-5, atol=1e-6
    )


def test_chamfer_loss_arbitrary_dim_and_batch(device):
    """ChamferLoss supports arbitrary point dimension D (2D, 3D, 4D), batching, and exact grads."""
    # 1) 2D point clouds with batch size B=2, N1=2, N2=4 (powers of 2 -> exact float32 math).
    s1_2d = paddle.to_tensor(
        [
            [[0.0, 0.0], [2.0, 0.0]],
            [[1.0, 1.0], [1.0, 3.0]],
        ],
        stop_gradient=False,
    )
    s2_2d = paddle.to_tensor(
        [
            [[0.0, 1.0], [2.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            [[1.0, 1.0], [1.0, 1.0], [1.0, 5.0], [1.0, 5.0]],
        ]
    )
    # Batch 0:
    #   s1->s2 min sq dists: [1, 0]; s2->s1 min sq dists: [1, 0, 0, 1]
    # Batch 1:
    #   s1->s2 min sq dists: [0, 4]; s2->s1 min sq dists: [0, 0, 4, 4]
    # mean(s1->s2) = (1 + 0 + 0 + 4) / 4 = 1.25
    # mean(s2->s1) = (1 + 0 + 0 + 1 + 0 + 0 + 4 + 4) / 8 = 1.25
    # total = 2.5
    res_2d = loss.ChamferLoss()({"p": s1_2d}, {"p": s2_2d})["p"]
    np.testing.assert_allclose(res_2d.numpy(), 2.5, rtol=0.0, atol=0.0)
    res_2d.backward()
    assert np.all(np.isfinite(s1_2d.grad.numpy()))
    # Verify exact gradient on s1_2d[0, 0] = (0, 0): matched with s2[0, 0] = (0, 1)
    # in both directions -> d/dy = 2*(0 - 1)*(1/4 + 1/8) = -0.75, d/dx = 0.0.
    np.testing.assert_allclose(
        s1_2d.grad.numpy()[0, 0],
        np.array([0.0, -0.75], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

    # 2) 3D and 4D point clouds with batch size B=2 and weight scaling.
    s1_3d = paddle.to_tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]]]
    )
    s2_3d = paddle.to_tensor(
        [[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], [[0.0, 0.0, 2.0], [0.0, 2.0, 4.0]]]
    )
    # s1->s2 min sq dists: [0, 1, 0, 4] -> mean 1.25; s2->s1 symmetric -> mean 1.25; sum = 2.5
    res_3d = loss.ChamferLoss(weight=0.5)({"p": s1_3d}, {"p": s2_3d})["p"]
    np.testing.assert_allclose(res_3d.numpy(), 1.25, rtol=0.0, atol=0.0)

    s1_4d = paddle.to_tensor([[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]]])
    s2_4d = paddle.to_tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 2.0]]])
    # s1->s2: [1, 0] mean 0.5; s2->s1: [1, 0] mean 0.5 -> total 1.0
    res_4d = loss.ChamferLoss()({"p": s1_4d}, {"p": s2_4d})["p"]
    np.testing.assert_allclose(res_4d.numpy(), 1.0, rtol=0.0, atol=0.0)


def test_chamfer_loss_shape_validation(device):
    """ChamferLoss raises ValueError on non-3D inputs or batch/dim mismatches."""
    fn = loss.ChamferLoss()

    with pytest.raises(ValueError, match="3D tensors"):
        fn({"p": paddle.zeros([4, 3])}, {"p": paddle.zeros([1, 4, 3])})
    with pytest.raises(ValueError, match="3D tensors"):
        fn({"p": paddle.zeros([1, 4, 3])}, {"p": paddle.zeros([4, 3])})
    with pytest.raises(ValueError, match="3D tensors"):
        fn({"p": paddle.zeros([1, 2, 4, 3])}, {"p": paddle.zeros([1, 4, 3])})
    with pytest.raises(ValueError):
        fn({"p": paddle.zeros([2, 4, 3])}, {"p": paddle.zeros([3, 4, 3])})
    with pytest.raises(ValueError):
        fn({"p": paddle.zeros([2, 4, 2])}, {"p": paddle.zeros([2, 4, 3])})


def test_chamfer_loss_to_static_dynamic_shape(device):
    """ChamferLoss traces under full_graph=True with dynamic batch and point dimensions."""
    fn = loss.ChamferLoss()

    def run_chamfer(s1, s2):
        return fn({"p": s1}, {"p": s2})["p"]

    # Use dyadic counts (B=2, N1=2, N2=4) so mean divisions are exact in float32
    # across eager and CINN static execution.
    for point_dim, s1_data, s2_data in [
        (
            3,
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]]],
            [
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                ],
                [
                    [0.0, 0.0, 2.0],
                    [0.0, 2.0, 4.0],
                    [0.0, 0.0, 6.0],
                    [0.0, 0.0, 6.0],
                ],
            ],
        ),
        (
            2,
            [[[0.0, 0.0], [2.0, 0.0]], [[1.0, 1.0], [1.0, 3.0]]],
            [
                [[0.0, 1.0], [2.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
                [[1.0, 1.0], [1.0, 1.0], [1.0, 5.0], [1.0, 5.0]],
            ],
        ),
    ]:
        spec = paddle.static.InputSpec(shape=[None, None, point_dim], dtype="float32")
        static_fn = paddle.jit.to_static(
            run_chamfer, input_spec=[spec, spec], full_graph=True
        )
        s1 = paddle.to_tensor(s1_data, dtype="float32")
        s2 = paddle.to_tensor(s2_data, dtype="float32")
        eager_out = run_chamfer(s1, s2)
        static_out = static_fn(s1, s2)
        np.testing.assert_allclose(
            static_out.numpy(), eager_out.numpy(), rtol=0.0, atol=0.0
        )


if __name__ == "__main__":
    pytest.main()
