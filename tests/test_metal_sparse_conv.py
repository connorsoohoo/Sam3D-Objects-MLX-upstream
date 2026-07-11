# Regression tests for the Metal backends (SPARSE_BACKEND=metal,
# SPARSE_ATTN_BACKEND=metal_fa).
#
# Covers:
# - MetalSubMConv3d with kernel_size=3 matches the pure-PyTorch fallback
# - MetalSubMConv3d with kernel_size=1 (mesh decoder skip connections) works
#   and matches the fallback (previously crashed: "cannot reshape array of
#   size ... into shape (27,...)")
# - No NaNs are introduced by the Metal path (fp32 and fp16 features)
# - metal_masked_sdpa matches the PyTorch masked_sdpa reference
#   (both Metal modules previously read results from a garbage pointer:
#   MTLBuffer.contents() readback used id() of the PyObjC wrapper)
#
# Run: .venv/bin/python -m pytest tests/test_metal_sparse_conv.py -v

import os
import sys

os.environ.setdefault("SPARSE_BACKEND", "metal")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.conv.conv_metal import (
    MetalSparseConvTensor,
    MetalSubMConv3d,
    is_metal_available,
)

pytestmark = pytest.mark.skipif(
    not is_metal_available(), reason="Metal (PyObjC) not available"
)


def make_sparse_tensor(n_voxels, in_channels, spatial_shape, dtype=torch.float32, seed=0):
    """Random sparse tensor with unique coordinates."""
    torch.manual_seed(seed)
    D, H, W = spatial_shape
    flat = torch.randperm(D * H * W)[:n_voxels]
    coords = torch.zeros(n_voxels, 4, dtype=torch.int32)
    coords[:, 1] = flat // (H * W)
    coords[:, 2] = (flat % (H * W)) // W
    coords[:, 3] = flat % W
    features = torch.randn(n_voxels, in_channels, dtype=dtype)
    return MetalSparseConvTensor(features, coords, spatial_shape, batch_size=1)


def reference_output(conv, data):
    """Pure-PyTorch gather/einsum reference on CPU."""
    return conv._forward_fallback(data)


@pytest.mark.parametrize("kernel_size", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_metal_subm_conv_matches_fallback(kernel_size, dtype):
    n, c_in, c_out = 500, 16, 24
    spatial_shape = (32, 32, 32)
    data = make_sparse_tensor(n, c_in, spatial_shape, dtype=dtype)

    conv = MetalSubMConv3d(c_in, c_out, kernel_size=kernel_size)
    torch.manual_seed(1)
    with torch.no_grad():
        conv.conv.weight.normal_(0, 0.1)
        conv.conv.bias.normal_(0, 0.1)

    with torch.no_grad():
        out_metal = conv._forward_metal(data)
        out_ref = reference_output(conv, data)

    assert not torch.isnan(out_metal).any(), (
        f"Metal output contains NaN (K={kernel_size}, dtype={dtype})"
    )
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(
        out_metal.float(), out_ref.float(), atol=atol, rtol=1e-3
    )


@pytest.mark.parametrize("kernel_size", [1, 3])
def test_metal_subm_conv_no_bias(kernel_size):
    n, c_in, c_out = 200, 8, 8
    data = make_sparse_tensor(n, c_in, (16, 16, 16))
    conv = MetalSubMConv3d(c_in, c_out, kernel_size=kernel_size, bias=False)
    with torch.no_grad():
        out_metal = conv._forward_metal(data)
        out_ref = reference_output(conv, data)
    assert not torch.isnan(out_metal).any()
    torch.testing.assert_close(out_metal, out_ref, atol=1e-4, rtol=1e-3)


def test_mesh_decoder_skip_connection_shape():
    """1x1x1 conv with the exact channel dims from decoder_mesh.py skip path
    (768 -> 192): previously raised 'cannot reshape array of size 147456
    into shape (27,768,192)'."""
    n, c_in, c_out = 100, 768, 192
    data = make_sparse_tensor(n, c_in, (16, 16, 16))
    conv = MetalSubMConv3d(c_in, c_out, kernel_size=1)
    with torch.no_grad():
        out = conv._forward_metal(data)
    assert out.shape == (n, c_out)
    assert not torch.isnan(out).any()


def test_large_voxel_count_no_nan():
    """SLAT-scale voxel count: catch garbage/NaN from buffer readback."""
    n, c_in, c_out = 6000, 32, 32
    data = make_sparse_tensor(n, c_in, (64, 64, 64), dtype=torch.float16)
    conv = MetalSubMConv3d(c_in, c_out, kernel_size=3)
    with torch.no_grad():
        out_metal = conv._forward_metal(data)
        out_ref = reference_output(conv, data)
    assert not torch.isnan(out_metal).any(), "Metal output contains NaN at SLAT scale"
    torch.testing.assert_close(
        out_metal.float(), out_ref.float(), atol=2e-2, rtol=1e-3
    )


@pytest.mark.parametrize(
    "q_seqlen,kv_seqlen",
    [
        ([100, 200], [100, 200]),  # block-diagonal self-attention
        ([150], [500]),            # cross-attention
    ],
)
def test_metal_flash_attention_matches_sdpa(q_seqlen, kv_seqlen):
    from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.metal_flash_attn import (
        is_metal_attention_available,
        metal_masked_sdpa,
    )
    from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.attention.masked_sdpa import (
        masked_sdpa,
    )

    if not is_metal_attention_available():
        pytest.skip("Metal attention not available")

    torch.manual_seed(0)
    H, D = 8, 64
    q = torch.randn(1, sum(q_seqlen), H, D)
    k = torch.randn(1, sum(kv_seqlen), H, D)
    v = torch.randn(1, sum(kv_seqlen), H, D)

    out_metal = metal_masked_sdpa(q, k, v, q_seqlen, kv_seqlen)
    out_ref = masked_sdpa(q, k, v, q_seqlen, kv_seqlen)

    assert not torch.isnan(out_metal).any(), "Metal attention output contains NaN"
    torch.testing.assert_close(out_metal, out_ref, atol=1e-4, rtol=1e-3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
