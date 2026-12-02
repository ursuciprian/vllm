# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Qwen3.8-Flash-Next TP=1 prefill and decode optimizations."""

from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import vllm.envs as envs


def test_env_compile_factors_for_tp1_knobs() -> None:
    factors = envs.compile_factors()
    assert "VLLM_PLE_MMAP_STREAM_GATHER" not in factors
    assert "VLLM_PLE_MMAP_STREAM_WILLNEED" not in factors
    assert "VLLM_QWEN38_FUSED_HC_UP" in factors
    assert "VLLM_FUSED_SHARED_EXPERT_GATE" in factors


def test_ple_host_gather_matches_page_cache_rows_and_dedups_pages() -> None:
    from vllm.models.qwen3_8_flash_next.ple_mmap import HostGather, PageCacheRows

    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as td:
        shard_rows = 256
        data_w = rng.integers(0, 255, size=(1024, 80), dtype=np.uint8)
        data_s = rng.integers(0, 255, size=(1024, 10), dtype=np.uint8)
        pw = os.path.join(td, "w.bin")
        ps = os.path.join(td, "s.bin")
        data_w.tofile(pw)
        data_s.tofile(ps)

        rows = PageCacheRows(
            table_rows=1024,
            shard_rows=shard_rows,
            shard_start=128,
            shard_end=896,
            row_bytes=(80, 10),
            willneed_max=1024,
        )
        for sh in range(4):
            rows.add_source(0, sh, pw, sh * shard_rows * 80)
            rows.add_source(1, sh, ps, sh * shard_rows * 10)
        rows.freeze()

        cap = 640
        ids_np = np.zeros((cap,), dtype=np.int64)
        out_np = (
            np.empty((cap, 80), dtype=np.uint8),
            np.empty((cap, 10), dtype=np.uint8),
        )
        out_c = (
            np.empty((cap, 80), dtype=np.uint8),
            np.empty((cap, 10), dtype=np.uint8),
        )
        hg = HostGather(rows, ids_np, out_c)
        for cnt in (0, 1, 16, 80, 320, 640):
            if cnt:
                ids_np[:cnt] = rng.integers(0, 1024, size=(cnt,), dtype=np.int64)
                ids_np[0] = -1
                if cnt > 1:
                    ids_np[1] = 950  # past shard_end -> zeroed
                if cnt > 2:
                    ids_np[2] = ids_np[min(3, cnt - 1)]  # shared 4 KiB page
            rows.gather(ids_np[:cnt], out_np)
            hg(cnt)
            assert np.array_equal(out_np[0][:cnt], out_c[0][:cnt])
            assert np.array_equal(out_np[1][:cnt], out_c[1][:cnt])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("m_rows", (1, 5, 20, 40, 256, 2048))
def test_fused_shared_expert_gate_mul_matches_pytorch(m_rows: int) -> None:
    from vllm.model_executor.models.qwen2_moe import _fused_shared_expert_gate_mul_kernel

    torch.manual_seed(13 + m_rows)
    device = torch.device("cuda", 0)
    hidden = 2560
    x = (torch.randn(m_rows, hidden, device=device) * 0.3).bfloat16()
    w = (torch.randn(1, hidden, device=device) * 0.2).bfloat16()
    base = (torch.randn(m_rows, hidden, device=device) * 0.3).bfloat16()
    got = base.clone()

    ref = F.sigmoid(F.linear(x, w)) * base
    _fused_shared_expert_gate_mul_kernel[(m_rows,)](
        x, w, got, x.stride(0), got.stride(0), K=hidden, BLOCK_K=1024, num_warps=4
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("m_rows", (128, 1264, 3024))
def test_fused_hc_up_gate_mean_kernel_matches_b12x_reference(m_rows: int) -> None:
    import triton
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled import _a16_dequant
    from b12x.norm.hyperconnection import _kernels as hc_kern

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.qwen3_8_flash_next.hyperconnection import (
        _hc_up_gate_mean_prefill_kernel,
    )

    torch.manual_seed(77 + m_rows)
    device = torch.device("cuda", 0)
    hidden, rank, streams = 2560, 320, 4
    width = hidden * streams
    w_raw = (torch.randn(width, rank, device=device) * 0.1).bfloat16()
    w_fp8, w_sc = mxfp8_e4m3_quantize(w_raw)
    packed = blockscaled.pack_weight(w_fp8, w_sc.view(torch.uint8))
    w_dq = _a16_dequant.dequantize(packed.weight.values, packed.weight.scale_mma)[:, :rank]

    bottleneck = (torch.randn(m_rows, rank, device=device) * 0.4).bfloat16()
    normalized = (torch.randn(m_rows, width, device=device) * 0.4).bfloat16()

    logits_ref = F.linear(bottleneck, w_dq)
    out_ref = torch.empty((m_rows, hidden), device=device, dtype=torch.bfloat16)
    hc_kern._gate_mean_kernel[(m_rows, 10)](
        normalized, logits_ref, out_ref, hidden, streams, 256, num_warps=4
    )

    out_fused = torch.empty((m_rows, hidden), device=device, dtype=torch.bfloat16)
    sc_rows = packed.weight.scale_rows.reshape(width, -1).view(torch.uint8)
    grid = (triton.cdiv(m_rows, 64) * (hidden // 64),)
    _hc_up_gate_mean_prefill_kernel[grid](
        bottleneck,
        packed.weight.values.view(torch.uint8),
        sc_rows,
        normalized,
        out_fused,
        m_rows,
        bottleneck.stride(0),
        packed.weight.values.stride(0),
        sc_rows.stride(0),
        normalized.stride(0),
        out_fused.stride(0),
        H=hidden,
        K=rank,
        STREAMS=streams,
        BLOCK_M=64,
        BLOCK_H=64,
        BLOCK_K=32,
        GROUP_M=8,
        num_stages=2,
        num_warps=4,
    )
    torch.cuda.synchronize(device)
    cos = F.cosine_similarity(out_ref.float().flatten(), out_fused.float().flatten(), dim=0)
    assert cos.item() >= 0.99999
    torch.testing.assert_close(out_fused, out_ref, rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_hc_up_gate_mean_op_falls_back_below_128_and_under_capture() -> None:
    from vllm.models.qwen3_8_flash_next import hyperconnection as hc_mod

    device = torch.device("cuda", 0)
    bottleneck = torch.zeros((40, 320), device=device, dtype=torch.bfloat16)
    normalized = torch.zeros((40, 10240), device=device, dtype=torch.bfloat16)
    out = torch.empty((40, 2560), device=device, dtype=torch.bfloat16)

    fake_layer = type("Layer", (), {"b12x_mxfp8_packed_weight": object()})()
    with (
        patch.object(hc_mod, "b12x_layer", return_value=fake_layer),
        patch.object(hc_mod, "run_b12x_blockscaled_linear", return_value=normalized) as mock_bs,
        patch.object(hc_mod.torch.ops.b12x, "hyperconnection_gate_mean") as mock_gm,
    ):
        hc_mod._hc_up_gate_mean_op(bottleneck, normalized, out, "up", 1, 4, 2560, 320)
        assert mock_bs.call_count == 1
        assert mock_gm.call_count == 1

    big_b = torch.zeros((128, 320), device=device, dtype=torch.bfloat16)
    big_n = torch.zeros((128, 10240), device=device, dtype=torch.bfloat16)
    big_out = torch.empty((128, 2560), device=device, dtype=torch.bfloat16)
    with (
        patch.object(hc_mod, "b12x_layer", return_value=fake_layer),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
        patch.object(hc_mod, "run_b12x_blockscaled_linear", return_value=big_n) as mock_bs,
        patch.object(hc_mod.torch.ops.b12x, "hyperconnection_gate_mean") as mock_gm,
    ):
        hc_mod._hc_up_gate_mean_op(big_b, big_n, big_out, "up", 1, 4, 2560, 320)
        assert mock_bs.call_count == 1
        assert mock_gm.call_count == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_mtp_attn_target_routes_only_mtp_attn_and_skips_mlp_gate() -> None:
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.models.qwen3_8_flash_next import hyperconnection as hc_mod

    targets_saved = hc_mod._HC_MXFP8_TARGETS
    try:
        hc_mod._HC_MXFP8_TARGETS = frozenset({"hc", "mtp_attn"})
        qkv_lin = type("FakeLinear", (), {"quant_method": UnquantizedLinearMethod()})()
        o_lin = type("FakeLinear", (), {"quant_method": UnquantizedLinearMethod()})()
        gate_lin = type("FakeLinear", (), {"quant_method": UnquantizedLinearMethod()})()
        with patch.object(hc_mod, "_hc_mxfp8_method", return_value=object()):
            assert hc_mod.maybe_route_hc_mxfp8(qkv_lin, "mtp_attn") is True
            assert hc_mod.maybe_route_hc_mxfp8(o_lin, "mtp_attn") is True
            assert hc_mod.maybe_route_hc_mxfp8(gate_lin, "mtp") is False
        assert isinstance(qkv_lin.quant_method, hc_mod.HcMxfp8LinearMethod)
        assert isinstance(o_lin.quant_method, hc_mod.HcMxfp8LinearMethod)
        assert type(gate_lin.quant_method) is UnquantizedLinearMethod
    finally:
        hc_mod._HC_MXFP8_TARGETS = targets_saved
