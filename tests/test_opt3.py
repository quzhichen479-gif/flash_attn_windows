"""Numerical KV-cache and packed LSE checks for the candidate wheel on sm_120."""

from importlib.metadata import version

import pytest
import torch

import flash_attn_2_cuda as native
from flash_attn import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache


@pytest.fixture(scope="module", autouse=True)
def runtime():
    assert hasattr(native, "fwd_kvcache_inference"), "Install the candidate wheel"
    assert torch.cuda.get_device_capability() == (12, 0)
    torch.manual_seed(120)


def reference(q, k, v, window=(-1, -1)):
    """FP32 output and the extension's +inf LSE sentinel for empty key rows."""
    if not k.size(1):
        return torch.zeros_like(q).float(), torch.full_like(q[..., 0].transpose(1, 2), torch.inf).float()
    groups = q.size(2) // k.size(2)
    keys = k.float().repeat_interleave(groups, dim=2).transpose(1, 2)
    values = v.float().repeat_interleave(groups, dim=2).transpose(1, 2)
    scores = (q.float().transpose(1, 2) @ keys.transpose(-1, -2)) * q.size(-1) ** -0.5
    if window != (-1, -1):
        center = torch.arange(q.size(1), device=q.device)[:, None] + k.size(1) - q.size(1)
        column = torch.arange(k.size(1), device=q.device)
        left, right = window
        mask = ((left < 0) | (column >= center - left)) & ((right < 0) | (column <= center + right))
        empty = ~mask.any(-1)
        scores = scores.masked_fill(~mask, -torch.inf).masked_fill(empty[:, None], 0)
        weights = scores.softmax(-1).masked_fill(~mask, 0)
        return (weights @ values).transpose(1, 2), scores.logsumexp(-1).masked_fill(empty, torch.inf)
    return (scores.softmax(-1) @ values).transpose(1, 2), scores.logsumexp(-1)


def check(result, expected, dtype):
    tol = 0.02 if dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(result.float(), expected.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("splits,dtype,dim", [(1, torch.float16, 32), (4, torch.bfloat16, 27)])
def test_indexed_and_paged_scalar_length(paged, splits, dtype, dim):
    q = torch.randn(2, 1, 4, dim, device="cuda", dtype=dtype)
    table = torch.tensor([[3, 0], [1, 2]], dtype=torch.int32, device="cuda")
    rows = table[:, 0].contiguous()
    shape = (4, 256 if paged else 512, 2, dim)
    k, v = (torch.randn(shape, device=q.device, dtype=dtype) for _ in range(2))
    if paged:
        keys, values = (x[table.long()].flatten(1, 2) for x in (k, v))
        options = dict(block_table=table)
    else:
        keys, values = (x.index_select(0, rows.long()) for x in (k, v))
        options = dict(cache_batch_idx=rows)
    active = 273
    want, want_lse = reference(q, keys[:, :active], values[:, :active])
    args = dict(cache_seqlens=active, num_splits=splits, **options)
    check(flash_attn_with_kvcache(q, k, v, **args), want, dtype)
    out, lse = flash_attn_with_kvcache(q, k, v, return_softmax_lse=True, **args)
    check(out, want, dtype)
    check(lse, want_lse, dtype)


def test_short_cache_gqa_append():
    # Four query groups per KV head, two time slots, one appended token.
    q = torch.randn(2, 1, 8, 32, device="cuda", dtype=torch.float16)
    k, v = (torch.randn(3, 2, 2, 32, device=q.device, dtype=q.dtype) for _ in range(2))
    nk, nv = (torch.randn(2, 1, 2, 32, device=q.device, dtype=q.dtype) for _ in range(2))
    rows = torch.tensor([2, 0], dtype=torch.int32, device=q.device)
    keys, values = (cache[rows.long()].clone() for cache in (k, v))
    keys[:, 1:] = nk
    values[:, 1:] = nv
    untouched = (k[1].clone(), v[1].clone())
    out = flash_attn_with_kvcache(q, k, v, nk, nv, cache_seqlens=1, cache_batch_idx=rows)
    check(out, reference(q, keys, values)[0], q.dtype)
    for cache, expected, saved in zip((k, v), (keys, values), untouched):
        torch.testing.assert_close(cache[rows.long()], expected, rtol=0, atol=0)
        torch.testing.assert_close(cache[1], saved, rtol=0, atol=0)


@pytest.mark.parametrize("active", [0, 16])
def test_dense_readonly_boundaries(active):
    q = torch.randn(2, 3, 2, 32, device="cuda", dtype=torch.float16)
    k, v = (torch.randn(2, 16, 2, 32, device=q.device, dtype=q.dtype) for _ in range(2))
    want, want_lse = reference(q, k[:, :active], v[:, :active])
    out, lse = flash_attn_with_kvcache(q, k, v, cache_seqlens=active, return_softmax_lse=True)
    check(out, want, q.dtype)
    check(lse, want_lse, q.dtype)
    check(flash_attn_with_kvcache(q, k, v, cache_seqlens=active), want, q.dtype)


@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("window", [(-1, 2), (0, -1)])
def test_uniform_prefix_window_longer_query(window, splits):
    q = torch.randn(1, 6, 2, 32, device="cuda", dtype=torch.float16)
    k, v = (torch.randn(1, 16, 2, 32, device=q.device, dtype=q.dtype) for _ in range(2))
    want, want_lse = reference(q, k[:, :2], v[:, :2], window)
    args = dict(cache_seqlens=2, window_size=window, num_splits=splits)
    check(flash_attn_with_kvcache(q, k, v, **args), want, q.dtype)
    out, lse = flash_attn_with_kvcache(q, k, v, return_softmax_lse=True, **args)
    check(out, want, q.dtype)
    check(lse, want_lse, q.dtype)


def test_uniform_prefix_checks_original_cache_shapes():
    q = torch.randn(1, 1, 2, 32, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 16, 2, 32, device=q.device, dtype=q.dtype)
    with pytest.raises(RuntimeError, match="vcache"):
        flash_attn_with_kvcache(q, k, k[:, :8], cache_seqlens=4)


@pytest.mark.parametrize("packed", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("window", [(-1, 2), (0, -1)])
def test_cross_attention_window_forward_backward(window, packed):
    q, k, v = (torch.randn(1, n, 2, 32, device="cuda", dtype=torch.float16, requires_grad=True)
               for n in (6, 2, 2))
    if packed:
        cq = torch.tensor([0, 6], device=q.device, dtype=torch.int32)
        ck = torch.tensor([0, 2], device=q.device, dtype=torch.int32)
        out = flash_attn_varlen_func(q[0], k[0], v[0], cq, ck, 6, 2, window_size=window)[None]
    else:
        out = flash_attn_func(q, k, v, window_size=window)
    want, _ = reference(q, k, v, window)
    check(out, want, q.dtype)
    grad = torch.randn_like(out)
    for actual, expected in zip(torch.autograd.grad(out, (q, k, v), grad),
                                torch.autograd.grad(want, (q, k, v), grad.float())):
        check(actual, expected, q.dtype)


def test_cache_metadata_checks_and_strided_lengths():
    q = torch.randn(2, 1, 2, 27, device="cuda", dtype=torch.float16)
    k, v = (torch.randn(2, 16, 2, 27, device=q.device, dtype=q.dtype) for _ in range(2))
    lens = torch.tensor([5, 99, 7, 99], dtype=torch.int32, device=q.device)[::2]
    want = torch.cat([reference(q[i:i+1], k[i:i+1, :n], v[i:i+1, :n])[0] for i, n in enumerate((5, 7))])
    check(flash_attn_with_kvcache(q, k, v, cache_seqlens=lens), want, q.dtype)
    with pytest.raises(ValueError, match="capacity"):
        flash_attn_with_kvcache(q, k, v, k[:, :1], v[:, :1], cache_seqlens=16)
    with pytest.raises(RuntimeError, match="cache_batch_idx"):
        flash_attn_with_kvcache(q, k, v, cache_batch_idx=lens.contiguous().reshape(2, 1))
    trig = torch.zeros(16, 16, device=q.device, dtype=q.dtype)
    with pytest.raises(RuntimeError, match="supplied together"):
        flash_attn_with_kvcache(q, k, v, rotary_sin=trig)
    with pytest.raises(RuntimeError, match="rotary_dim"):
        flash_attn_with_kvcache(q, k, v, k[:, :1], v[:, :1], trig, trig, cache_seqlens=0)


@pytest.mark.parametrize("q_lens", [(1, 1, 1), (2, 1, 2)])
def test_paged_varlen_lse_with_empty_keys(q_lens):
    q = torch.randn(sum(q_lens), 4, 32, device="cuda", dtype=torch.float16)
    k, v = (torch.randn(3, 256, 2, 32, device=q.device, dtype=q.dtype) for _ in range(2))
    table = torch.tensor([[2], [0], [1]], dtype=torch.int32, device=q.device)
    k_lens = (0, 7, 11)
    cu_q = torch.tensor([0, *q_lens], device=q.device).cumsum(0, dtype=torch.int32)
    cu_k = torch.tensor([0, *k_lens], device=q.device).cumsum(0, dtype=torch.int32)
    out, lse, _ = flash_attn_varlen_func(q, k, v, cu_q, cu_k, max(q_lens), max(k_lens),
                                         block_table=table, return_attn_probs=True)
    refs = [reference(qi[None], k[b:b+1, :n], v[b:b+1, :n])
            for qi, b, n in zip(q.split(q_lens), (2, 0, 1), k_lens)]
    check(out, torch.cat([r[0][0] for r in refs]), q.dtype)
    check(lse, torch.cat([r[1][0] for r in refs], dim=1), q.dtype)


@pytest.mark.parametrize("length_kind,dtype,dim,q_len,new_len,window,splits", [
    ("scalar", torch.float16, 32, 4, 3, (7, 1), 1),
    ("scalar", torch.bfloat16, 27, 2, 1, (-1, -1), 4),
    ("tensor", torch.float16, 27, 5, 1, (7, 2), 4),
    ("tensor", torch.bfloat16, 31, 1, 10, (2, 0), 1),
    ("tensor", torch.float16, 27, 3, 0, (-1, -1), 4),
    ("none", torch.float16, 27, 3, 0, (0, -1), 1),
])
def test_dense_reserve_output_and_writes(length_kind, dtype, dim, q_len, new_len, window, splits):
    batch, capacity = 3, 1024
    opts = dict(device="cuda", dtype=dtype)
    rows = [3, 0, 2]
    row_ids = torch.tensor(rows, device="cuda", dtype=torch.int32)
    q = torch.randn(batch, q_len, 4, dim, **opts)
    kc, vc = (torch.randn(4, capacity, 2, dim, **opts) for _ in range(2))
    expected_k, expected_v = kc.clone(), vc.clone()
    nk, nv = (torch.randn(batch, new_len, 2, dim, **opts) if new_len else None for _ in range(2))
    used = {"scalar": [359] * batch, "tensor": [0, 497, 997], "none": [capacity] * batch}[length_kind]
    lengths = {"scalar": used[0], "tensor": torch.tensor(used, dtype=torch.int32, device="cuda"),
               "none": None}[length_kind]
    refs = []
    for i, (row, n) in enumerate(zip(rows, used)):
        if new_len:
            expected_k[row, n:n+new_len] = nk[i]
            expected_v[row, n:n+new_len] = nv[i]
        refs.append(reference(q[i:i+1], expected_k[row:row+1, :n+new_len],
                              expected_v[row:row+1, :n+new_len], window))
    args = dict(cache_seqlens=lengths, cache_batch_idx=row_ids, window_size=window, num_splits=splits)
    expected = torch.cat([r[0] for r in refs])
    check(flash_attn_with_kvcache(q, kc, vc, nk, nv, **args), expected, dtype)
    out, lse = flash_attn_with_kvcache(q, kc, vc, nk, nv, return_softmax_lse=True, **args)
    check(out, expected, dtype)
    check(lse, torch.cat([r[1] for r in refs]), dtype)
    torch.testing.assert_close(kc, expected_k, rtol=0, atol=0)
    torch.testing.assert_close(vc, expected_v, rtol=0, atol=0)


def test_dense_reserve_absolute_rotary_positions():
    # The one-row calls stay below the pack threshold and use the original padding path.
    opts = dict(device="cuda", dtype=torch.float16)
    q = torch.randn(2, 2, 4, 27, **opts)
    kc, vc = (torch.randn(4, 1024, 2, 27, **opts) for _ in range(2))
    ek, ev = kc.clone(), vc.clone()
    nk, nv = (torch.randn(2, 2, 2, 27, **opts) for _ in range(2))
    phases = torch.randn(1024, 8, device="cuda")
    args = dict(rotary_cos=phases.cos().half(), rotary_sin=phases.sin().half(), rotary_interleaved=False,
                window_size=(13, 0), softcap=4.0, alibi_slopes=torch.rand(4, device="cuda"), return_softmax_lse=True)
    used = torch.tensor([811, 41], device="cuda", dtype=torch.int32)
    leftpad = torch.tensor([17, 3], device="cuda", dtype=torch.int32)
    rows = [2, 0]
    refs = [flash_attn_with_kvcache(q[i:i+1], ek[row:row+1], ev[row:row+1], nk[i:i+1], nv[i:i+1],
                                    cache_seqlens=used[i:i+1], cache_leftpad=leftpad[i:i+1], **args)
            for i, row in enumerate(rows)]
    out, lse = flash_attn_with_kvcache(q, kc, vc, nk, nv, cache_seqlens=used, cache_leftpad=leftpad,
                                      cache_batch_idx=torch.tensor(rows, device="cuda", dtype=torch.int32), **args)
    check(out, torch.cat([r[0] for r in refs]), q.dtype)
    check(lse, torch.cat([r[1] for r in refs]), q.dtype)
    torch.testing.assert_close(kc, ek, rtol=0, atol=0)
    torch.testing.assert_close(vc, ev, rtol=0, atol=0)


def test_dense_reserve_graph_replays_changed_lengths():
    opts = dict(device="cuda", dtype=torch.float16)
    q = torch.randn(2, 1, 2, 27, **opts)
    k, v = (torch.randn(2, 4096, 1, 27, **opts) for _ in range(2))
    lengths = torch.tensor([15, 256], device="cuda", dtype=torch.int32)
    args = dict(cache_seqlens=lengths, window_size=(15, 0), return_softmax_lse=True)
    flash_attn_with_kvcache(q, k, v, **args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse = flash_attn_with_kvcache(q, k, v, **args)
        short_out = flash_attn_with_kvcache(q, k, v, cache_seqlens=lengths, window_size=(15, 0))
    for counts in ([15, 256], [1111, 0]):
        lengths.copy_(torch.tensor(counts, device="cuda", dtype=torch.int32))
        q.normal_()
        graph.replay()
        refs = [reference(q[i:i+1], k[i:i+1, max(0,n-16):n], v[i:i+1, max(0,n-16):n])
                for i, n in enumerate(counts)]
        check(out, torch.cat([r[0] for r in refs]), q.dtype)
        check(short_out, torch.cat([r[0] for r in refs]), q.dtype)
        check(lse, torch.cat([r[1] for r in refs]), q.dtype)


@pytest.mark.parametrize("dim,dtype,length_kind,capacity,left,append,scale", [
    (7, torch.float16, "tensor", 512, 0, True, 0.0),
    (7, torch.float16, "tensor", 512, 0, True, 0.25),
    (27, torch.bfloat16, "tensor", 128, -1, True, None),
    (60, torch.float16, "scalar", 1024, -1, True, None),
    (95, torch.bfloat16, "none", 512, 255, False, 0.13),
    (127, torch.float16, "tensor", 768, 255, False, None),
    (31, torch.float16, "scalar", 512, -1, False, None),
])
def test_single_query_decode_matches_full_path(dim, dtype, length_kind, capacity, left, append, scale):
    opts = dict(device="cuda", dtype=dtype)
    q = torch.randn(4, 1, 6, dim, **opts)[::2]
    kc, vc = (torch.randn(2, capacity, 2, dim, **opts) for _ in range(2))
    ek, ev = kc.clone(), vc.clone()
    nk, nv = (torch.randn(2, 1, 2, dim, **opts) if append else None for _ in range(2))
    counts = [255, 255] if length_kind == "scalar" and append else [0, 0]
    if length_kind == "tensor":
        counts = [0, capacity - int(append)]
    elif length_kind == "none":
        counts = [capacity, capacity]
    lengths = (torch.tensor(counts, dtype=torch.int32, device="cuda") if length_kind == "tensor"
               else counts[0] if length_kind == "scalar" else None)
    args = dict(cache_seqlens=lengths, window_size=(left, 0), causal=True, softmax_scale=scale)
    if dim > 32 and "yolo32" in version("flash-attn"):
        with pytest.raises(RuntimeError, match="head_dim"):
            flash_attn_with_kvcache(q, kc, vc, nk, nv, **args)
        return
    # Requesting LSE exercises the existing FlashAttention core. The same inputs
    # with the output-only API exercise the fused path and must perform the same writes.
    expected, _ = flash_attn_with_kvcache(q, ek, ev, nk, nv, return_softmax_lse=True, **args)
    versions = (kc._version, vc._version)
    out = flash_attn_with_kvcache(q, kc, vc, nk, nv, **args)
    if scale == 0.0:
        torch.testing.assert_close(out, expected, rtol=0, atol=0, equal_nan=True)
    else:
        check(out, expected, dtype)
    assert out.stride() == expected.stride()
    assert (kc._version, vc._version) == tuple(n + int(append) for n in versions)
    torch.testing.assert_close(kc, ek, rtol=0, atol=0)
    torch.testing.assert_close(vc, ev, rtol=0, atol=0)
