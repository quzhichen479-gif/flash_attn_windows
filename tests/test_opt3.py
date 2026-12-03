"""Numerical KV-cache and packed LSE checks for the candidate wheel on sm_120."""

import pytest
import torch

import flash_attn_2_cuda as native
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache


@pytest.fixture(scope="module", autouse=True)
def runtime():
    assert hasattr(native, "fwd_kvcache_inference"), "Install the candidate wheel"
    assert torch.cuda.get_device_capability() == (12, 0)
    torch.manual_seed(120)


def reference(q, k, v):
    """FP32 output and the extension's +inf LSE sentinel for empty key rows."""
    if not k.size(1):
        return torch.zeros_like(q).float(), torch.full_like(q[..., 0].transpose(1, 2), torch.inf).float()
    groups = q.size(2) // k.size(2)
    keys = k.float().repeat_interleave(groups, dim=2).transpose(1, 2)
    values = v.float().repeat_interleave(groups, dim=2).transpose(1, 2)
    scores = (q.float().transpose(1, 2) @ keys.transpose(-1, -2)) * q.size(-1) ** -0.5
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
