"""Regression checks for the Windows sm120 opt2 wheels. Run on the target GPU."""

from importlib.metadata import version

import pytest
import torch

import flash_attn_2_cuda as native
from flash_attn import (
    flash_attn_func,
    flash_attn_kvpacked_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_varlen_qkvpacked_func,
    flash_attn_with_kvcache,
)
from flash_attn.bert_padding import (
    index_first_axis,
    index_first_axis_residual,
    pad_input,
    unpad_input,
    unpad_input_for_concatenated_sequences,
)


@pytest.fixture(scope="module", autouse=True)
def opt2_runtime():
    assert hasattr(native, "varlen_fwd_inference"), "Install the opt2 wheel before running these checks."
    assert torch.cuda.get_device_capability() == (12, 0)
    torch.manual_seed(120)


def reference(q, k, v, causal=False):
    groups = q.size(-2) // k.size(-2)
    q = q.float().transpose(1, 2)
    k = k.float().repeat_interleave(groups, dim=2).transpose(1, 2)
    v = v.float().repeat_interleave(groups, dim=2).transpose(1, 2)
    scores = q @ k.transpose(-1, -2) * q.size(-1) ** -0.5
    if causal:
        keep = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device)
        scores = scores.masked_fill(~keep.tril(k.size(2) - q.size(2)), -torch.inf)
    return (scores.softmax(-1).nan_to_num() @ v).transpose(1, 2)


def close(actual, expected):
    tol = 0.02 if actual.dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [28, 32])
def test_batched_single_query_gqa(dtype, dim):
    # Different batch members and a sliced batch exercise the 4-D strides.
    q = torch.randn(6, 1, 8, dim, device="cuda", dtype=dtype)[::2]
    kv = torch.randn(3, 67, 2, 2, dim, device="cuda", dtype=dtype)
    k, v = kv.unbind(2)
    expected = reference(q, k, v)
    close(flash_attn_func(q, k, v, causal=True), expected)
    close(flash_attn_kvpacked_func(q, kv), expected)


def test_packed_forward_backward_and_nonunit_feature_stride():
    backing = torch.randn(2, 31, 3, 2, 54, device="cuda", dtype=torch.float16)
    qkv = backing[..., ::2].detach().requires_grad_()
    q, k, v = qkv.unbind(2)
    expected = reference(q, k, v, causal=True)
    with torch.no_grad():
        close(flash_attn_qkvpacked_func(qkv, causal=True), expected)
    out = flash_attn_qkvpacked_func(qkv, causal=True)
    close(out, expected)
    dout = torch.randn_like(out)
    grad, = torch.autograd.grad(out, qkv, dout)
    ref_grad, = torch.autograd.grad(expected, qkv, dout.float())
    close(grad, ref_grad)


@pytest.mark.parametrize("lengths", [(1, 0, 1), (1, 1, 1), (5, 0, 9)])
def test_variable_length_gqa(lengths):
    q = torch.randn(sum(lengths), 4, 27, device="cuda", dtype=torch.float16)
    k_lengths = (10, 3, 13)
    kv = torch.randn(sum(k_lengths), 2, 2, 27, device="cuda", dtype=q.dtype)
    k, v = kv.unbind(1)
    cu_q = torch.tensor((0, *torch.tensor(lengths).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 10, 13, 26], device="cuda", dtype=torch.int32)
    expected = torch.cat([
        reference(qi[None], ki[None], vi[None], causal=True)[0]
        for qi, ki, vi in zip(q.split(lengths), k.split(k_lengths), v.split(k_lengths))
    ])
    args = (cu_q, cu_k, max(lengths), max(k_lengths))
    close(flash_attn_varlen_func(q, k, v, *args, causal=True), expected)
    close(flash_attn_varlen_kvpacked_func(q, kv, *args, causal=True), expected)
    training_out, lse, _ = flash_attn_varlen_func(q, k, v, *args, causal=True, return_attn_probs=True)
    close(training_out, expected)
    assert lse.shape == (q.size(1), q.size(0))


def test_ragged_qkv_and_empty_keys():
    packed = torch.randn(15, 3, 2, 32, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 3, 15], device="cuda", dtype=torch.int32)
    expected = torch.cat([reference(*(row[None] for row in part.unbind(1)))[0]
                          for part in packed.split((3, 12))])
    close(flash_attn_varlen_qkvpacked_func(packed, cu, 12), expected)
    q, k, v = packed.unbind(1)
    zeros = torch.zeros_like(cu)
    close(flash_attn_varlen_func(q, k[:0], v[:0], cu, zeros, 12, 0), torch.zeros_like(q))


def test_kvcache_argument_checks():
    q = torch.randn(2, 1, 4, 32, device="cuda", dtype=torch.float16)
    cache = torch.randn(2, 16, 2, 32, device="cuda", dtype=q.dtype)
    with pytest.raises(RuntimeError, match="too few batch rows"):
        flash_attn_with_kvcache(q, cache[:1], cache[:1])
    with pytest.raises(RuntimeError, match="supplied together"):
        flash_attn_with_kvcache(q, cache, cache, v=cache[:, :1])
    with pytest.raises(RuntimeError, match="num_splits"):
        flash_attn_with_kvcache(q, cache, cache, num_splits=129)


def test_ragged_gqa_backward_with_empty_row():
    cu_q = torch.tensor([0, 1, 1, 2], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 7, 12, 21], device="cuda", dtype=torch.int32)
    q = torch.randn(2, 4, 32, device="cuda", dtype=torch.float16, requires_grad=True)
    k, v = (torch.randn(21, 2, 32, device="cuda", dtype=q.dtype, requires_grad=True) for _ in range(2))
    out = flash_attn_varlen_func(q, k, v, cu_q, cu_k, 1, 9)
    expected = torch.cat([reference(q[:1][None], k[:7][None], v[:7][None])[0],
                          reference(q[1:][None], k[12:][None], v[12:][None])[0]])
    upstream = torch.randn_like(out)
    close(out, expected)
    got = torch.autograd.grad(out, (q, k, v), upstream)
    wanted = torch.autograd.grad(expected, (q, k, v), upstream.float())
    for a, b in zip(got, wanted):
        close(a, b)


@pytest.mark.parametrize("batch,tokens", [(1, 128), (1, 384), (1, 400), (8, 400)])
def test_specialized_vision_tiles(batch, tokens):
    q, k, v = [torch.randn(batch, tokens, 4, 32, device="cuda", dtype=torch.float16) for _ in range(3)]
    close(flash_attn_func(q, k, v), reference(q, k, v))


def test_local_softcap_and_alibi_on_ragged_and_packed_inputs():
    qkv = torch.randn(1, 17, 3, 2, 32, device="cuda", dtype=torch.float16)
    q, k, v = (x.float().transpose(1, 2) for x in qkv.unbind(2))
    slopes = torch.tensor([0.25, 0.5], device="cuda")
    positions = torch.arange(17, device="cuda")
    offset = positions[None, :] - positions[:, None]
    scores = 2.0 * ((q @ k.transpose(-1, -2)) * (32 ** -0.5 / 2.0)).tanh()
    scores = scores - slopes[:, None, None] * offset.abs()
    probs = scores.masked_fill((offset < -2) | (offset > 1), -torch.inf).softmax(-1)
    expected = (probs @ v).transpose(1, 2)
    options = dict(softcap=2.0, window_size=(2, 1), alibi_slopes=slopes)
    close(flash_attn_qkvpacked_func(qkv, **options), expected)
    cu = torch.tensor([0, 17], device="cuda", dtype=torch.int32)
    close(flash_attn_varlen_qkvpacked_func(qkv[0], cu, 17, **options), expected[0])


def test_saved_dropout_state_and_compiler_metadata():
    from flash_attn.flash_attn_interface import _flash_attn_forward_fake, _flash_attn_varlen_forward_fake

    q = torch.randn(1, 11, 2, 32, device="cuda", dtype=torch.float16)
    cu = torch.tensor([0, 11], device="cuda", dtype=torch.int32)
    r = q.squeeze(0)
    for prob in (0.0, 0.2):
        forward = native.fwd(q, q, q, None, None, prob, 0.25, False, -1, -1, 0., False, None)
        fake = _flash_attn_forward_fake(q, q, q, prob, 0.25, False, -1, -1, 0., None, False)
        vf = _flash_attn_varlen_forward_fake(r, r, r, cu, cu, 11, 11, prob, 0.25, False)
        vr = native.varlen_fwd(r, r, r, None, cu, cu, None, None, None, None, 11, 11,
                               prob, 0.25, False, False, -1, -1, 0., False, None)
        assert forward[-1].shape == fake[-1].shape == vr[-1].shape == vf[-1].shape
        if prob:
            out, lse, _, saved = forward
            args = (torch.ones_like(out), q, q, q, out, lse, None, None, None, None,
                    prob, 0.25, False, -1, -1, 0., False, None)
            grads = native.bwd(*args, saved)
            assert all(t.isfinite().all() for t in grads[:3])
            with pytest.raises(RuntimeError, match="RNG state returned by forward"):
                native.bwd(*args, None)
    compiled = torch.compile(flash_attn_func, backend="aot_eager", fullgraph=True)
    x = q.detach().requires_grad_()
    out = compiled(x, x, x)
    close(out, reference(x, x, x))
    close(torch.autograd.grad(out.sum(), x)[0], torch.autograd.grad(reference(x, x, x).sum(), x)[0])


def test_flavor_dispatch():
    x = torch.randn(1, 8, 2, 128, device="cuda", dtype=torch.float16)
    if "yolo32" in version("flash-attn"):
        with pytest.raises(RuntimeError, match="head_dim"):
            flash_attn_func(x, x, x)
    else:
        close(flash_attn_func(x, x, x), reference(x, x, x))


def test_compiled_varlen_shared_kv():
    q, kv = [torch.randn(9, 2, 32, device="cuda", dtype=torch.float16, requires_grad=True) for _ in range(2)]
    cu = torch.tensor([0, 9], device="cuda", dtype=torch.int32)
    compiled = torch.compile(flash_attn_varlen_func, backend="aot_eager", fullgraph=True)
    out = compiled(q, kv, kv, cu, cu, 9, 9)
    expected = reference(q[None], kv[None], kv[None])[0]
    grad = torch.randn_like(out)
    got = torch.autograd.grad(out, (q, kv), grad)
    wanted = torch.autograd.grad(expected, (q, kv), grad.float())
    for a, b in zip(got, wanted):
        close(a, b)


@pytest.mark.parametrize("dim", [32] if "yolo32" in version("flash-attn") else [32, 64, 96, 128, 160, 192, 256])
def test_backward_workspace_dispatch(dim):
    q, k, v = [torch.randn(2, 37, 2, dim, device="cuda", dtype=torch.float16, requires_grad=True) for _ in range(3)]
    out = flash_attn_func(q, k, v, deterministic=True)
    expected = reference(q, k, v)
    grad = torch.randn_like(out)
    actual = torch.autograd.grad(out, (q, k, v), grad)
    wanted = torch.autograd.grad(expected, (q, k, v), grad.float())
    for a, b in zip(actual, wanted):
        close(a, b)


def test_padding_gradients_and_empty_masks():
    x = torch.randn(4, 5, requires_grad=True)
    rows = torch.tensor([1, 1, 3])
    expected = torch.tensor([0., 2., 0., 1.])[:, None].expand_as(x)
    close(torch.autograd.grad(index_first_axis(x, rows).sum(), x)[0], expected)
    selected, residual = index_first_axis_residual(x, rows)
    close(torch.autograd.grad(selected.sum() + residual.sum(), x)[0], expected + 1)
    empty = torch.empty(0, 4, 5)
    mask = torch.zeros(0, 4, dtype=torch.int32)
    tokens, indices, cu, max_len, _ = unpad_input(empty, mask)
    assert max_len == 0 and cu.tolist() == [0] and pad_input(tokens, indices, 0, 4).shape == empty.shape
    mask = torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.int32)
    hidden = torch.randn(2, 3, 5)
    _, indices, cu, max_len, used = unpad_input(hidden, mask, mask.clone())
    assert cu.tolist() == [0, 2, 3] and indices.numel() == cu[-1] and used.tolist() == [2, 1] and max_len == 2
    _, _, cu, max_len = unpad_input_for_concatenated_sequences(hidden, torch.zeros_like(mask))
    assert cu.tolist() == [0] and max_len == 0
