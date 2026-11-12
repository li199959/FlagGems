# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.flash_attn3_varlen_func


def make_inputs(lengths, heads, dim, vdim, page, dtype, strided=False):
    torch.manual_seed(123)
    device = flag_gems.device
    qlens, klens = zip(*lengths)
    h, hk = heads
    step = 2 if strided else 1
    q = torch.randn(sum(qlens) * step, h, dim, device=device, dtype=dtype)[::step]
    cuq = torch.tensor([0, *qlens], device=device, dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    used = torch.tensor(klens, device=device, dtype=torch.int32)
    kwargs = dict(causal=True)
    if page:
        cols = max(1, (max(klens) + page - 1) // page)
        pages = len(lengths) * cols
        table = torch.empty(
            (len(lengths) * step, cols * step), device=device, dtype=torch.int32
        )[::step, ::step]
        table.copy_(
            torch.randperm(pages, device=device, dtype=torch.int32).reshape(
                len(lengths), cols
            )
        )
        k = torch.randn(pages * step, page, hk, dim, device=device, dtype=dtype)[::step]
        # Deliberately use different physical K and V strides.
        v = torch.randn(pages, page, hk, vdim, device=device, dtype=dtype)
        cuk = None
        kwargs.update(page_table=table, seqused_k=used)
    else:
        k = torch.randn(sum(klens) * step, hk, dim, device=device, dtype=dtype)[::step]
        v = torch.randn(sum(klens), hk, vdim, device=device, dtype=dtype)
        cuk = torch.tensor([0, *klens], device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
    return (q, k, v, cuq, cuk, max(qlens), max(klens)), kwargs


def reference(args, kwargs):
    """Independent CPU FP32 dense reference, including bottom-right masks."""
    q, k, v, cuq, cuk, _, _ = args
    q, k, v = (t.cpu().float() for t in (q, k, v))
    cuq = cuq.cpu().tolist()
    cuk = cuk.cpu().tolist() if cuk is not None else None
    table = kwargs.get("page_table")
    table = table.cpu().long() if table is not None else None
    used = kwargs.get("seqused_k")
    used = used.cpu().tolist() if used is not None else None
    out = torch.zeros(q.shape[0], q.shape[1], v.shape[-1])
    lse = torch.full((q.shape[1], q.shape[0]), -float("inf"))
    for b, (start, end) in enumerate(zip(cuq[:-1], cuq[1:])):
        qlen = end - start
        klen = used[b] if used is not None else cuk[b + 1] - cuk[b]
        if not qlen or not klen:
            continue
        if table is not None:
            kb = k[table[b]].flatten(0, 1)[:klen]
            vb = v[table[b]].flatten(0, 1)[:klen]
        else:
            kb, vb = k[cuk[b] : cuk[b] + klen], v[cuk[b] : cuk[b] + klen]
        group = q.shape[1] // kb.shape[1]
        kb, vb = kb.repeat_interleave(group, 1), vb.repeat_interleave(group, 1)
        scores = torch.einsum("qhd,khd->hqk", q[start:end], kb) * kwargs.get(
            "softmax_scale", q.shape[-1] ** -0.5
        )
        cap = kwargs.get("softcap", 0)
        if cap:
            scores = cap * torch.tanh(scores / cap)
        qi = torch.arange(qlen)[:, None] + klen - qlen
        ki = torch.arange(klen)[None, :]
        valid = torch.ones(qlen, klen, dtype=torch.bool)
        if kwargs.get("causal", False):
            valid &= ki <= qi
        left, right = kwargs.get("window_size", (-1, -1))
        if left >= 0:
            valid &= ki >= qi - left
        if right >= 0:
            valid &= ki <= qi + right
        scores.masked_fill_(~valid, -float("inf"))
        lse[:, start:end] = scores.logsumexp(-1)
        probs = scores.softmax(-1).nan_to_num()
        out[start:end] = torch.einsum("hqk,khd->qhd", probs, vb)
    return out, lse


CASES = [
    ([(3, 65), (1, 19)], (3, 1), 7, 9, 16, True),
    ([(1, 257), (1, 33)], (8, 2), 64, 64, 16, False),
    ([(1, 4097), (1, 1)], (32, 4), 128, 128, 16, False),
    ([(3, 129), (7, 41), (0, 0)], (6, 2), 80, 48, 32, True),
    ([(65, 139), (17, 31)], (4, 4), 64, 96, 128, True),
    ([(67, 67), (33, 79)], (8, 2), 128, 128, 16, False),
    ([(1, 259)], (16, 1), 192, 256, 256, False),
    ([(9, 2), (3, 0), (0, 9)], (8, 2), 32, 32, 16, False),
    ([(5, 0)], (2, 2), 64, 64, 0, False),
    ([(0, 2), (0, 0)], (8, 2), 64, 64, 16, False),
    ([(1, 321), (1, 33)], (8, 2), 128, 128, 0, True),
    ([(37, 53), (71, 71)], (4, 2), 64, 80, 0, False),
]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("splits", [1, 3])
@pytest.mark.flash_attn3_varlen_func
def test_flash_attn3_varlen_func(case, dtype, splits):
    args, kwargs = make_inputs(*case[:5], dtype, strided=case[5])
    ref, ref_lse = reference(args, kwargs)
    out, lse = flag_gems.flash_attn3_varlen_func(
        *args, **kwargs, num_splits=splits, return_softmax_lse=True
    )
    tol = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(out.cpu().float(), ref, atol=tol, rtol=tol)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=3e-4, rtol=3e-4)


@pytest.mark.parametrize(
    "pack,persistent,causal,window,cap",
    [
        (True, True, False, (19, 7), 3.0),
        (False, True, True, (31, -1), 0.0),
        (True, False, True, (-1, -1), 0.0),
        (False, False, False, (-1, 0), 5.0),
    ],
)
def test_flash_attn3_options(pack, persistent, causal, window, cap):
    args, kwargs = make_inputs(
        [(17, 191), (71, 39)], (6, 2), 80, 64, 16, torch.bfloat16, True
    )
    kwargs.update(causal=causal, window_size=window, softcap=cap, softmax_scale=0.23)
    ref, ref_lse = reference(args, kwargs)
    out_buffer = torch.empty_like(ref, dtype=args[0].dtype, device=args[0].device)
    out, lse = flag_gems.flash_attn3_varlen_func(
        *args,
        **kwargs,
        pack_gqa=pack,
        persistent=persistent,
        num_splits=3,
        out=out_buffer,
        return_attn_probs=True,
    )
    assert out is out_buffer
    torch.testing.assert_close(out.cpu().float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=5e-4, rtol=5e-4)


def test_flash_attn3_used_k_and_extreme_scores():
    args, kwargs = make_inputs([(7, 133), (3, 80)], (8, 2), 64, 64, 0, torch.float16)
    args[0].mul_(20)
    kwargs["seqused_k"] = torch.tensor(
        [31, 0], dtype=torch.int32, device=args[0].device
    )
    ref, ref_lse = reference(args, kwargs)
    out, lse = flag_gems.flash_attn3_varlen_func(
        *args, **kwargs, num_splits=8, return_softmax_lse=True
    )
    torch.testing.assert_close(out.cpu().float(), ref, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=1e-3, rtol=1e-4)


def test_flash_attn3_persistent_multiple_tiles():
    args, kwargs = make_inputs(
        [(513, 515), (1, 33)], (32, 4), 32, 32, 16, torch.float16
    )
    ref, ref_lse = reference(args, kwargs)
    out, lse = flag_gems.flash_attn3_varlen_func(
        *args, **kwargs, persistent=True, num_splits=2, return_softmax_lse=True
    )
    torch.testing.assert_close(out.cpu().float(), ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=3e-4, rtol=3e-4)


@pytest.mark.parametrize("page", [0, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("splits", [1, 3])
def test_flash_attn3_interior_boundary(page, causal, splits):
    # Exercise full KV blocks followed by a masked tail, partial Q tiles,
    # bottom-right rows with no visible keys, and empty split partitions.
    args, kwargs = make_inputs(
        [(129, 257), (65, 63), (1, 0)], (6, 2), 80, 48, page, torch.bfloat16, True
    )
    kwargs.update(causal=causal, softcap=3.0)
    ref, ref_lse = reference(args, kwargs)
    out, lse = flag_gems.flash_attn3_varlen_func(
        *args, **kwargs, num_splits=splits, return_softmax_lse=True
    )
    torch.testing.assert_close(out.cpu().float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=5e-4, rtol=5e-4)


def test_flash_attn3_auto_splits():
    args, kwargs = make_inputs(
        [(1, 4097), (0, 0), (1, 31)], (8, 2), 64, 64, 16, torch.float16
    )
    ref, ref_lse = reference(args, kwargs)
    out, lse = flag_gems.flash_attn3_varlen_func(
        *args, **kwargs, return_softmax_lse=True
    )
    torch.testing.assert_close(out.cpu().float(), ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=3e-4, rtol=3e-4)


def test_flash_attn3_empty_output_buffer():
    args, kwargs = make_inputs([(0, 0)], (8, 2), 64, 64, 16, torch.float16)
    buffer = torch.empty_like(args[0])
    out = flag_gems.flash_attn3_varlen_func(*args, **kwargs, out=buffer)
    assert out is buffer


@pytest.mark.parametrize("paged", [False, True])
def test_flash_attn3_vendor(paged):
    fa3 = pytest.importorskip("flash_attn_interface")
    args, kwargs = make_inputs(
        [(1, 1024), (1, 79)], (32, 4), 128, 128, 16 if paged else 0, torch.bfloat16
    )
    if paged:
        ref = fa3.flash_attn_with_kvcache(
            *args[:3],
            cu_seqlens_q=args[3],
            max_seqlen_q=args[5],
            cache_seqlens=kwargs["seqused_k"],
            page_table=kwargs["page_table"],
            causal=True,
        )
    else:
        ref = fa3.flash_attn_varlen_func(*args, causal=True)
    out = flag_gems.flash_attn3_varlen_func(*args, **kwargs)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(flag_gems.device != "cuda", reason="CUDA graph test")
def test_flash_attn3_graph_replay():
    args, kwargs = make_inputs([(1, 511), (1, 257)], (8, 2), 64, 64, 16, torch.float16)
    fn = lambda: flag_gems.flash_attn3_varlen_func(*args, **kwargs, num_splits=3)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    # Change both inputs and device metadata without recapturing the graph.
    args[0].mul_(0.5)
    kwargs["seqused_k"].copy_(
        torch.tensor([49, 0], dtype=torch.int32, device=args[0].device)
    )
    graph.replay()
    ref, _ = reference(args, kwargs)
    torch.testing.assert_close(out.cpu().float(), ref, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(
    "invalid",
    [
        "qv",
        "seqused_q",
        "attention_chunk",
        "num_splits",
        "dtype",
        "page",
        "out",
        "grad",
    ],
)
def test_flash_attn3_rejects_unsupported(invalid):
    args, kwargs = make_inputs([(1, 33)], (8, 2), 64, 64, 16, torch.float16)
    args = list(args)
    if invalid in ("qv", "seqused_q"):
        kwargs[invalid] = args[0]
    elif invalid == "attention_chunk":
        kwargs[invalid] = 4
    elif invalid == "num_splits":
        kwargs[invalid] = -1
    elif invalid == "dtype":
        args[1] = args[1].float()
    elif invalid == "page":
        args[1], args[2] = args[1][:, :15], args[2][:, :15]
    elif invalid == "out":
        kwargs[invalid] = args[0]
    elif invalid == "grad":
        args[0].requires_grad_()
    with pytest.raises((ValueError, NotImplementedError)):
        flag_gems.flash_attn3_varlen_func(*args, **kwargs)
