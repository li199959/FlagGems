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

"""Inference attention using FA3's SM80 ideas, expressed in upstream Triton.

This is not the Hopper WGMMA/TMA implementation. Short queries pack GQA heads
into the dot-product M dimension; long queries can use a static persistent
schedule. Paged loads fetch one index per page, and split-KV uses FP32 partial
outputs and log-sum-exp reduction. No external attention kernel is called.
"""

import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _flash_attn3_fwd(
    Q,
    K,
    V,
    CU_Q,
    CU_K,
    USED_K,
    TABLE,
    O,
    LSE,
    sq0: tl.constexpr,
    sq1: tl.constexpr,
    sk0: tl.constexpr,
    sk1: tl.constexpr,
    sk2: tl.constexpr,
    sv0: tl.constexpr,
    sv1: tl.constexpr,
    sv2: tl.constexpr,
    so0: tl.constexpr,
    so1: tl.constexpr,
    st0: tl.constexpr,
    st1: tl.constexpr,
    TOTAL_Q: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    GROUP: tl.constexpr,
    Q_TILES: tl.constexpr,
    TASKS: tl.constexpr,
    GRID: tl.constexpr,
    PAGED: tl.constexpr,
    PAGE: tl.constexpr,
    HAS_USED: tl.constexpr,
    PACK: tl.constexpr,
    SPLITS: tl.constexpr,
    CAUSAL: tl.constexpr,
    LEFT: tl.constexpr,
    RIGHT: tl.constexpr,
    SCALE: tl.constexpr,
    SOFTCAP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    BVD: tl.constexpr,
    PIPELINE_NS: tl.constexpr,
):
    split = tl.program_id(1)
    for task_step in range((TASKS + GRID - 1) // GRID):
        task = tl.program_id(0) + task_step * GRID
        tile = task % Q_TILES
        head_task = task // Q_TILES
        if PACK:
            batch = head_task // HK
            kv_head = head_task % HK
            packed_row = tile * BM + tl.arange(0, BM)
            qi = packed_row // GROUP
            qh = kv_head * GROUP + packed_row % GROUP
        else:
            batch = head_task // H
            qh = head_task % H + tl.zeros((BM,), tl.int32)
            kv_head = (head_task % H) // GROUP
            qi = tile * BM + tl.arange(0, BM)
        qstart = tl.load(CU_Q + batch, task < TASKS, 0)
        qlen = tl.load(CU_Q + batch + 1, task < TASKS, 0) - qstart
        if tl.min(qi, 0) < qlen:
            if PAGED:
                kstart = 0
                klen = tl.load(USED_K + batch)
            else:
                kstart = tl.load(CU_K + batch)
                if HAS_USED:
                    klen = tl.load(USED_K + batch)
                else:
                    klen = tl.load(CU_K + batch + 1) - kstart
            d = tl.arange(0, BD)
            vd = tl.arange(0, BVD)
            q = tl.load(
                Q + (qstart + qi[:, None]) * sq0 + qh[:, None] * sq1 + d[None, :],
                (qi[:, None] < qlen) & (d[None, :] < D),
                0,
            )
            m = tl.full((BM,), -float("inf"), tl.float32)
            normalizer = tl.zeros((BM,), tl.float32)
            acc = tl.zeros((BM, BVD), tl.float32)
            split_size = tl.cdiv(tl.cdiv(klen, BN), SPLITS) * BN
            begin = split * split_size
            end = tl.minimum(begin + split_size, klen)
            aligned_q = qi + klen - qlen
            if CAUSAL:
                end = tl.minimum(end, tl.max(aligned_q, 0) + 1)
            if RIGHT >= 0:
                end = tl.minimum(end, tl.max(aligned_q, 0) + RIGHT + 1)
            if LEFT >= 0:
                begin = tl.maximum(
                    begin, tl.maximum(0, tl.min(aligned_q, 0) - LEFT) // BN * BN
                )
            # Process the fully visible region without per-element masks.
            # Invalid padded query rows are harmless: they are never stored.
            # Short-query tiles keep one loop: splitting the regions costs more
            # registers and regresses their memory-bound workload on PPU.
            if BM >= 64 and LEFT < 0 and RIGHT < 0:
                full_end = end
                if CAUSAL:
                    full_end = tl.minimum(full_end, tl.min(aligned_q, 0) + 1)
                full_end = tl.maximum(begin, full_end // BN * BN)
            else:
                full_end = begin
            for INTERIOR in tl.static_range(1, -1, -1):
                loop_begin = begin if INTERIOR else full_end
                loop_end = full_end if INTERIOR else end
                for start in tl.range(loop_begin, loop_end, BN, num_stages=PIPELINE_NS):
                    ni = start + tl.arange(0, BN)
                    if PAGED:
                        if PAGE <= BN:
                            pages = start // PAGE + tl.arange(0, BN // PAGE)
                            physical = tl.load(
                                TABLE + batch * st0 + pages * st1,
                                pages * PAGE < klen,
                                0,
                            )
                            within = tl.arange(0, PAGE)
                            ko = tl.reshape(
                                physical[:, None] * sk0 + within[None, :] * sk1, (BN,)
                            )
                            vo = tl.reshape(
                                physical[:, None] * sv0 + within[None, :] * sv1, (BN,)
                            )
                        else:
                            physical = tl.load(
                                TABLE + batch * st0 + start // PAGE * st1
                            )
                            ko = physical * sk0 + (ni % PAGE) * sk1
                            vo = physical * sv0 + (ni % PAGE) * sv1
                        ko += kv_head * sk2
                        vo += kv_head * sv2
                    else:
                        ko = (kstart + ni) * sk0 + kv_head * sk1
                        vo = (kstart + ni) * sv0 + kv_head * sv1
                    # Reshaping page offsets can lose alignment information in
                    # Triton's analysis. Restore only what the actual strides prove.
                    if sk0 % 8 == 0 and sk1 % 8 == 0 and sk2 % 8 == 0:
                        ko = tl.multiple_of(ko, 8)
                    if sv0 % 8 == 0 and sv1 % 8 == 0 and sv2 % 8 == 0:
                        vo = tl.multiple_of(vo, 8)
                    k = tl.load(
                        K + ko[None, :] + d[:, None],
                        ((ni[None, :] < klen) | (INTERIOR != 0)) & (d[:, None] < D),
                        0,
                    )
                    scores = tl.dot(q, k).to(tl.float32)
                    if SOFTCAP > 0:
                        scores = SOFTCAP * (
                            2.0 / (1.0 + tl.exp(2.0 * (-scores * SCALE / SOFTCAP)))
                            - 1.0
                        )
                        scores = scores * 1.4426950408889634
                    else:
                        scores = scores * (SCALE * 1.4426950408889634)
                    if not INTERIOR:
                        valid = (ni[None, :] < klen) & (qi[:, None] < qlen)
                        if CAUSAL:
                            valid &= ni[None, :] <= aligned_q[:, None]
                        if LEFT >= 0:
                            valid &= ni[None, :] >= aligned_q[:, None] - LEFT
                        if RIGHT >= 0:
                            valid &= ni[None, :] <= aligned_q[:, None] + RIGHT
                        scores = tl.where(valid, scores, -float("inf"))
                    new_m = tl.maximum(m, tl.max(scores, 1))
                    safe_m = (
                        new_m
                        if INTERIOR
                        else tl.where(new_m == -float("inf"), 0.0, new_m)
                    )
                    alpha = tl.exp2(m - safe_m)
                    p = tl.exp2(scores - safe_m[:, None])
                    normalizer = normalizer * alpha + tl.sum(p, 1)
                    acc = acc * alpha[:, None]
                    v = tl.load(
                        V + vo[:, None] + vd[None, :],
                        ((ni[:, None] < klen) | (INTERIOR != 0)) & (vd[None, :] < DV),
                        0,
                    )
                    acc = tl.dot(p.to(v.dtype), v, acc)
                    m = new_m
            result = acc / tl.where(normalizer > 0, normalizer, 1.0)[:, None]
            logsum = tl.where(
                normalizer > 0,
                (m + tl.log2(normalizer)) * 0.6931471805599453,
                -float("inf"),
            )
            token = qstart + qi
            if SPLITS > 1:
                out_offset = (
                    (split * TOTAL_Q + token[:, None]) * H + qh[:, None]
                ) * DV + vd[None, :]
            else:
                out_offset = token[:, None] * so0 + qh[:, None] * so1 + vd[None, :]
            tl.store(O + out_offset, result, (qi[:, None] < qlen) & (vd[None, :] < DV))
            tl.store(LSE + (split * H + qh) * TOTAL_Q + token, logsum, qi < qlen)


@triton.jit
def _flash_attn3_combine(
    PART,
    PART_LSE,
    O,
    LSE,
    TOTAL_Q: tl.constexpr,
    H: tl.constexpr,
    DV: tl.constexpr,
    SO0: tl.constexpr,
    SO1: tl.constexpr,
    SPLITS: tl.constexpr,
    BS: tl.constexpr,
    BD: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    s = tl.arange(0, BS)
    d = tl.arange(0, BD)
    lse = tl.load(
        PART_LSE + (s * H + head) * TOTAL_Q + token, s < SPLITS, -float("inf")
    )
    m = tl.max(lse, 0)
    safe_m = tl.where(m == -float("inf"), 0.0, m)
    weights = tl.exp(lse - safe_m)
    denom = tl.sum(weights, 0)
    partial = tl.load(
        PART + ((s[:, None] * TOTAL_Q + token) * H + head) * DV + d[None, :],
        (s[:, None] < SPLITS) & (d[None, :] < DV),
        0,
    )
    result = tl.sum(partial * weights[:, None], 0) / tl.where(denom > 0, denom, 1.0)
    tl.store(O + token * SO0 + head * SO1 + d, result, d < DV)
    tl.store(
        LSE + head * TOTAL_Q + token,
        tl.where(denom > 0, m + tl.log(denom), -float("inf")),
    )


def _check_metadata(tensor, name, shape, device):
    if tensor is None or tensor.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if (
        tensor.device != device
        or tensor.dtype != torch.int32
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous int32 on {device}")


def _block_config(max_seqlen_q, pack, dim, vdim):
    if max_seqlen_q <= 16:
        warps = 2 if max_seqlen_q == 1 and pack and dim == vdim == 128 else 4
        return 16, 64, warps, 3 if max(dim, vdim) <= 128 else 2
    if max(dim, vdim) <= 128:
        if max_seqlen_q <= 1024:
            return 128, 32, 4, 3
        return 128, 64, 4, 2
    return 64, 32, 4, 2


def flash_attn3_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    seqused_q=None,
    seqused_k=None,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=0,
    pack_gqa=None,
    deterministic=False,
    sm_margin=0,
    return_attn_probs=False,
    s_aux=None,
    *,
    page_table=None,
    out=None,
    return_softmax_lse=False,
    persistent=False,
):
    """Forward-only FP16/BF16 varlen attention, with optional paged KV.

    Common positional arguments follow FA3's ``flash_attn_varlen_func``.
    ``page_table`` is an extension: K/V then have shape [pages, page_size,
    kv_heads, dim], ``seqused_k`` is required and ``cu_seqlens_k`` must be None.
    Otherwise K/V are [total_k, kv_heads, dim]. Q is [total_q, heads, dim].
    V's dimension may differ from Q/K. The last dimension must be contiguous.

    Causal/window masks are bottom-right aligned. Fully masked rows return
    zero and LSE=-inf. LSE has shape [heads, total_q]. ``return_attn_probs``
    follows FA3 and returns (out, LSE), not the probability matrix.

    ``num_splits=0`` selects a decode heuristic; 1 disables splitting.
    ``persistent=True`` enables a static strided tile schedule. Packing is
    automatic for short queries; both options can be overridden for profiling.
    This function does not implement backward, FP8, QV, sinks, used-Q lengths,
    or chunk attention and rejects these features explicitly.

    As with other raw attention kernels, callers must supply valid cumulative
    offsets, length bounds and page indices. Metadata contents stay on device
    (no host synchronization), including during CUDA graph capture.
    """
    unsupported = {
        "seqused_q": seqused_q,
        "qv": qv,
        "q_descale": q_descale,
        "k_descale": k_descale,
        "v_descale": v_descale,
        "s_aux": s_aux,
    }
    for name, value in unsupported.items():
        if value is not None:
            raise NotImplementedError(
                f"flash_attn3_varlen_func does not support {name}"
            )
    if attention_chunk != 0:
        raise NotImplementedError("attention_chunk is not supported")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise NotImplementedError("flash_attn3_varlen_func supports inference only")
    if (
        q.ndim != 3
        or k.ndim != (4 if page_table is not None else 3)
        or v.ndim != k.ndim
    ):
        raise ValueError("expected Q [tokens, heads, dim] and packed or paged K/V")
    if q.device.type == "cpu" or any(t.device != q.device for t in (k, v)):
        raise ValueError("Q, K and V must be on the same accelerator")
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError("Q, K and V must have the same FP16 or BF16 dtype")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("Q, K and V must have contiguous last dimensions")
    total_q, heads, dim = q.shape
    kv_heads, vdim = k.shape[-2], v.shape[-1]
    if (
        heads < 1
        or kv_heads < 1
        or heads % kv_heads
        or k.shape[-1] != dim
        or k.shape[:-1] != v.shape[:-1]
    ):
        raise ValueError("incompatible Q/K/V shapes or GQA head counts")
    if not (1 <= dim <= 256 and 1 <= vdim <= 256):
        raise ValueError("head dimensions must be between 1 and 256")
    if (
        not isinstance(max_seqlen_q, int)
        or not isinstance(max_seqlen_k, int)
        or min(max_seqlen_q, max_seqlen_k) < 0
    ):
        raise ValueError("max_seqlen_q/k must be nonnegative integers")
    if total_q and max_seqlen_q == 0:
        raise ValueError("nonempty Q requires a positive max_seqlen_q")
    if cu_seqlens_q is None or cu_seqlens_q.ndim != 1 or cu_seqlens_q.numel() < 1:
        raise ValueError("cu_seqlens_q must be a nonempty vector")
    batch = cu_seqlens_q.numel() - 1
    if total_q and batch == 0:
        raise ValueError("nonempty Q requires at least one sequence")
    _check_metadata(cu_seqlens_q, "cu_seqlens_q", (batch + 1,), q.device)
    if seqused_k is not None:
        _check_metadata(seqused_k, "seqused_k", (batch,), q.device)
    paged = page_table is not None
    page = k.shape[1] if paged else 1
    if paged:
        if cu_seqlens_k is not None or seqused_k is None:
            raise ValueError("paged KV requires seqused_k and cu_seqlens_k=None")
        if page < 16 or page & (page - 1):
            raise ValueError("page size must be a power of two >= 16")
        if (
            page_table.ndim != 2
            or page_table.shape[0] != batch
            or page_table.shape[1] < triton.cdiv(max_seqlen_k, page)
        ):
            raise ValueError("page_table is too small for batch/max_seqlen_k")
        if page_table.device != q.device or page_table.dtype != torch.int32:
            raise ValueError("page_table must be int32 on the Q device")
    else:
        _check_metadata(cu_seqlens_k, "cu_seqlens_k", (batch + 1,), q.device)
    if window_size is None:
        window_size = (-1, -1)
    if len(window_size) != 2 or any(
        not isinstance(x, int) or x < -1 for x in window_size
    ):
        raise ValueError("window_size must contain two integers >= -1")
    scale = dim**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or not math.isfinite(softcap) or softcap < 0:
        raise ValueError(
            "scale must be finite and softcap must be finite and nonnegative"
        )
    if not isinstance(num_splits, int) or not 0 <= num_splits <= 128:
        raise ValueError("num_splits must be between 0 and 128")
    if not isinstance(sm_margin, int) or sm_margin < 0:
        raise ValueError("sm_margin must be a nonnegative integer")
    if out is None:
        out = torch.empty((total_q, heads, vdim), device=q.device, dtype=q.dtype)
    elif (
        out.shape != (total_q, heads, vdim)
        or out.device != q.device
        or out.dtype != q.dtype
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must be contiguous with the output shape, dtype and device"
        )
    elif total_q and any(
        out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
        for t in (q, k, v)
    ):
        raise ValueError("out must not share storage with Q, K or V")
    lse = torch.empty((heads, total_q), device=q.device, dtype=torch.float32)
    if total_q == 0:
        return (out, lse) if return_softmax_lse or return_attn_probs else out
    group = heads // kv_heads
    pack = (max_seqlen_q <= 16 and group > 1) if pack_gqa is None else bool(pack_gqa)
    bm, bn, warps, stages = _block_config(max_seqlen_q, pack, dim, vdim)
    qtiles = triton.cdiv(max_seqlen_q * (group if pack else 1), bm)
    tasks = batch * (kv_heads if pack else heads) * qtiles
    with torch_device_fn.device(q.device):
        sms = max(
            1,
            torch_device_fn.get_device_properties(q.device).multi_processor_count
            - sm_margin,
        )
        if num_splits == 0:
            num_splits = (
                min(
                    32,
                    # Small M tiles benefit from more KV partitions even when
                    # the grid already fills the SMs. Bound scratch and keep
                    # approximately 1024 tokens of work per partition.
                    max(1, triton.cdiv(sms * 16, tasks)),
                    max(1, triton.cdiv(max_seqlen_k, 1024)),
                )
                if max_seqlen_q <= 16
                else 1
            )
        partial = (
            torch.empty(
                (num_splits, total_q, heads, vdim), device=q.device, dtype=torch.float32
            )
            if num_splits > 1
            else out
        )
        partial_lse = (
            torch.empty(
                (num_splits, heads, total_q), device=q.device, dtype=torch.float32
            )
            if num_splits > 1
            else lse
        )
        grid = min(tasks, sms) if persistent else tasks
        _flash_attn3_fwd[(grid, num_splits)](
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_k,
            page_table,
            partial,
            partial_lse,
            *q.stride()[:2],
            *(k.stride()[:3] if paged else (*k.stride()[:2], 0)),
            *(v.stride()[:3] if paged else (*v.stride()[:2], 0)),
            *out.stride()[:2],
            *(page_table.stride() if paged else (0, 0)),
            total_q,
            heads,
            kv_heads,
            dim,
            vdim,
            group,
            qtiles,
            tasks,
            grid,
            paged,
            page,
            seqused_k is not None,
            pack,
            num_splits,
            causal,
            *window_size,
            scale,
            softcap,
            bm,
            bn,
            max(16, triton.next_power_of_2(dim)),
            max(16, triton.next_power_of_2(vdim)),
            num_warps=warps,
            num_stages=stages,
            PIPELINE_NS=stages,
        )
        if num_splits > 1:
            _flash_attn3_combine[(total_q, heads)](
                partial,
                partial_lse,
                out,
                lse,
                total_q,
                heads,
                vdim,
                *out.stride()[:2],
                num_splits,
                triton.next_power_of_2(num_splits),
                triton.next_power_of_2(vdim),
                num_warps=4,
            )
    return (out, lse) if return_softmax_lse or return_attn_probs else out
