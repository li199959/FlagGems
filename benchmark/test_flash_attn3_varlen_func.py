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

from . import base

SCENARIOS = {
    "prefill_8k_x1": (8192, 8192, 1),
    "prefill_4k_x4": (4096, 4096, 4),
    "prefill_1k_x8": (1024, 1024, 8),
    "decode_4k_b64": (1, 4096, 64),
    "decode_16k_b64": (1, 16384, 64),
}


def make_paged_case(qlen, klen, batch, dtype=torch.bfloat16):
    device = flag_gems.device
    pages_per_seq = (klen + 15) // 16
    pages = batch * pages_per_seq
    q = torch.randn(qlen * batch, 32, 128, device=device, dtype=dtype)
    k = torch.randn(pages, 16, 4, 128, device=device, dtype=dtype)
    v = torch.randn_like(k)
    table = torch.randperm(pages, device=device, dtype=torch.int32).reshape(
        batch, pages_per_seq
    )
    cuq = torch.arange(batch + 1, device=device, dtype=torch.int32) * qlen
    used = torch.full((batch,), klen, device=device, dtype=torch.int32)
    return (q, k, v, cuq, None, qlen, klen), dict(
        page_table=table, seqused_k=used, causal=True
    )


def vendor_attention(q, k, v, cuq, cuk, maxq, maxk, page_table, seqused_k, causal):
    import flash_attn_interface as fa3

    return fa3.flash_attn_with_kvcache(
        q,
        k,
        v,
        cu_seqlens_q=cuq,
        max_seqlen_q=maxq,
        max_seqlen_k=maxk,
        cache_seqlens=seqused_k,
        page_table=page_table,
        causal=causal,
    )


class FlashAttn3Benchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = list(SCENARIOS.values())

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            args, kwargs = make_paged_case(*shape, dtype=dtype)
            yield (*args, kwargs)


@pytest.mark.flash_attn3_varlen_func
def test_flash_attn3_varlen_func():
    pytest.importorskip("flash_attn_interface")
    bench = FlashAttn3Benchmark(
        op_name="flash_attn3_varlen_func",
        torch_op=vendor_attention,
        gems_op=flag_gems.flash_attn3_varlen_func,
        dtypes=[torch.float16, torch.bfloat16],
    )
    bench.run()
