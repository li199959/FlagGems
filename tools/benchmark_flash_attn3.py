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

"""Compare local Triton FA3-style attention, existing Gems and vendor FA3.

Run with CUDA_VISIBLE_DEVICES set, from the checkout with PYTHONPATH=src:.
Timings are medians of three CUDA-graph measurements in milliseconds. They
exclude compilation and Python overhead, and are not serving benchmarks.
"""

import argparse
import hashlib
import importlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton

import flag_gems
from benchmark.test_flash_attn3_varlen_func import (
    SCENARIOS,
    make_paged_case,
    vendor_attention,
)


def measure(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    samples = [triton.testing.do_bench_cudagraph(fn, rep=100) for _ in range(3)]
    return dict(median_ms=statistics.median(samples), samples_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("flash_attn3_benchmark.json")
    )
    parser.add_argument(
        "--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS)
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="compare split counts and persistent scheduling",
    )
    parser.add_argument(
        "--tune-blocks",
        action="store_true",
        help="compare a small set of Triton launch configurations",
    )
    args = parser.parse_args()
    torch.manual_seed(123)
    module = importlib.import_module("flag_gems.ops.flash_attn3")
    report = dict(
        measured_at_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
        device=str(torch.cuda.get_device_properties(0)),
        torch=torch.__version__,
        triton=triton.__version__,
        gems_path=flag_gems.__file__,
        dtype="bfloat16",
        heads=32,
        kv_heads=4,
        head_dim=128,
        page_size=16,
        timing="median of 3 CUDA graph measurements, 100 ms each",
        scenarios={},
    )
    for name in args.scenarios:
        inputs, kwargs = make_paged_case(*SCENARIOS[name])
        q, k, v, cuq, _, maxq, maxk = inputs
        providers = {
            "vendor_fa3": lambda: vendor_attention(*inputs, **kwargs),
            "gems_existing": lambda: flag_gems.flash_attn_varlen_func(
                q,
                k,
                v,
                maxq,
                cuq,
                maxk,
                seqused_k=kwargs["seqused_k"],
                block_table=kwargs["page_table"],
                causal=True,
            ),
            "gems_fa3": lambda: flag_gems.flash_attn3_varlen_func(*inputs, **kwargs),
        }
        ref = providers["vendor_fa3"]()
        pack = maxq <= 16 and q.shape[1] > k.shape[-2]
        row = dict(
            configuration=dict(
                zip(
                    ("block_m", "block_n", "num_warps", "num_stages"),
                    module._block_config(maxq, pack, q.shape[-1], v.shape[-1]),
                )
            )
        )
        for provider, fn in providers.items():
            out = fn()
            torch.testing.assert_close(out, ref, atol=0.02, rtol=0.02)
            error = (out.float() - ref.float()).abs().max().item()
            row[provider] = dict(**measure(fn), max_abs_error=error)
            print(name, provider, row[provider], flush=True)
        if args.tune:
            row["tuning"] = []
            configs = (
                [dict(num_splits=s) for s in (1, 2, 4, 8, 16)]
                if maxq <= 16
                else [dict(persistent=True)]
            )
            for config in configs:
                fn = lambda: flag_gems.flash_attn3_varlen_func(
                    *inputs, **kwargs, **config
                )
                out = fn()
                torch.testing.assert_close(out, ref, atol=0.02, rtol=0.02)
                result = dict(config=config, **measure(fn))
                row["tuning"].append(result)
                print(name, result, flush=True)
        if args.tune_blocks:
            original_config = module._block_config
            configs = [
                (m, n, w, s)
                for m, n, w in (
                    [(16, 64, 2), (16, 64, 4), (16, 128, 4), (32, 64, 4), (32, 128, 4)]
                    if maxq <= 16
                    else [
                        (64, 32, 4),
                        (64, 64, 4),
                        (64, 128, 4),
                        (128, 32, 4),
                        (128, 64, 4),
                        (128, 64, 8),
                    ]
                )
                for s in (1, 2, 3)
            ]
            row["block_tuning"] = []
            try:
                for config in configs:
                    module._block_config = lambda *unused: config
                    fn = lambda: flag_gems.flash_attn3_varlen_func(*inputs, **kwargs)
                    try:
                        out = fn()
                        torch.testing.assert_close(out, ref, atol=0.02, rtol=0.02)
                        result = dict(config=config, **measure(fn))
                    except triton.OutOfResources as exc:
                        result = dict(config=config, error=str(exc))
                    row["block_tuning"].append(result)
                    print(name, result, flush=True)
            finally:
                module._block_config = original_config
        report["scenarios"][name] = row
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
