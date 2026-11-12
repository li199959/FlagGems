# Triton FA3-style inference attention

`flag_gems.flash_attn3_varlen_func` is a forward-only Triton
implementation of SM80-compatible attention techniques. It does not call vendor
FA3 or existing Gems attention kernels. It is an experimental operator, not a
complete reproduction of FlashAttention-3's Hopper implementation.

## Design and scope

- Short queries pack GQA heads into the matrix-product M dimension, reusing each
  K/V tile across heads. Packing and split-KV work together for packed-varlen and
  paged inputs, including short multi-token queries.
- Paged loads fetch one physical index per page. Split-KV writes FP32 partial
  outputs and log-sum-exp values, then combines them in a separate Triton kernel.
- The API follows the common FA3 varlen argument order and adds a keyword-only
  `page_table` extension. Vendor paged benchmarks use `flash_attn_with_kvcache`.
- Optional persistent scheduling assigns tiles statically with a strided loop.
  It was slower on all three measured prefill workloads, so the default is
  `persistent=False`.
- The kernels use upstream Triton features suitable for an SM80 implementation.
  Hopper WGMMA/TMA and FP8 attention are outside this implementation's scope.
  Actual pipelining and performance depend on the backend compiler.

## Supported behavior

- FP16/BF16 inference, MHA/MQA/GQA, arbitrary packed sequence lengths.
- Packed K/V or paged K/V with power-of-two page sizes of at least 16.
- Q/K head dimension and V head dimension independently between 1 and 256.
- Noncontiguous outer tensor strides, including different K and V strides;
  contiguous last dimensions are required.
- Bottom-right causal and local-window masks, softcap, custom softmax scale.
- Optional contiguous output buffer and FP32 LSE `[heads, total_q]`.
- All-masked rows and empty KV produce zero output and negative-infinity LSE.
- PackGQA defaults on for queries of at most 16 tokens when KV heads are shared.
- `num_splits=0` chooses a decode split count, bounded by parallelism, scratch
  size, and approximately 1024 tokens per partition. `num_splits=1` disables it;
  explicit counts 1–128 are supported. Partial output and LSE use FP32.
- CUDA graph capture/replay, with metadata values read on device at replay time.

Backward, FP8/descales, `qv`, `seqused_q`, attention sinks and attention chunks
are rejected explicitly. This is not a KV-cache update/RoPE API. Length bounds,
cumulative offsets and physical page indices must be valid; their contents are
not copied to the CPU for validation. Output storage must be separate from Q/K/V.

The implementation uses upstream Triton language features, but the tests reported
here were run on PPU only. Upstream NVIDIA Ampere execution is not yet verified.
The operator is exported separately; existing attention and vLLM dispatch do not
automatically select it. Serving throughput and model-wide coverage have not been
measured for this branch.

## Usage

```python
import flag_gems

# Packed varlen: Q [total_q, heads, d], K/V [total_k, kv_heads, d/dv].
output = flag_gems.flash_attn3_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    causal=True,
)

# Paged KV: K/V [physical_pages, page_size, kv_heads, d/dv].
output, lse = flag_gems.flash_attn3_varlen_func(
    q, k_cache, v_cache, cu_seqlens_q, None, max_seqlen_q, max_seqlen_k,
    seqused_k=cache_seqlens, page_table=page_table, causal=True,
    return_softmax_lse=True,
)
```

## Validation and reproduction

Run from the checkout, selecting a free device explicitly:

```bash
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=src:. python3 -m pytest tests/test_flash_attn3_varlen_func.py -q
CUDA_VISIBLE_DEVICES=5 PYTHONPATH=src:. python3 tools/benchmark_flash_attn3.py --output docs/flash_attn3/benchmark_ppu.json
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=src:. python3 -m pytest benchmark/test_flash_attn3_varlen_func.py -s --level core --dtypes bfloat16
```

All 75 accuracy tests passed on GPU 4. The benchmark framework also passed all
five BF16 workloads. The accuracy suite uses an independent CPU FP32 dense reference, and separately
compares against vendor FA3 when installed. It covers shuffled pages, empty and
fully masked rows, non-power-of-two GQA ratios/dimensions, unequal Q/K lengths,
strides, window/softcap options, forced splits, automatic splits, persistent
tiles across multiple scheduling iterations, and graph replay after changing
both input values and lengths. Eight additional cases check the transition from
fully visible KV blocks to masked tails, with softcap, non-square attention,
partial query tiles, empty split partitions, and packed or paged K/V.

Changed Python files pass Black, isort and flake8; operator metadata, test marker,
and modified export checks pass. A full `pre-commit run --all-files` was attempted
and found pre-existing issues in other backends: an Iluvatar duplicate import,
MThreads formatting, and Ascend export order. Formatting changes to unrelated
files were reverted.

## Measured performance

Measured on 2026-11-12 with GPU 5 isolated: PPU-ZW810E (64 SMs, SM80 target),
Torch 2.10.0, Triton 3.5.0. All workloads use BF16, 32 query heads, 4 KV heads,
head dimension 128, page size 16, shuffled physical pages and causal attention.
The table reports milliseconds: median of three 100 ms CUDA graph measurements
after warmup, excluding compilation and Python overhead. All providers use the
same inputs. These are kernel measurements, not serving throughput.

| Workload | Vendor FA3 | Existing Gems | Initial implementation | Optimized | Slower than vendor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill 8K × 1 | 6.417 | 9.783 | 9.379 | 7.653 | 19.3% |
| Prefill 4K × 4 | 6.628 | 10.527 | 9.526 | 7.981 | 20.4% |
| Prefill 1K × 8 | 1.010 | 2.058 | 1.430 | 1.286 | 27.4% |
| Decode 4K, batch 64 | 0.378 | 0.524 | 0.417 | 0.385 | 1.8% |
| Decode 16K, batch 64 | 1.220 | 2.038 | 1.585 | 1.390 | 13.9% |

The initial column comes from the preserved 2026-11-11 measurement; all other
columns were remeasured together on 2026-11-12. Relative to the initial version,
latency fell by 18.4%, 16.2%, 10.1%, 7.7% and 12.3%, respectively. Relative to
existing Gems, the optimized implementation reduces latency by 21.8%–37.5%.
The vendor gap is now 1.8%–27.4%, down from 10.3%–46.1%. Only the measured
4K decode workload is close to parity; prefill still needs substantial work.

The default decode heuristic chooses four splits for these two workloads.
Maximum absolute differences from vendor FA3 are 0.00390625–0.0078125 for prefill
and 0.000244140625–0.00048828125 for decode. The CPU-reference suite provides an
independent check, including cases not accepted by the vendor API.

Persistent prefill took 16.03, 17.64 and 2.63 ms in the original tuning run, versus roughly
9.37, 9.59 and 1.43 ms with ordinary scheduling. A future dynamic scheduler or
different tile layout needs its own measurements before changing this default.

Raw final timings, launch configurations and the kernel source SHA256 are in
[benchmark_ppu.json](benchmark_ppu.json). The first implementation's measurements
are preserved in [benchmark_ppu_initial.json](benchmark_ppu_initial.json).
[optimization_ppu.json](optimization_ppu.json) records this round's tile, pipeline,
warp and split experiments; those exploratory measurements use two 50 ms samples.
The older [tuning_ppu.json](tuning_ppu.json) records split/persistent experiments
made before updating the initial split heuristic; its default decode timings use
one split. The benchmark tool's `--tune` and `--tune-blocks` options can rerun
split/scheduling and launch-configuration comparisons against the current source.

The main memory optimization is page-granular address loading with proven stride
alignment restored after reshaping offsets. On this PPU compiler, that changes
K/V loads from one-element to eight-element thread layouts. A numerical test
with odd dimensions exercises the path where the alignment hint cannot apply.

## Optimizations retained in this round

- Large query tiles process fully visible KV blocks separately from the masked
  boundary. This removes per-score masks and all-masked-row handling from the
  interior loop. Window attention keeps the masked path. Short query tiles keep
  one loop because splitting it made 16K decode slower (about 1.58 to 2.20 ms).
- The KV loop uses an explicit upstream `tl.range(..., num_stages=...)` pipeline.
  The usual softmax scale and base-two conversion are folded into one multiply
  when softcap is disabled. Probability/value products accumulate directly into
  the output accumulator.
- For head dimensions up to 128, prefill uses `(BM, BN, warps, stages)` of
  `(128, 64, 4, 2)` above 1024 query tokens and `(128, 32, 4, 3)` for shorter
  prefill. Short queries use `(16, 64, 4, 3)`; single-token packed GQA with
  D=DV=128 uses two warps. Larger dimensions retain conservative configurations.
- The automatic split count remains four on both measured decode workloads.
  Sweeping 1, 2, 4, 8, 16 and 32 partitions with the revised three-stage loop
  found no advantage beyond four. A PPU-specific `ppu_hint="fwd"` experiment did
  not improve prefill and is not used by the implementation.

The retained kernel and launch options use upstream Triton features. These
configuration choices are calibrated on this PPU, so another vendor's backend
still needs its own compilation, accuracy and performance validation. The
remaining work is especially short-prefill efficiency and long-context decode;
larger tiles, extra splits and static persistence did not close those gaps in
the measurements above. Layout changes and further overlap of memory operations
with matrix products require new measurements before adoption.
