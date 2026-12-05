# LightDecision-1 inference performance bounds

What limits LightDecision-1 inference on a single RTX 5060 Ti, and how close the
runtime is to those limits. All hardware numbers are measured on this machine;
the cost model uses the 4B checkpoint.

## 1. Hardware ceilings (measured)

| Resource | Measured | Notes |
| --- | --- | --- |
| BF16 GEMM | **49.7 TFLOPS** | cuBLAS, 8192×8192×8192 |
| FP16 GEMM | 48.9 TFLOPS | same |
| INT8 ConvRot GEMM | **105.5 TOPS** | Comfy-Kitchen fused kernel |
| Memory bandwidth | **383 GB/s** | copy benchmark (theoretical 448) |
| L2 | 32 MiB | weights do not fit; they stream from HBM |
| SMs / clocks | 36 / up to 3.09 GHz | GB206, sm_120 |

`torch._int_mm` only reached 52 TOPS on this GPU; the Comfy-Kitchen fused
ConvRot kernel is the one that reaches ~105 TOPS.

## 2. Cost model

Projection FLOPs dominate. For one executed text token:

* MLP (gate+up+down): 141.6 MFLOP × 32 layers = 4.53 GFLOP
* Linear attention projections: ~84 MFLOP × 24 = 2.02 GFLOP
* Full attention projections: ~73 MFLOP × 8 = 0.59 GFLOP
* **Total ≈ 7.14 GFLOP/token** = 2 × 3.57B active text parameters.

The token embedding is 1.27 GB resident but a lookup only reads the ~T gathered
rows (a few MB), so it does not stream. Text linear bytes are what stream:

| Weights | Text linear bytes | stream time @ 383 GB/s |
| --- | --- | --- |
| bf16 | **7.2 GB** | 18.8 ms |
| INT8 | **3.6 GB** | 9.4 ms |
| W4A8 | **2.03 GB** | 5.3 ms |

## 3. The ridge point: ~130 tokens per weight pass

Arithmetic intensity of one weight pass = `7.14·T GFLOP / W_bytes`. Machine
balance = `peak / BW`.

| Config | Balance (FLOP/byte) | Crossover T |
| --- | --- | --- |
| bf16 | 49.7e12 / 383e9 = 130 | **131 tokens** |
| INT8 | 105.5e12 / 383e9 = 276 | **139 tokens** |
| W4A8 (effective ~55 TFLOPS) | ~144 | **~40 tokens** |

So a prefill is **memory-bound below ~130 executed tokens** and **compute-bound
above**. Most LightDecision requests sit near or above this line; short ones are
on the memory/overhead side.

## 4. Floors vs measured

Compute floor per 1k executed tokens: bf16 144 ms, INT8 68 ms, W4A8 ~130 ms.

| Workload | exec tok | bf16 ms (TFLOPS) | INT8 ms (TFLOPS) | W4A8 ms (TFLOPS) |
| --- | --- | --- | --- | --- |
| ex3 | 213 | 58.6 (26.0) | 79.6 (19.1) | 78.6 (19.3) |
| opt8 | 400 | 91.3 (31.3) | 75.8 (37.7) | 78.5 (36.4) |
| opt32 | 1568 | 360.0 (31.1) | 298.9 (37.5) | 307.2 (36.4) |
| long1200 | 1767 | 433.0 (29.1) | 298.9 (42.2) | 314.5 (40.1) |

Utilization of measured peak: bf16 **~59%**, INT8 **~40%**, W4A8 **~73%** of an
effective ~55 TFLOPS. The INT8 gap is activation rotation + dynamic
quantization + INT8 GEMM efficiency at these (often small-M) shapes, not the GEMM
kernel itself.

## 5. The real limiter: weight passes, not just FLOPs

The runtime processes option branches in microbatches (`branch_microbatch_size`,
default 8). Each microbatch and the prefill each stream the text weights again.
For an N-option request the number of weight passes ≈ `ceil(N / microbatch)`.
That makes many-option requests bandwidth-bound even when the total token count
says compute-bound.

Measured on the W4A8 artifact (same request, only microbatch changed):

| Workload | mbs=8 | mbs=16 | mbs=32 |
| --- | --- | --- | --- |
| opt32 | 303.8 ms | **198.1 ms (1.53×)** | 202.8 ms |
| long1200 (4 opts) | 301.2 ms | 301.0 ms | 301.3 ms |
| ex3 (3 opts) | 75.6 ms | 75.8 ms | 75.4 ms |

This is why 32 options are disproportionately expensive: 4 weight passes at
mbs=8 vs 2 at mbs=16. Requests with ≤8 options are unaffected. A simple fix is
to set the microbatch from the option count (e.g. 16–32) when memory allows.

Forcing `shared_prefix` is not always better: for 32 short options it processed
fewer tokens (916 vs 1536) but ran at 216 ms vs 198 ms, because the
continuations re-stream weights per microbatch too.

## 6. Practical bounds

**Single-request latency** is `max(compute, weight-stream) + fixed overhead`
summed over passes. The fixed overhead is large at batch 1 (many small GEMMs,
attention, head, Python/driver launches):

* ex3 bf16: floor ~31 ms (compute) / 19 ms (stream), measured 58.6 ms → ~1.9× above floor.
* long1200 bf16: floor ~253 ms (compute), measured 433 ms → ~1.7× above.
* long1200 INT8: floor ~119 ms, measured 299 ms → ~2.5× above.
* long1200 W4A8: floor ~229 ms (effective 55), measured 314 ms → ~1.37× above.

**Throughput** (decisions/s) is the meaningful "efficiency" axis. With perfect
batching the weight stream is amortized and cost → compute floor:

* ex3 (1.52 TFLOP): bf16 30.6 ms → **~33 req/s**; INT8 14.4 ms → **~69 req/s**.
* Current serialized service: bf16 58.6 ms → ~17 req/s; INT8 79.6 ms → ~13 req/s.

So batching/continuous scheduling is worth roughly **2–5×** on short requests
before any kernel work, and it is the credible route past the single-request
bound.

## 7. Summary

* **Prefill** is compute-bound above ~130 tokens; the tensor-core ceilings are
  ~50 TFLOPS bf16 / ~105 TOPS INT8. The runtime reaches 59% / 40% of those.
* **Option continuations** are weight-bandwidth-bound; each microbatch re-streams
  ~7.2 / 3.6 / 2.0 GB (bf16 / INT8 / W4A8). Microbatch size is a first-order knob.
* **Short single requests** are overhead-bound: 2–5× above the compute floor.
* **VRAM** is no longer the binding constraint (2.9 GB W4A8); the binding
  constraints are weight passes (microbatch), INT8 kernel efficiency, and the
  absence of cross-request batching/caching.

### Caveats

* FLOPs ignore attention/recurrent terms, vision, and the set-attention head;
  for text they are <5% of the projection FLOPs.
* Peak numbers are large-GEMM measurements; small-M efficiency is lower.
* W4A8 "effective peak" (~55 TFLOPS) is an observed value, not a datasheet spec.

Measured with `benchmarks/quantization/` and the hardware probe; see
[`quantization.md`](quantization.md) for the VRAM results.
