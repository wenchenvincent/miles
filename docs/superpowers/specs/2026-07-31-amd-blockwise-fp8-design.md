# Blockwise FP8 RL on AMD gfx950 — findings and proposed fixes

**Date:** 2026-07-31
**Hardware:** 8× AMD Instinct MI355X (gfx950), ROCm 7.2, torch 2.9.1
**Stack:** miles `93e71d6a6`, TransformerEngine `2.17.0+4d950f4b`, sglang `0.5.15.dev1133`
**Model:** Qwen3-30B-A3B (+ `-FP8` for rollout)

## Summary

Blockwise FP8 RL training already runs on AMD through the Megatron backend; no new
feature work is required to enable it. What the investigation found instead is a
set of shipped defects that make the AMD path either crash or train on numerically
wrong forward passes.

Two are severe:

1. **A GPU memory fault** (`HSA_STATUS_ERROR_EXCEPTION 0x1016`) that makes any
   AMD run unstable, fixed by an sglang flag that the previous validated AMD
   script carried and its replacement dropped. The fix is established
   empirically (0 faults over 8 h vs 27 in 41 min); the underlying mechanism is
   **not** understood, and the rationale given in the original comment is
   disproven below.
2. **A silent 11.6× training/rollout divergence** caused by two TransformerEngine
   environment variables that must be set as a pair. miles sets one of them and
   not the other, and the resulting mismatch is not reported anywhere.

Both are backed by measurements on this hardware, reproduced below.

## Background

`docs/advanced/fp8-low-precision.md` lists AMD blockwise FP8 as unsupported (✗ at
lines 22, 191, 198), but two AMD reference scripts already use it:

* `scripts/amd/run_deepseek_v4.py:482` — `--fp8-recipe blockwise`, with
  `fp8_training: bool = True` as the **default**
* `scripts/amd/run_qwen3_30b_a3b.py:153` — same, behind `--train-fp8`

Megatron 0.16 maps `Fp8Recipe.blockwise` to TE `Float8BlockScaling` when TE ≥
2.3.0.dev0 (`megatron/core/fp8_utils.py:565`), and TE 2.17 on this box provides it.
The path is live; the docs are stale.

## Finding 1 — HSA fault: missing `--sglang-disable-custom-all-reduce`

### Evidence

A BF16 baseline run crashed repeatedly with:

```
:0:rocdevice.cpp:3586: Callback: Queue aborting with error :
HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception. code: 0x1016
```

It reproduced on a fully idle machine (all 8 GPUs at 0% VRAM/util, verified
immediately before launch), so it is not contention. Fault rate was roughly one
per 100 s; engines were killed and restarted by fault tolerance, and the job
eventually died when recovery failed.

The cause was found in git history. The validated AMD script at the commit
referenced by the ROCm-support blog (`90b66b542`, 2026-02-18) carried:

```bash
# (AMD) Required when offload is enabled (by default) because AITER custom all-reduce
# uses IPC shared GPU memory with fixed addresses, which conflicts with
# torch_memory_saver's offload/reload that changes GPU virtual addresses.
--sglang-disable-custom-all-reduce
```

That script (`scripts/run-qwen3-4B-amd.sh`) no longer exists at HEAD — 659 commits
later it was replaced by `scripts/amd/*.py`, which do **not** set the flag. It
survives only in `run_gemma_4_26b_a4b.py:129` and `run_gemma_4_31b.py:126`.

### Measurement

Custom all-reduce is necessary and sufficient for the fault, and offload is
irrelevant to it. Four BF16 runs, same model and parallelism:

| Custom AR | Rollout offload | Train offload | HSA faults | Steps | Runtime |
|---|---|---|---|---|---|
| **off** | on | on | **0** | **548** | 8 h 07 min |
| on | on | on | 27 | 17 | 41 min |
| on | **off** | on | 5 | 0 | ~8 min |
| on | **off** | **off** | 3 | 0 | ~5 min |

The fault rate is ~0.6/min whenever custom all-reduce is enabled and **zero**
when it is disabled, regardless of offload. Offload flags were verified as
`False` in the argument dump of the relevant runs, and
`Using AiterCustomAllreduce (AMD default)` was confirmed present in each.

### The upstream rationale does not hold

The comment above attributes the problem to AITER's fixed-address IPC buffers
conflicting with torch_memory_saver's offload/reload. **That explanation is
disproven for this failure.** With both offloads disabled there is no
pause/resume anywhere, so no IPC mapping can go stale — and the faults continue
at the same rate. Removing offload in fact made things *worse* (no steps
completed at all), the opposite of what the rationale predicts.

Two candidate sub-mechanisms were checked directly and both ruled out:

* **CUDA-graph buffer registration.** `flush_graph_buffers` logs
  `"Registering %d cuda graph addresses"` whenever it registers any. That line
  is absent from both the faulting and the clean run, i.e. the count was zero.
  miles sets `SGLANG_MEMORY_SAVER_CUDA_GRAPH=true`
  (`miles/ray/rollout/server_group.py:109`), which gives aiter
  `enable_register_for_capturing=False`; that mitigation demonstrably worked.
* **Init-time IPC buffers.** aiter's `meta` and `input` buffers
  (`aiter/dist/device_communicators/custom_all_reduce.py:461-490`) are created
  during communicator init, before `load_model` enters the `weights` region.
  torch_memory_saver only tracks allocations inside an explicit `region()`
  (`torch_memory_saver/entrypoint.py:150-169`), so those buffers are never
  paused and cannot go stale.

The true cause is therefore **unidentified**: something intrinsic to aiter's
custom all-reduce on gfx950 under this workload, not an interaction with memory
offload. The fix is justified empirically, not mechanistically.

Under FP8 the fault rate drops to ~4 per 2.5 h with the flag set rather than to
zero, so a second, rarer path likely exists; also not diagnosed.

## Finding 2 — FP8 scale flags must be set as a pair

### The coupling

gfx950 has two blockwise FP8 GEMM kernels, selected at runtime
(`README.rst` in ROCm/TransformerEngine; kernel selection at
`transformer_engine/common/gemm/kittens/cdna4/blockwise_fp8_gemm.cpp:1113`):

| Variable | Controls | TE default |
|---|---|---|
| `NVTE_FP8_BLOCK_SCALING_FP32_SCALES` | what the **quantizer** emits | `0` → pow-2 |
| `NVTE_BLOCKWISE_FP8_POWER_OF_2_SCALE` | what the **GEMM** assumes | `1` → pow-2 |

The default GEMM kernel **casts incoming FP32 scales to E8M0**. Setting the first
variable without the second therefore discards exactly the precision the quantizer
was told to preserve. Nothing warns; the run proceeds with wrong numerics.

### Measurement — isolated `te.Linear` vs BF16 reference

Reproducer: `scratchpad/fp8_scale_probe.py` (~15 lines, one GPU, seconds).

| Quantizer | GEMM | rel. error |
|---|---|---|
| pow-2 | pow-2 | **0.0376** |
| FP32 | pow-2 (default) | **0.5655** |
| FP32 | FP32 | **0.0369** |

The matched FP32 pair is marginally *better* than the pow-2 pair, as theory
predicts for finer scales. The mismatch is 15× worse.

### Measurement — end-to-end RL, `train/train_rollout_logprob_abs_diff`

Metric definition: `miles/backends/training_utils/loss_hub/losses.py:314-322` —
mean absolute per-token log-probability disagreement between the trainer's forward
pass and the rollout engine's, over the identical sampled tokens. Zero iff the two
engines are numerically identical.

All runs: Qwen3-30B-A3B, `--mode debug_minimal`, 8× MI355X,
`--sglang-disable-custom-all-reduce`.

| Run | Quantizer / GEMM | n | median | mean | sd |
|---|---|---|---|---|---|
| BF16 baseline | — | 548 | 0.1042 | 0.1062 | 0.0219 |
| **A** | pow-2 / pow-2 | 129 | **0.1170** | 0.1174 | 0.0215 |
| **B** | FP32 / pow-2 ❌ | 139 | **1.3550** | 1.3574 | 0.0757 |
| **C** | FP32 / FP32 | 198 | **0.1212** | 0.1230 | 0.0242 |

```
C - A     = +0.0043   z = +1.33   not significant (Mann-Whitney agrees)
A - BF16  = +0.0127   z = +4.81   significant
C - BF16  = +0.0170   z = +6.92   significant
```

Interpretation:

* **B is catastrophic.** 11.6× run A. `exp(1.355) ≈ 3.9` — the trainer and
  rollout disagree by nearly 4× in per-token probability. Against the repo's own
  CI tolerance (`abs_floor_up: 0.02`, `tests/ci/metric_history/register.py:99`)
  this is ~62× over threshold.
* **A and C are indistinguishable.** With the GEMM correctly paired, the
  trainer-vs-rollout scale *convention* has no measurable effect, even though in
  C the trainer uses continuous FP32 scales while sglang serves pow-2 weights
  (`per_block_cast_to_fp8` → `ceil_to_ue8m0`). At n≈130–200 this resolves ~0.011
  at 3σ, so the effect is not merely unproven but bounded as small.
* **Correctly configured FP8 is cheap.** +0.013–0.017 over BF16 — significant,
  but below the project's own 0.02 noise floor.

### Who is affected today

* `scripts/amd/run_deepseek_v4.py:484` hardcodes
  `--train-env-vars '{"NVTE_FP8_BLOCK_SCALING_FP32_SCALES":"1"}'` and never sets
  the kernel flag, with `fp8_training: bool = True` as the default. **This is
  exactly configuration B.**
* `default_fp8_block_scaling_fp32_scales()` (`miles/utils/environ.py:17`) branches
  only on NVIDIA SM major ≥ 10. On ROCm `torch.cuda.get_device_capability()`
  returns `(9, 5)`, so it returns `"1"` — configuration B — for **all** AMD
  hardware. `run_qwen3_30b_a3b.py:157` escapes only because it explicitly sets `"0"`.

### Not a TransformerEngine bug

An earlier reading of this as a broken TE ROCm GEMM was wrong. TE's own GEMM test
suite passes with the quantizer and kernel matched; the 58/112 failures seen when
flipping `force_pow_2_scales` alone reproduce the *mismatch*, not a kernel defect.
Two genuine but minor upstream observations remain, neither blocking:

* TE permits one variable to be set without the other and fails silently.
* `tests/pytorch/test_float8_blockwise_gemm_exact.py:75-77` hardcodes
  `atol=1e-5, rtol=1.3e-6` for all HIP runs regardless of output dtype; bf16
  output cannot satisfy `rtol=1.3e-6` (1–3 elements per 65536 differ by one ULP).

## Finding 3 — defects in `scripts/amd/run_qwen3_30b_a3b.py`

1. **`KeyError: 'MI355X'` at construction.** `__post_init__` does
   `U.NUM_GPUS_OF_HARDWARE[self.hardware]`, but that table
   (`miles/utils/external_utils/command_utils.py:304`) contains only `H100`,
   `GB200`, `GB300`. The script cannot run at its own defaults; every run in this
   investigation required an explicit `--num-gpus-per-node 8`.
2. **Missing `--sglang-disable-custom-all-reduce`** (Finding 1).
3. **`--extra-env-vars` and `--cuda-core-dump` are silently discarded.**
   `execute_train(...)` is called without `config=args`, so it builds a fresh
   `ExecuteTrainConfig()` and reads defaults. Passing env vars requires the
   `--train-env-vars '{...}'` JSON workaround, which must be single-quoted to
   survive the shell.
4. **`NVTE_FP8_BLOCK_SCALING_FP32_SCALES: "0"` at line 157** is correct but
   contradicts `run_deepseek_v4.py`'s `"1"`, with no explanation in either.

## Proposed changes

### 1. `miles/utils/environ.py` — vendor-aware default, and couple the pair

Extend `default_fp8_block_scaling_fp32_scales()` to branch on `torch.version.hip`
and parse the `gfx###` prefix from `gcnArchName`. Do **not** key on
`get_device_capability()`: ROCm reports `(9, 5)` for gfx950, and that collision
with NVIDIA's SM 9.x namespace is precisely what hid this bug.

Return `"0"` for gfx950. Add a companion that returns the paired
`NVTE_BLOCKWISE_FP8_POWER_OF_2_SCALE` value so the two can never be set
independently, and document that they are a pair.

Unknown AMD architectures keep today's `"1"` — no silent change for hardware we
have not measured.

### 2. Refuse the broken combination

Add an assertion where the actor environment is assembled
(`miles/ray/train/actor_factory.py:31`): on ROCm, `FP32_SCALES=1` together with a
pow-2 GEMM kernel must fail loudly. This configuration produces an 11.6× drift
with no other symptom, and a silent 4× probability divergence is precisely the
kind of thing that should stop a job rather than train through it.

### 3. `scripts/amd/run_deepseek_v4.py`

Remove the hardcoded `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1` at line 484 and its
now-incorrect comment; inherit from the default. Add
`--sglang-disable-custom-all-reduce`.

### 4. `scripts/amd/run_qwen3_30b_a3b.py`

Add `--sglang-disable-custom-all-reduce`. Pass `config=args` to `execute_train`.
Drop the now-redundant explicit `"0"` so there is a single source of truth.

### 5. `miles/utils/external_utils/command_utils.py`

Add `MI300X`, `MI325X`, `MI350X`, `MI355X` → `8` to `NUM_GPUS_OF_HARDWARE`.

### 6. Documentation

`docs/advanced/fp8-low-precision.md`: AMD blockwise FP8 ✗ → ✅ for MI350X/MI355X
(lines 22, 191); drop "AMD hardware today" from *When BF16 is enough* (line 198);
qualify line 98's blanket `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1` advice, which is
Hopper/gfx942-only; document the flag pairing with the measured consequence of
getting it wrong.

### 7. Tests

`tests/fast/ray/test_actor_factory.py` already monkeypatches the default function.
Add unit tests for the ROCm branches by faking `torch.version.hip` and
`gcnArchName`, plus a test that the broken pair raises. No GPU required; runs in
the fast suite.

## Out of scope

* **The residual FP8 HSA faults** (~4 per 2.5 h with custom all-reduce disabled).
  Real but not diagnosed; BF16 shows zero over 8 hours.
* **Colocate FT engine recovery.** When an engine dies during `update_weights`
  the restart profiles almost no free VRAM and fails with
  `Loaded weights leave no GPU memory for the KV cache under
  --mem-fraction-static=0.595. Raise above 0.915`. Situational, not universal —
  recovery succeeded in other runs. Deserves its own issue.
* **`_get_scale_format` / `per_block_cast_to_fp8` inconsistency.**
  `quantizer_fp8.py:131` returns `None` meaning "default fp32 scale format", then
  the next branch calls `per_block_cast_to_fp8`, which applies `ceil_to_ue8m0`
  unconditionally — so the 128×128 path emits pow-2 scales regardless. The comment
  is wrong and the `blockwise_cast_to_fp8_triton` fallback disagrees for other
  block sizes. Genuine latent inconsistency, but measurement (run C) shows it has
  no numerical impact today.
* **gfx942 / Hopper.** Not tested here. gfx942 keeps its current `"1"`.

## Open questions

1. Should gfx950 prefer configuration A (pow-2, one variable, GEMM default) or C
   (FP32 pair, marginally better in isolation, statistically indistinguishable
   end-to-end)? A is recommended: fewer moving parts, and it matches what sglang
   already serves.
2. **What actually causes the custom-all-reduce fault?** Offload is ruled out
   (Finding 1), as are graph-buffer registration and the init-time IPC buffers.
   Worth reporting to the AITER/sglang maintainers with the four-run table; they
   may recognise it immediately. Until then the flag is a black-box workaround.
3. Is the residual FP8-only HSA fault the same root cause or a second one?
4. Do the AMD scripts need e2e CI coverage? There is currently none —
   `tests/e2e/` contains no AMD or MI3xx reference.

## Reproduction

### Minimal reproducer for Finding 2

Needs one gfx950 GPU, runs in seconds. Run it three times with different
environments; the variables must be set **before** the process starts, because
`use_f32_scales` is evaluated at class-definition time
(`transformer_engine/common/recipe/__init__.py:447`) and the kernel flag is read
by a function-static `std::getenv` at the first GEMM call. Overriding either from
inside a running process silently does nothing.

```python
# fp8_scale_probe.py
import os, torch
import transformer_engine.pytorch as tep
from transformer_engine.common.recipe import Float8BlockScaling, Format

torch.manual_seed(0)
M, K, N = 4096, 2048, 2048
x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
lin = tep.Linear(K, N, bias=False, params_dtype=torch.bfloat16).cuda()
torch.manual_seed(1); lin.weight.data.normal_(0, 0.02)

with torch.no_grad():
    ref = lin(x).float()                       # BF16 reference
r = Float8BlockScaling(fp8_format=Format.E4M3)
with torch.no_grad(), tep.fp8_autocast(enabled=True, fp8_recipe=r):
    y = lin(x).float()
print(f"ENV={os.environ.get('NVTE_FP8_BLOCK_SCALING_FP32_SCALES','unset')} "
      f"pow2={r.fp8_quant_fwd_weight.power_2_scale} "
      f"rel_err={((y-ref).abs().mean()/ref.abs().mean()).item():.6f}")
```

```bash
NVTE_FP8_BLOCK_SCALING_FP32_SCALES=0 python fp8_scale_probe.py   # -> 0.037615
NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1 python fp8_scale_probe.py   # -> 0.565495  (mismatched)
NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1 \
NVTE_BLOCKWISE_FP8_POWER_OF_2_SCALE=0 python fp8_scale_probe.py   # -> 0.036886
```

### End-to-end invocation

Raw per-step data for the four runs was collected with the following; the drift
metric is parsed from `'train/train_rollout_logprob_abs_diff'` in the job log.

```bash
python scripts/amd/run_qwen3_30b_a3b.py \
  --num-gpus-per-node 8 \
  --mode debug_minimal \
  --train-fp8 --rollout-fp8 \
  --extra-args "--save-interval 1000000 --save-retain-interval 1000000 \
                --sglang-disable-custom-all-reduce"
```

`--num-gpus-per-node 8` is a workaround for Finding 3.1; the save-interval
overrides prevent a ~400 GB checkpoint from filling the disk in `debug_minimal`,
which otherwise saves at step 2.
