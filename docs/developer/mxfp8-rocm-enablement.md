# MXFP8 on ROCm — enablement plan

**Target:** gfx950 (MI350X / MI355X). CDNA3 is out of scope — no hardware MX matmul.

**Summary:** the kernels exist. SGLang already ships native MXFP8 dense-linear and
routed-MoE kernels for CDNA4, TransformerEngine's MXFP8 GEMM already works on ROCm and
is 1.34× BF16, and Miles' own MXFP8 machinery — the quantizer, the per-sync
re-quantization, the precision-control matchers — already produces byte-correct MXFP8 on
gfx950 with no code changes. What is missing is the enablement around them: one
environment variable, two architecture gates, the AMD reference script, and CI coverage.
This document scopes that work.

Everything below was measured on 8× MI355X (`gfx950:sramecc+:xnack-`, capability `(9, 5)`)
running ROCm 7.2, torch 2.9.1+rocm7.2.0, TransformerEngine 2.17.0+4d950f4b (ROCm build),
sglang-miles 0.5.15.dev1133+g3003d70f6, Miles @ 93e71d6a6. Reproductions in §5.

---

## 1. Where things stand

| Component | State on gfx950 |
|---|---|
| **Miles MXFP8 quantizer** (`miles/utils/mxfp8.py`) | Works unmodified. Produces `(N, K)` `float8_e4m3fn` + compact, unswizzled `(N, K/32)` `uint8` scales — exactly the layout SGLang's gfx95 kernel asserts. |
| **R2 rounding rule** | E8M0 ROUND\_UP verified byte-exact against an independent OCP reference (random / zeros / bf16-max / subnormal). |
| **Byte-equality harness** (`tests/fast-gpu/test_mxfp8_quantizer.py`) | **108/108 pass on ROCm**, `rtol=atol=0`, in 1.0 s. Currently `disabled=` and registered CUDA-only. |
| **SGLang dense linear** | Native gfx95 kernel: `sglang/kernels/ops/quantization/mxfp8_amd_gfx95.py`, `tl.dot_scaled` on FP8 + E8M0 with no load-time weight reformat. |
| **SGLang routed MoE** | Native gfx95 kernel: `sglang/kernels/ops/moe/mxfp8_moe_amd_gfx95.py`, single grouped `tl.dot_scaled`; activations quantized once rather than `top_k` times. Wired at `srt/layers/moe/moe_runner/triton.py:86,183`; capability gate at `srt/layers/quantization/fp8.py:287`. **Specialized to MiniMax-M3 — see §1b.** |
| **Triton lowering** | `tl.dot_scaled(e4m3, e8m0)` emits `v_mfma_scale_f32_32x32x64_f8f6f4`. No silent fallback. |
| **TE MXFP8 GEMM** | Works behind `NVTE_ROCM_ENABLE_MXFP8=1`. 8192³ `te.pytorch.Linear`: BF16 1337 → MXFP8 **1789 TFLOP/s (1.34×)**. Without the env var TE raises `RuntimeError: MXFP8 support is not enabled.` — loud, not a silent precision fallback. |
| **`NVTE_BACKWARD_OVERRIDE`** | Already present in ROCm TE (`transformer_engine/common/recipe/__init__.py:289`). No port needed. `LayerNormMLP` still rejects it, same as upstream. |
| **Export → rollout contract** | Miles-exported operands fed straight into the gfx95 kernel: **0.141 %** rel-MAE vs an exact dequantized matmul, **3.666 %** from operand quantization alone. No layout adapter required. |

Two consequences worth stating explicitly, because earlier scoping assumed otherwise:

* **No allowlist patch is needed.** `mxfp8` is already in `QUANTIZATION_CHOICES`
  (`srt/server_args.py:160`); there is no `rocm_supported_quantization` in this branch.
  Gating happens through `Fp8Config.get_min_capability()`.
* **No new MoE kernel is needed.** AITER's own 1×32/E8M0 MoE path is w4a8 — the CK Tile
  MoE 2-stage codegen hardcodes `b_type = "fp4"` — but SGLang does not route gfx950 MXFP8
  MoE through AITER, so it is not on the critical path.

## 1c. Phase 1 result: Qwen3-30B-A3B MXFP8 serves on MI355X (2026-08-06)

With the two fixes below, Qwen3-30B-A3B MXFP8 rollout works end to end on a
single MI355X: weights load as `quant=mxfp8, fmt=e4m3` (30.13 GB, down from
56.91 GB BF16) and generations are coherent — "17 * 23 = 391", a correct
Rayleigh-scattering explanation, sensible code prose. Greedy continuations differ
from BF16, as quantization implies, but quality is comparable.

**Fix 1 — the sglang MoE wrapper (§1b), upstream of this repo.** Discriminate on
`gemm1_alpha` the way the reference triton path does, instead of assuming
SwiGLU-OAI:

```python
if gemm1_alpha is None:          # plain gated SwiGLU (Qwen3, ...)
    alpha, beta, limit = 1.0, 0.0, None
else:                            # SwiGLU-OAI (MiniMax-M3, gpt-oss)
    if gate_up_interleaved:
        raise NotImplementedError(...)
    alpha, beta = float(gemm1_alpha), 1.0
    limit = None if gemm1_limit is None else float(gemm1_limit)
```

`gate_up_interleaved` is only meaningful for the OAI variants — the reference
path consults it solely under `if gemm1_alpha is not None` — so plain-SwiGLU
models must not be rejected on it. Validated on Qwen3 geometry (4.62 % rel-MAE)
with the M3 path unchanged (3.79 %), and the two configurations produce different
tensors. **This lives in sglang, not Miles, and needs upstreaming to
`sglang-miles`.**

**Fix 2 — `--sglang-moe-runner-backend triton` (answers open item A5).** This is
the more dangerous of the two. Under the default `auto`, the MoE does *not* reach
the gfx95 kernel at all: it lands in AITER's blockwise-FP8 path
(`Fp8MoEMethod`, `QuantType.per_1x128`), which reads the 1×32 UE8M0 scales as
1×128 and emits **pure garbage — a stream of `!` tokens, with no error, no
warning, and a clean exit code**. Pinning the triton runner removes every
`per_1x128` AITER build from the log and produces correct output.

That failure mode is worth dwelling on: it is exactly the silent-precision-fallback
pattern this plan was written to guard against, it survived a successful model
load and a successful generation call, and only reading the output caught it.

Not yet measured: reward parity, the weight-sync round trip, and throughput. The
throughput seen here (119 vs 137 tok/s BF16) is not a real number — four prompts,
CUDA graphs disabled, first-call Triton compilation, and the only tuned gfx950
MXFP8 MoE config in sglang is MiniMax-M3's, so Qwen3 runs untuned.

## 1e. ROCm TE requires K % 128 == 0 for MXFP8 (measured 2026-08-06)

The training smoke aborts mid-step with:

```
RuntimeError: rocm_gemm.hip:1974 in function cublas_gemm: Assertion failed:
(k % required_k_multiple) == 0. GEMM K dimension must be multiple of 128 for
MXFP8 scaling (got K=928)
```

K here is a **token count**, not a model dimension — the wgrad GEMM contracts
over tokens. With `--use-dynamic-batch-size` the packed micro-batch token count
is essentially arbitrary, so most steps abort. This is a hard assert, not a
fallback, and it is the training-side twin of the rollout-side
`K % 128 != 0` dequantize fallback in `mxfp8_amd_gfx95.py:325`.

The AMD script now sets `--data-pad-size-multiplier 4096 --log-probs-chunk-size
1024` (matching the Blackwell reference) whenever `--train-mxfp8` is on. **That
is necessary but not sufficient**: with both applied the step still aborts, now
at K=3104.

**Root cause: a 32-vs-128 alignment mismatch, and it blocks MoE MXFP8 training
on ROCm.** The failing frame is `grouped_linear.py:1220 backward` →
`general_grouped_gemm` — the MoE expert grouped-GEMM wgrad, where K is the
*per-expert* token count. Routing makes that arbitrary, so no global data
padding can align it; it has to be padded per expert. Megatron does exactly that
(`moe_router_padding_for_quantization` → `get_fp8_align_size`), but for the
mxfp8 recipe that function returns **32** (`megatron/core/fp8_utils.py:170`) —
the OCP block size, which is all NVIDIA TE needs. ROCm TE demands **128**.

Every observed failure fits: K = 928, 3104, 2144 — all ≡ 0 (mod 32), none ≡ 0
(mod 128). (The first two were also ≡ 32 (mod 128), which looked like a fixed
offset until the third sample landed on 96; there is no offset, just 32-alignment.)

**HipKittens does not route around it in this build.** ROCm TE ships an
alternative MXFP8 GEMM backend — `libkittens_gemm.so` is installed, and
`libtransformer_engine.so` carries an undefined ref to `kittens_mxfp8_gemm`, so
dense MXFP8 GEMMs on gfx950 already go through HipKittens rather than hipBLASLt
(`use_hipkittens = is_gfx950 && !force_hipblaslt`). Two reasons it does not help
here:

* The K/M/N checks sit **above** the backend dispatch and outside
  `#ifndef USE_HIPKITTENS_GEMM` — only the bias check is conditional — so the
  HipKittens path is gated by a constraint attributed to hipBLASLt. If the
  HipKittens MXFP8 kernel tolerates K%32, that check is over-broad for it, and
  moving it into the hipBLASLt branch may be the entire fix. Worth raising
  upstream.
* A *grouped* HipKittens MXFP8 GEMM exists on TE `dev`
  (`try_kittens_grouped_mxfp8_gemm`, gfx950-only, env-gated by
  `NVTE_USE_HIPKITTENS_GROUPED_GEMM`) and targets exactly the failing MoE wgrad —
  but it postdates the pinned commit: zero grouped symbols in
  `libkittens_gemm.so`, no `NVTE_USE_HIPKITTENS*` strings anywhere in the build.

The one grouped-GEMM selector this build *does* expose,
`NVTE_USE_CUTLASS_GROUPED_GEMM=1`, was tried end to end: it parses and reaches
the trainer (`train_env_vars ... {'NVTE_USE_CUTLASS_GROUPED_GEMM': '1'}`) and the
assert still fires at K=2144. So on this TE there is no env-level workaround.

**This is a ROCm-only constraint, and it is explicitly temporary.** NVIDIA's
`common/gemm/cublaslt_gemm.cu` has no K-divisibility check in its MXFP8 branch at
all — only data-presence checks — which is why Megatron aligns to 32, the format's
block size. ROCm's `common/gemm/rocm_gemm.cu` adds one:

```cpp
const bool is_gfx1250 = cuda::sm_arch() == 125;
// TODO: Also use 32 for gfx950 once hipBLASLt (and TE) support MXFP8 GEMM with
// swizzled scales on that architecture.
const int required_k_multiple = is_gfx1250 ? 32 : 128;
```

So gfx1250 already takes 32, gfx950 does not, and the TODO names the unblock:
hipBLASLt support for MXFP8 GEMM with swizzled scales on gfx950. ROCm also
requires M and N to be multiples of 16, which NVIDIA does not. There is no env
override — the choice is arch-derived.

Worth being precise about where the limitation lives, since it decides who to
file against. The *enforcement* is TE's: `rocm_gemm.cu` raises before hipBLASLt
is ever called. The *attribution* is TE's comment, and it implicates both
components ("hipBLASLt **and** TE"). hipBLASLt's own API documents no such rule —
`HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0` is described as a plain 32-element
block mode, and "multiple of 128" does not appear in the hipBLASLt repo. So
either hipBLASLt lacks K%32 MXFP8 kernels on gfx950, or it has them and TE has
not wired up the swizzled-scale path. That was not resolved here: a
`torch._scaled_mm` probe failed uniformly, including at K=128, so the harness was
wrong and produced no signal. Settling it needs a direct hipBLASLt call
(`hipblaslt-bench` is not in the image) or the ROCm team.

**Resolved by padding to 128 (`docker/amd_patch/latest/megatron_mxfp8_align.patch`).**
Rather than wait for the constraint to relax, satisfy it: Megatron already pads
per-expert token counts via `moe_router_padding_for_quantization` →
`pad_routing_map(routing_map, get_fp8_align_size(...))`. Two changes make that
reach 128 on ROCm:

* `get_fp8_align_size()` returns 128 instead of 32 for the mxfp8 recipe when
  `torch.version.hip` is set (`megatron/core/fp8_utils.py`).
* `moe_router_padding_for_quantization` auto-enables for MXFP8 + MoE on ROCm with
  a compatible dispatcher (`transformer_config.py`), since this Megatron branch
  exposes no CLI flag for it.

Measured on 8×MI355X: the smoke clears the wgrad, completes a training step
(`train/step: 1`, `ppo_kl` 3.7e-6, `ess_ratio` 0.997), syncs weights, and runs a
second rollout — zero `multiple of 128` asserts, zero tracebacks from the GEMM.
Cost: each expert rounds up to 128 tokens rather than 32, so up to 127 dummy
tokens per expert per step (a few percent at ~1600 tokens/expert, worse at small
batch). Prefer the upstream relaxation below once it exists, and drop this patch.

Ways out that remove the padding cost, in increasing effort:

* **Bump ROCm TE to a `dev` commit carrying `try_kittens_grouped_mxfp8_gemm`,
  then set `NVTE_USE_HIPKITTENS_GROUPED_GEMM=1`.** That routes the MoE grouped
  MXFP8 GEMM through HipKittens instead of per-expert hipBLASLt calls, which is
  where the assert lives. Untested — the path is not in the current build — but
  `TRANSFORMER_ENGINE_COMMIT` (W1) already exists to try it.

* **ROCm TE relaxes `required_k_multiple` to 32 on gfx950**, once hipBLASLt
  supports swizzled scales there. This is the intended path per the source TODO,
  and it makes the ROCm requirement match NVIDIA's and Megatron's 32.
* **Megatron makes the align size backend-aware** (128 for mxfp8 on ROCm) *and*
  exposes the padding flag. Note `moe_router_padding_for_quantization` is not a
  CLI argument in `radixark/Megatron-LM@miles-main` — `arguments.py` has no
  `--moe-router-padding-*` — so it cannot be enabled from a Miles script today.
  Padding every expert to 128 also costs more than padding to 32.

Until one of those lands, MXFP8 *training* is blocked for MoE models on ROCm.
Dense-only MXFP8 training is untested but has no reason to hit this, since the
constraint is specific to the grouped GEMM's per-expert K. MXFP8 **rollout** is
unaffected and works (§1c).

## 1d. Log-prob fidelity, MXFP8 vs BF16 (measured 2026-08-06)

Same script, same config (`--mode debug_minimal`, 32 prompts, 100-token cap),
rollout 0, 8×MI355X. The BF16 arm is the control:

| | BF16 | MXFP8 |
|---|---|---|
| train forward vs reference forward | **0.0 — bit-identical** | **2.50e-3** |
| train forward vs sglang rollout | 0.1007 | 0.1119 |
| mean train log-prob | -0.234596 | -0.244118 (−0.0095, 4.06 %) |

**MXFP8 gives up bitwise reproducibility; BF16 keeps it.** At rollout 0 the actor
and reference hold identical weights, `_switch_model("ref")` swaps weights into
the same model object, and both passes run the same recipe over the same data.
BF16 returns the same float to the last digit. MXFP8 differs by 2.5e-3 — same
weights, same input, same code path, so this is nondeterminism in the MXFP8
forward rather than quantization bias. It is the concrete instance of open
question 5 (batch-invariant kernels).

### The CI failure is intermittent, not structural

An earlier revision of this doc claimed MXFP8 could never satisfy the `--ci-test`
numeric guards. **That was wrong**, and it came from comparing a one-rollout BF16
control against MXFP8's *second* rollout. Running both for two rollouts on
identical batches (`total_lengths` 251.25 in each) gives:

| | rollout 0: train vs ref | rollout 1: train vs ref | step 0 | step 1 |
|---|---|---|---|---|
| BF16 | identical | identical | `ppo_kl` 0, `kl_loss` 0 | `ppo_kl` 0, `kl_loss` 0 |
| MXFP8 | **identical** | differ 1.64e-5 | `ppo_kl` 0, `kl_loss` 0 | 3.74e-6, 5.08e-3 |

MXFP8 is bit-reproducible at rollout 0 — it passes `check_kl` there exactly as
BF16 does — and diverges only at rollout 1, after one optimizer step. BF16 stays
exact at both. So the guards are satisfiable under MXFP8 *sometimes*, which is
worse than never: an MXFP8 e2e test with them enabled would be **flaky**, not
cleanly red.

What `ppo_kl` measures makes the divergence specific. It is
`old_log_probs - log_probs` (`loss_hub/losses.py:158`) — the log-prob pass versus
the training forward, same weights, same data, no optimizer step in between at
step 0. Nonzero means **two forwards of identical weights disagreed**. That is
not explained by actor-vs-ref weight drift, and it did not happen at rollout 0.

Mechanism, partly inferred: the gradient is zero here (`grad_norm 0.0`, rewards
all zero), so AdamW's only effect is weight decay — a ~1e-7 relative change that
rounds away entirely in BF16 (proved: BF16 `kl_loss` is exactly 0 at step 1).
MXFP8 has a plausible amplifier that BF16 lacks: a single weight crossing an E4M3
bin boundary, or shifting a 32-element block's amax, changes that whole block's
scale. Sub-ULP weight motion can therefore produce visible output motion. That
would explain sensitivity, but not by itself the `ppo_kl` result, which needs the
two same-weight forwards to differ — most likely batch-packing differences
between the log-prob pass and the training pass, with MXFP8 GEMMs not being
batch-invariant. Both threads point back to open question 5.

Escape hatches today: `--ci-disable-logprobs-checker` and
`--ci-disable-kl-checker`. Using both leaves an MXFP8 CI run with no numeric
coverage at all, so they are a stopgap. The real fix is precision-aware
tolerances, and the numbers above are the evidence for choosing them
(`ppo_kl` ~1e-5, `kl_loss` ~1e-2 headroom) rather than guessing — but the
reproducibility question should be understood first, since a tolerance that
hides genuine batch-variance is not a win. Note the Blackwell MXFP8 e2e test
(`tests/e2e/megatron/test_joyai_llm_flash_mxfp8.py`) passes `ci_test=True`
without disabling it, but is `disabled="Blackwell CI not supported"` and has
therefore never run — so there is no precedent either way.

**The train/rollout mismatch is not an MXFP8 artifact.** 0.1119 under MXFP8 looks
alarming against the 0.03 CI tolerance, but BF16 measures 0.1007 on the identical
config: the gap is overwhelmingly pre-existing and MXFP8 adds ~11 % relative
(0.011 absolute). Both exceed the tolerance, so that check is unmeetable in
`debug_minimal` regardless of precision — almost certainly the 100-token
truncation, since every response is cut mid-generation (`truncated_ratio: 1.0`)
and rewards are uniformly zero. Re-measure on a real response-length budget
before drawing conclusions about the RL contract.

## 1b. The MoE kernel is MiniMax-M3-specific (measured 2026-08-06)

Attempting the Phase 1 validation run surfaced this before any model was served.
Driving `fused_experts_mxfp8` with Qwen3-30B-A3B's real expert geometry
(H=2048, I=768, E=128, top-8) on MI355X:

| Call | Result |
|---|---|
| Exactly what Qwen3-MoE passes (`gate_up_interleaved` defaults to `True`) | `NotImplementedError: native MXFP8 MoE expects uninterleaved (split) gate/up layout` |
| Forced split layout, `gemm1_alpha=1.0` | Runs, but **660 %** rel-MAE vs a plain-SwiGLU BF16 reference |
| Underlying `fused_moe_mxfp8_native`, `alpha=1.0, beta=0.0` | **4.62 %** rel-MAE — the expected MXFP8 band for a two-GEMM MoE |

The kernel's activation is `gate * sigmoid(alpha*gate) * (up + beta)`
(`jit_kernel/minimax_m3/swiglu.py`), which reduces to plain SwiGLU at
`alpha=1, beta=0`. `fused_experts_mxfp8` hardcodes `beta = 1.0` — the SwiGLU-OAI
`(up + 1)` term — and rejects the interleaved gate/up layout that every MoE model
except MiniMax-M3 uses (`gate_up_interleaved` defaults `True` in
`moe_runner/base.py:62`; only `srt/models/minimax_m3.py:326` sets it `False`).

**So the grouped `dot_scaled` MoE GEMM is real, correct, and general — the
wrapper around it is not.** Enabling Qwen3-class MoE means plumbing `beta`
(0 for plain SwiGLU) and either accepting the interleaved layout or de-interleaving
at load. That is a bounded sglang-side change, not kernel authoring, but it is
**upstream of Miles**: nothing in this repo can unblock it.

Consequences for the plan:

* **Phase 1 as written is not currently achievable.** Qwen3-30B-A3B MXFP8
  rollout fails in the first MoE layer. MXFP8 on gfx950 today covers dense
  layers and M3-shaped MoE.
* Open question 1 ("MoE-level accuracy and throughput on a real model") is
  partly answered at the kernel level — 4.62 % on Qwen3 geometry, in band — and
  still open at the model level.
* The §1 claim that sglang "already ships native MXFP8 kernels for CDNA4"
  remains true but was too broad: it holds unconditionally for dense linear, and
  only for M3's layout and activation for MoE.

## 1a. Implementation status

Phase 0 is implemented. What changed against the plan as first written:

| Item | Status |
|---|---|
| W1 TE pin | Done, and worse than assumed — see below. **The image has not been rebuilt or tested.** |
| W2 env var | Done: `default_rocm_enable_mxfp8` in `miles/utils/environ.py`, wired in `miles/ray/train/actor_factory.py`. Verified on gfx950. |
| W3 arch gates | **Dropped — not an MXFP8 item.** See below. |
| W4 / W5 AMD script | Done: `--rollout-mxfp8` / `--train-mxfp8` with guards, conversion, recipe flags, and the backend traps documented in place. |
| W6 CI | Done: `register_rocm_ci(suite="stage-c-2-gpu-mi350")`, enabled; 108/108 pass, ~16 s wall. |
| W8 docs | Done in a prior commit. |

**W1 was understated.** `v2.8_rocm` is a *tag*, not a branch, and it contains no
`NVTE_ROCM_ENABLE_MXFP8` at all — the flag first appears in `v2.10_rocm`. An image built
from the previous default therefore cannot run the MXFP8 recipe under any configuration,
which makes this a hard prerequisite rather than a version-hygiene item. The pin is now
the exact commit these measurements were taken on, via a new `TRANSFORMER_ENGINE_COMMIT`
build-arg, with a build-time warning if a TE without the flag is checked out.

**W3 was wrong.** It proposed giving `default_fp8_block_scaling_fp32_scales` a gfx95 arm
returning `"0"`. That knob belongs to the *block-wise* recipe, not MXFP8, and the two
in-tree AMD recipes disagree about the right value on the same hardware:
`scripts/amd/run_qwen3_30b_a3b.py` pins `"0"`, while `scripts/amd/run_deepseek_v4.py:483`
pins `"1"` with the comment "gfx950 uses blockwise FP8 with fp32 scales". Changing a
shared default on that basis would alter existing block-wise FP8 runs to no MXFP8 benefit.
The other half of W3 — the Blackwell assert at `scripts/run_qwen3_30b_a3b.py:55` — is
unreachable from AMD, since that script's `hardware` Literal is NVIDIA-only. Resolving
which scale format gfx950 block-wise FP8 actually wants is worth doing, but it is separate
work.

**R10's zero weight decay was left alone.** The Blackwell reference script also trains
MXFP8 with `--weight-decay 0.1`, so applying the recipe's "0 on low-precision weights"
rule to the AMD script alone would create a divergence between the two references. It
remains open for both.

**Unrelated bug found while testing.** `NUM_GPUS_OF_HARDWARE`
(`miles/utils/external_utils/command_utils.py:304`) has no entry for MI350X / MI355X — nor
for B200 / B300 — so `scripts/amd/run_qwen3_30b_a3b.py` raises `KeyError` unless
`--num-gpus-per-node` is passed explicitly. Pre-existing and not MXFP8-specific, so left
untouched.

## 2. Work items

### W1 — reconcile the TransformerEngine pin *(blocking, do first)*

`docker/Dockerfile.rocm:40-41` pins `ROCm/TransformerEngine@v2.8_rocm`; the validated
environment runs **2.17.0+4d950f4b**. MXFP8 availability, `NVTE_ROCM_ENABLE_MXFP8`
semantics, and `NVTE_BACKWARD_OVERRIDE` are all version-dependent, so none of §1
reproduces under the pinned branch without checking. Pin to what is actually validated,
or validate the pin.

### W2 — set `NVTE_ROCM_ENABLE_MXFP8`

Zero occurrences in the repository today. Without it, any `--fp8-recipe mxfp8` run on
ROCm dies at the first GEMM. Set it where the recipe is selected — either
`miles/ray/train/actor_factory.py:31`, alongside the existing
`NVTE_FP8_BLOCK_SCALING_FP32_SCALES` default, or the AMD script's `misc_env_vars` block
the way `scripts/amd/run_qwen3_30b_a3b.py:156-162` already handles blockwise FP8.

### W3 — widen two Blackwell-only architecture gates

* `scripts/run_qwen3_30b_a3b.py:55-56` asserts `hardware in ("B200","B300","GB200","GB300")`
  for any MXFP8 flag.
* `miles/utils/environ.py:17-28` picks the FP8 scale format from
  `torch.cuda.get_device_capability()`, returning `"0"` only when `major >= 10`. gfx950
  reports `(9, 5)` and silently takes the pre-Blackwell branch.
  `scripts/amd/run_qwen3_30b_a3b.py:157` already hardcodes `"0"` to work around this —
  evidence the gate is wrong for CDNA4, not merely untested. Add a gfx95 arm rather than
  accumulating per-script overrides.

### W4 — MXFP8 in the AMD reference script

`scripts/amd/run_qwen3_30b_a3b.py` exposes only `rollout_fp8` / `train_fp8` (blockwise).
Add `rollout_mxfp8` / `train_mxfp8` with `--fp8-format e4m3 --fp8-recipe mxfp8`, the
checkpoint conversion step (`tools/convert_hf_to_mxfp8.py`), and the same two mutual-
exclusion rules the B200 script enforces. **Do not copy the B200 SGLang arguments** — see
W5. Also note the recipe wants `--weight-decay 0` on low-precision weights; the script
currently sets `0.1` (line 127).

### W5 — AMD-correct SGLang backend selection

Two traps, both of which silently produce a working-but-wrong configuration:

* **Leave `--sglang-fp8-gemm-backend` unset.** `dispatch_w8a8_mxfp8_linear()`
  (`srt/layers/quantization/fp8_utils.py:443-457`) tests explicit backends *first* and
  reaches the `_is_hip and _is_gfx95_supported` branch only on fall-through. Passing
  `triton` — what `scripts/run_qwen3_30b_a3b.py:337` does for B200 — selects the generic
  `triton_mxfp8_blockscaled_linear` and never reaches the gfx95 `dot_scaled` kernel.
* **Set `--sglang-moe-runner-backend triton`, and never `cutlass`.**
  `MXFP8_MOE_RUNNER_BACKEND_CHOICES` is `['cutlass', 'deep_gemm', 'flashinfer_trtllm',
  'flashinfer_trtllm_routed']` — all NVIDIA. The gfx95 MoE path is reached only through
  the Triton runner. **Measured (§1c): `AUTO` does not reach it** — the MoE falls into
  AITER's blockwise-FP8 path and silently emits garbage tokens, so this must be pinned.
  Done in `scripts/amd/run_qwen3_30b_a3b.py`.

The EP restriction inherited from the NVIDIA recipe may not apply here either: it exists
because cutlass MoE asserts `ep_size == 1` (`srt/server_args.py:5745-5750`), and the AMD
path does not go through cutlass. Worth measuring — it changes the parallelism plan.

### W6 — CI coverage

`tests/fast-gpu/test_mxfp8_quantizer.py` passes on ROCm today but is `disabled=` and
registered `register_cuda_ci(suite="stage-b-2-gpu-h200")`. Re-enable it and add
`register_rocm_ci` on an MI350 suite. This is the R8 quantizer contract; it should not be
invisible to ROCm CI while MXFP8 is being brought up.

### W7 — weight-sync round trip on AMD

The re-quantize-per-sync path (`megatron_to_hf/processors/quantizer_mxfp8.py` via
`update_weight/hf_weight_iterator_*`) is shared with the NVIDIA path and its quantizer is
byte-verified on ROCm, but the full sync has not been run on AMD. Verify per-tensor byte
identity across the weight-update boundary — E4M3 payloads *and* E8M0 scale tensors — at
step 0 and after N syncs. `--check-weight-update-equal` (`miles/utils/arguments.py:2758`)
and SGLang's `ModelRunner.check_weights` already exist; this is mostly wiring.

Add the export assertion while here — shape `(N, K/32)`, dtype `uint8`, no tile-blocked
reordering — so the property measured in §1 cannot silently regress.

### W8 — documentation

`docs/advanced/fp8-low-precision.md` marks AMD ✗ for both blockwise FP8 and MXFP8, and
describes master weights as BF16 when they are FP32. Correct alongside the enablement.

## 3. Phases

**Phase 0 — enablement (days).** W1 → W2, W3, W4, W5, W6, W8.
*Exit:* `--rollout-mxfp8 --train-mxfp8` parses and launches on MI355X; quantizer test
green in ROCm CI.

Note that the exit criteria an earlier revision assigned to this phase — scaled-MFMA
confirmed in the disassembly, byte-equality across `random / boundary / zeros / maxes` —
are already met (§1). They need locking into CI, not establishing.

**Phase 1 — rollout validation. Blocked on the MoE wrapper (§1b).** Serving
Qwen3-30B-A3B MXFP8 raises `NotImplementedError` in the first MoE layer, so the
prerequisite is an sglang-side change: plumb `beta` and accept (or de-interleave) the
interleaved gate/up layout. Then serve on MI355X, confirm the gfx95 grouped-GEMM kernel
is the one actually running rather than a dequantizing runner, and measure quality
against a BF16 reference and throughput against both BF16 and blockwise FP8. Sweep the
model's real shapes against the `K % 128` dequantize fallback (`mxfp8_amd_gfx95.py:325`).
*Exit:* MXFP8 serving matches BF16 within expected quantization error, gfx95 MoE path
confirmed live, throughput characterized.

Until that lands, the reachable subset is a **dense-only** validation: convert with the
expert layers held in high precision, which exercises the checkpoint format, the loader,
the gfx95 dense linear kernel, and the weight-sync round trip on a real model.

**Phase 2 — the RL contract (parallel with Phase 1).** W7.
*Exit:* byte-identical weights across the sync boundary, asserted in CI.

**Phase 3 — training side. Blocked for MoE models (§1e).** The MoE expert
grouped-GEMM wgrad aborts on ROCm TE's `K % 128 == 0` assert, because Megatron
pads per-expert token counts to 32. Needs either ROCm TE relaxing to 32 or
Megatron becoming backend-aware; neither is a Miles change. What follows applies
once that is unblocked: `--fp8-recipe mxfp8` end to end under Megatron on ROCm,
starting with `NVTE_BACKWARD_OVERRIDE=high_precision` — BF16 backward on original
operands, which tracks the BF16 reward curve in the reference ablation, skips the
columnwise copy, and saves memory. Wire the R6/R7 precision-control flags; they come from
the shared `radixark/Megatron-LM@miles-main` branch the ROCm image already builds, so
expect a gate audit rather than a port.
*Exit:* Qwen3-30B-A3B GRPO on 8×MI355X, MXFP8 rollout + forward + BF16 HP backward,
reward tracking BF16, mismatch bounded and non-increasing over 100+ steps.

**Phase 4 — memory.** `--fp8-param-gather` parity and dropping Megatron's extra BF16
weight copy. Until then MXFP8 is a throughput win, not a capacity win.

## 4. Open questions

1. **MoE-level accuracy and throughput of the gfx95 kernel on a real model.** The one
   genuinely open item, and the first measurement to take after Phase 0. The kernel is
   numerically sound at the linear level and provably uses scaled MFMA, but MoE-level
   error accumulation, routing interaction, and achieved TFLOPs on production shapes are
   unmeasured.
2. **Shape and layout coverage.** No published matrix for ROCm TE's MXFP8. The 8192³ TN
   case works; sweep shapes, TN/NT/NN, K-alignment, and grouped-GEMM reachability under
   `NVTE_ROCM_ENABLE_MXFP8=1` and record where it falls back. Needed for Phase 3 sizing.
3. **EP with the gfx95 MoE runner** — see W5.
4. **Cross-vendor bit-equivalence** of CDNA4 scaled MFMA vs tcgen05 block-scale
   application. Both are exponent adds on a 32-element block at bias 127 and should
   agree; the quantizer half is settled on both sides, so what remains is feeding
   identical bytes and scales to both vendors against an fp32 dequant reference. Not
   blocking — it is what would let the portability claim be stated without hedging.
5. **Deterministic / batch-invariant kernels.** A zero-mismatch ("True On-Policy") MXFP8
   recipe on AMD additionally needs batch-invariant AITER MLA and MoE kernels. The
   quantizer contract is necessary but not sufficient.

## 5. Reproductions

**Byte-equality (R8).** `python -m pytest tests/fast-gpu/test_mxfp8_quantizer.py -x -q`
→ 108 passed in 1.01 s.

**E8M0 ROUND_UP (R2).** Quantize with `miles.utils.mxfp8.mxfp8_quantize`; compare scale
bytes against `e = exponent(amax/448) + (mantissa != 0)`. Max byte difference 0 for
`random / zeros / maxes / 6e-8`.

**Triton lowering.** Compile a `tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3")` kernel and
inspect `handle.asm["amdgcn"]`; the only MFMA emitted is
`v_mfma_scale_f32_32x32x64_f8f6f4`.

**TE MXFP8 GEMM.** `te.pytorch.Linear(8192, 8192)` on an 8192-row BF16 input under
`MXFP8BlockScaling(fp8_format=Format.E4M3)`: BF16 0.822 ms / 1337 TFLOP/s, MXFP8
0.615 ms / 1789 TFLOP/s.

**Export → rollout.** `mxfp8_quantize(w)` → `(2048,4096)` `float8_e4m3fn` +
`(2048,128)` `uint8`, passed to
`sglang.kernels.ops.quantization.mxfp8_amd_gfx95.dot_scaled_mxfp8_blockscaled_linear`;
error split in §1.
