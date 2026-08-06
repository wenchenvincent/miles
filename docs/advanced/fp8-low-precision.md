---
title: Low Precision RL
description: Unified low-precision pipelines for RL — block-wise FP8, MXFP8, and NVFP4 across rollout and training.
---
A common failure mode in MoE RL is precision drift between training and
inference. Pipelines that train in BF16 and serve in FP8 accumulate per-layer
numerical disagreement, which compounds into divergent log-probabilities and
gradients pointing in unintended directions.

Miles supports a unified low-precision path where rollout and training share
the same quantization logic on the forward pass. Quantization is confined to
that forward pass: parameters stay BF16, master weights stay FP32, and the
backward pass is unquantized. The same path is wired up for three formats today —
**block-wise FP8**, **MXFP8**, and (experimental) **NVFP4** — plus the
lower-friction "BF16 train + FP8 inference" mode that's useful when standing
up a new model architecture.

## Choose a precision

| Format | Block layout | Hardware | Models tested | Maturity |
|---|---|---|---|---|
| **BF16** | — | All NVIDIA + AMD MI300X / MI325 / MI350 / MI355X | All | Baseline |
| **FP8 block-wise** (DeepSeek-style) | 128×128, FP32 scales | Hopper (H100 / H200), Blackwell (B200+), AMD CDNA3 + CDNA4 (MI300X / MI325 / MI350X / MI355X) | Qwen3-4B, Qwen3-30B-A3B, DeepSeek-V3 / R1, DeepSeek-V4 (AMD CDNA4) | Generally available |
| **MXFP8** | 1×32, UE8M0 scales | Blackwell (B200, B300, GB200, GB300); CDNA4 (MI350X / MI355X) [wired, unvalidated](#mxfp8-on-amd) | Qwen3-30B-A3B | Beta (NVIDIA) / experimental (AMD) |
| **NVFP4** (E2M1) | 1×16, two-level (FP8 + FP32) scales, MoE experts only | Blackwell, following the TransformerEngine NVFP4 reference | — | Experimental |

## Rollout × training compatibility

Each row is a rollout (inference) precision; each column is the trainer's
forward precision. ✅ = supported; ✗ = not supported.

| Rollout \ Train | BF16 | FP8 block-wise | MXFP8 | NVFP4 |
|---|---|---|---|---|
| **BF16**           | ✅ baseline | ✗ | ✗ | ✗ |
| **FP8 block-wise** | ✅ | ✅ Hopper + Blackwell + AMD | ✗ | ✗ |
| **MXFP8**          | ✅ | ✗ | ✅ Blackwell, ⚠️ CDNA4 | ✗ |
| **NVFP4**          | ✗ | ✗ | ✗ | 🚧 coming soon |

Two rules enforced in the reference script
(`scripts/run_qwen3_30b_a3b.py`):

* `--rollout-mxfp8` and `--rollout-fp8` are mutually exclusive.
* `--train-mxfp8` requires `--rollout-mxfp8` (no MXFP8-train + FP8-rollout
  combo).

## Unified training recipe

| Stage | Typical pipeline | Miles unified low-precision |
|---|---|---|
| Rollout (forward) | FP8 / MXFP8 GEMM | FP8 / MXFP8 GEMM |
| Trainer (forward) | BF16 GEMM | FP8 / MXFP8 GEMM with matching quant config |
| Trainer (backward) | BF16 grads | BF16 backward, FP32 grad accumulation |
| Optimizer | FP32 master | FP32 master |

The forward pass in training matches rollout. Nothing below the forward pass is
quantized: model parameters stay BF16, the optimizer keeps FP32 master weights
(Megatron's `--main-params-dtype` default), and the reference recipes accumulate
gradients in FP32 (`--accumulate-allreduce-grads-in-fp32`). That is what keeps
the gradient signal stable.

Low precision therefore exists in exactly two places, both derived from the same
BF16 parameters:

* **inside the trainer's forward GEMM**, where TransformerEngine casts to
  FP8 / MXFP8 per GEMM and discards the quantized copy afterwards;
* **at each weight-update sync**, where Miles re-quantizes the BF16 parameters
  and ships the quantized payload plus scales to sglang.

Both use the same quantizer and rounding rule, so the trainer's forward and the
rollout see identical bytes. Quantization at sync time is driven by the
`quantization_config` of `--hf-checkpoint`: point it at a quantized checkpoint
and every sync quantizes; point it at a BF16 one and the weights pass through
untouched.

## Modes

### 1. BF16 train + FP8 inference

The lowest-friction path. SGLang loads FP8 weights while the trainer keeps a
BF16 `torch_dist` checkpoint. There is precision drift between the two paths;
on MoE workloads, pair this with R3 (and optionally TIS).

```bash
hf download Qwen/Qwen3-30B-A3B-FP8 --local-dir /root/Qwen3-30B-A3B-FP8

CKPT_ARGS=(
   --hf-checkpoint /root/Qwen3-30B-A3B-FP8        # FP8 weights for SGLang
   --ref-load      /root/Qwen3-30B-A3B_torch_dist  # BF16 torch_dist for trainer
)
```

### 2. Unified block-wise FP8 (DeepSeek-style)

Rollout and training share the same block-wise FP8 quantization. This is the
recipe to use on Hopper, and the recipe DeepSeek-V3 / DeepSeek-R1 ship in.
Block layout is 128×128 with FP32 scales.

```bash
--transformer-impl transformer_engine
--bf16
--fp8-format e4m3
--fp8-recipe blockwise

# Optional, for MoE numerical stability
--use-tis
```

| Flag | Effect |
|---|---|
| `--transformer-impl transformer_engine` | Routes Megatron's forward through TransformerEngine so FP8 GEMM is engaged. |
| `--fp8-format e4m3` | Forward FP8 format used by TransformerEngine. |
| `--fp8-recipe blockwise` | 128×128 block-wise quantization; sglang must serve weights in the matching layout. |
| `--use-tis` | Truncated Importance Sampling for residual precision drift. |

`NVTE_FP8_BLOCK_SCALING_FP32_SCALES` selects FP32 (`1`) vs power-of-two (`0`)
block scales. Miles sets it in the actor env automatically
(`miles/ray/train/actor_factory.py`), defaulting by hardware — `0` on Blackwell,
where TransformerEngine emulates the block-wise recipe with MXFP8 and so
requires power-of-two scales. Export it yourself to override. The AMD reference
script pins it to `0` explicitly (`scripts/amd/run_qwen3_30b_a3b.py`).

For models that already ship 128×128 block-wise FP8 weights (DeepSeek-V3,
DeepSeek-R1, `Qwen/Qwen3-30B-A3B-FP8`), point `--hf-checkpoint` at the
block-wise FP8 directory and let SGLang autodetect. Otherwise convert with
`tools/convert_hf_to_fp8.py`.

For MoE workloads, also consider `--use-rollout-routing-replay` (R3). The
canonical recipe leaves it commented out by default but the flag is available.

Reference recipes:

* [`examples/infra_features/low_precision/run-qwen3-4b-fp8.sh`](https://github.com/radixark/miles/blob/main/examples/infra_features/low_precision/run-qwen3-4b-fp8.sh) — single-node Qwen3-4B.
* [`examples/infra_features/low_precision/run-qwen3-30b-a3b-fp8-two-nodes.sh`](https://github.com/radixark/miles/blob/main/examples/infra_features/low_precision/run-qwen3-30b-a3b-fp8-two-nodes.sh) — two-node Qwen3-30B-A3B.

On AMD, the same recipe is driven by
[`scripts/amd/run_qwen3_30b_a3b.py`](https://github.com/radixark/miles/blob/main/scripts/amd/run_qwen3_30b_a3b.py)
(`--rollout-fp8` / `--train-fp8`, MI350X / MI355X);
[`scripts/amd/run_deepseek_v4.py`](https://github.com/radixark/miles/blob/main/scripts/amd/run_deepseek_v4.py)
enables block-wise FP8 training by default.

### 3. Unified MXFP8 (Blackwell)

MXFP8 uses a finer block layout (1×32) with UE8M0 (power-of-two) scales packed
as `uint8`. Weights are stored as `float8_e4m3fn`. This is the format wired
into the Blackwell path of the Qwen3-30B-A3B reference script.

**Hardware**: Blackwell — B200, B300, GB200, GB300. The reference script asserts
the GPU class on enable (`scripts/run_qwen3_30b_a3b.py`). CDNA4 implements the
same OCP MX format natively and has its own recipe and backends — see
[MXFP8 on AMD](#mxfp8-on-amd); the flags below are the Blackwell ones.

**Train flags** — same Megatron knobs as FP8, with `mxfp8` recipe:

```bash
--transformer-impl transformer_engine
--bf16
--fp8-format e4m3
--fp8-recipe mxfp8
```

**Rollout flags** — sglang side:

```bash
--sglang-fp8-gemm-backend triton
--sglang-moe-runner-backend cutlass
# DeepEP / DeepGEMM are not yet supported with MXFP8 in sglang;
# do not set --sglang-moe-a2a-backend deepep here.
```

**Conversion**. There is no HF-shipped MXFP8 checkpoint for Qwen3 today, so
convert from BF16 first:

```bash
python tools/convert_hf_to_mxfp8.py \
   --model-dir /root/models/Qwen3-30B-A3B \
   --save-dir  /root/models/Qwen3-30B-A3B-MXFP8
```

The tool quantizes every 2D `*.weight` tensor whose last dim is divisible by
32, except `layernorm`, `embed`, `router`, `mlp.gate.`, `norm`, `lm_head`,
`eh_proj`, `weights_proj` (`tools/convert_hf_to_mxfp8.py`). The HF
config is rewritten with:

```json
{
  "quant_method": "mxfp8",
  "fmt": "e4m3",
  "weight_block_size": [1, 32],
  "scale_fmt": "ue8m0",
  "activation_scheme": "dynamic"
}
```

**Caveats**:

* No DeepEP / DeepGEMM yet — MoE all-to-all uses the cutlass MoE runner, which
  does not currently support EP. Plan EP/PP accordingly.
* `--train-mxfp8` requires `--rollout-mxfp8` (the script enforces this).

**Reference recipe**: [`scripts/run_qwen3_30b_a3b.py`](https://github.com/radixark/miles/blob/main/scripts/run_qwen3_30b_a3b.py)
with `--rollout-mxfp8 --train-mxfp8 --hardware B200`. There is no dedicated
shell script under `examples/infra_features/low_precision/` yet.

### 4. NVFP4 (experimental)

NVFP4 is FP4 E2M1 with 1D block scaling (group size 16) and a two-level scale
(per-block FP8 + per-tensor FP32), following the TransformerEngine NVFP4
reference. Today only **MoE expert GEMMs** are quantized; dense layers stay in
their original precision.

The full unified NVFP4 recipe is in development.

## Hardware support

| GPU | BF16 | FP8 block-wise | MXFP8 | NVFP4 |
|---|---|---|---|---|
| NVIDIA H100 / H200 | ✅ | ✅ | ✗ | ✗ |
| NVIDIA B200 / B300 / GB200 / GB300 | ✅ | ✅ | ✅ | 🚧 in development |
| NVIDIA A100 | ✅ | ✗ | ✗ | ✗ |
| AMD MI300X / MI325 (CDNA3) | ✅ | ⚠️ supported, untested | ✗ (no hardware MX matmul) | ✗ |
| AMD MI350X / MI355X (CDNA4) | ✅ | ✅ | ⚠️ [wired up, not yet validated](#mxfp8-on-amd) | ✗ |

⚠️ = the pieces are in place but no end-to-end run backs it yet. For CDNA3
block-wise FP8 that means no recipe exercises it at all: it runs on the
hardware, the AMD reference scripts simply target CDNA4. Note that CDNA3 uses
the FNUZ FP8 variants where CDNA4 uses OCP E4M3FN, so scale and checkpoint
handling are worth checking first. For CDNA4 MXFP8 it means the recipe is wired
and the quantizer contract is verified, but reward parity is not — see below.

### MXFP8 on AMD

CDNA4 (gfx950) implements OCP MX natively — `v_mfma_scale_f32_*` consumes an
E8M0 exponent shared by 32 K-dimension elements, and gfx950 uses OCP
E4M3FN/E5M2 rather than CDNA3's FNUZ variants, so the element encoding matches
NVIDIA's bit for bit. Miles' own MXFP8 machinery is architecture-neutral and
already produces correct MXFP8 there: the quantizer, the per-sync
re-quantization, and the precision-control matchers all run unmodified.

sglang supplies the other half: native gfx950 MXFP8 kernels for both dense
linear and routed MoE, each built on Triton's `tl.dot_scaled`, which lowers to
`v_mfma_scale_f32_*` on this architecture.

<Warning>
**MoE models other than MiniMax-M3 need an sglang-side patch.** sglang's gfx950
MXFP8 MoE wrapper is specialized to MiniMax-M3: it rejects the interleaved
gate/up layout every other MoE model uses (`NotImplementedError: native MXFP8
MoE expects uninterleaved (split) gate/up layout`) and hardcodes the SwiGLU-OAI
`(up + 1)` term, so an unpatched Qwen3-30B-A3B MXFP8 rollout fails in the first
MoE layer. The kernel underneath is general — it is the wrapper that needs to
discriminate on `gemm1_alpha`, exactly as the reference triton path does. With
that fix, Qwen3-30B-A3B MXFP8 serves correctly on MI355X.
</Warning>

The recipe is wired up on the AMD reference script:

```bash
python scripts/amd/run_qwen3_30b_a3b.py \
   --hardware MI355X --num-gpus-per-node 8 \
   --rollout-mxfp8 --train-mxfp8
```

`--train-mxfp8` requires `--rollout-mxfp8`, and the script converts the BF16
checkpoint with `tools/convert_hf_to_mxfp8.py` on the way in.

The Blackwell recipe's sglang backends do not carry over, and the two knobs pull
in opposite directions:

* **Leave `--sglang-fp8-gemm-backend` unset.** The gfx95 dense kernel sits on the
  `auto` fall-through branch of `dispatch_w8a8_mxfp8_linear`, so passing `triton`
  selects the *generic* MXFP8 linear instead of the gfx95 one.
* **Set `--sglang-moe-runner-backend triton`** (never `cutlass`, which is
  NVIDIA-only). The gfx95 MoE kernel is reachable only through the triton runner.
  Under `auto` the MoE instead lands in AITER's blockwise-FP8 path, which reads
  the 1×32 UE8M0 scales as 1×128 and produces **garbage tokens with no error or
  warning**. The AMD reference script sets this for you.

Two things to know before running it:

* **The image must carry a TransformerEngine of at least `v2.10_rocm`.** MXFP8
  is gated behind `NVTE_ROCM_ENABLE_MXFP8`, which does not exist in earlier
  refs; Miles sets that variable for you when the recipe is selected on gfx950.
  Images built before the pin moved cannot run MXFP8 at all.
* **Rollout is validated; training is not.** Qwen3-30B-A3B MXFP8 serves
  correctly on MI355X (coherent generations, gfx95 MoE kernel confirmed on the
  path), the quantizer contract is byte-exact against the TransformerEngine
  reference, and a dense MXFP8 GEMM measures 1.34× BF16. Still open: reward-curve
  parity against BF16, the live weight-update round trip, and throughput — the
  only tuned gfx950 MXFP8 MoE config in sglang is MiniMax-M3's, so Qwen3 runs
  untuned. Block-wise FP8 remains the settled choice on AMD;
  `docs/developer/mxfp8-rocm-enablement.md` in the repo records what is measured
  and what is not.

CDNA3 (MI300X / MI325) has no hardware MX matmul, so MXFP8 is not planned there;
sglang converts MXFP8 checkpoints to block-wise FP8 at load on that generation.

## When BF16 is enough

* Dense models below ~30 B.
* A100 hardware (no FP8 GEMM).
* Production runs on AMD, where block-wise FP8 is the settled low-precision
  option — MXFP8 on CDNA4 is wired but unvalidated, and NVFP4 has no path.
* Bring-up of a new model architecture, where clean BF16 numerics simplify
  debugging.

