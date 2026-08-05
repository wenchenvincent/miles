import os

_printed_experimental_rollout_refactor = False


def enable_experimental_rollout_refactor() -> bool:
    result = bool(int(os.environ.get("MILES_EXPERIMENTAL_ROLLOUT_REFACTOR", "0")))

    global _printed_experimental_rollout_refactor
    if result and not _printed_experimental_rollout_refactor:
        print("MILES_EXPERIMENTAL_ROLLOUT_REFACTOR=1 is enabled (experimental feature)")
        _printed_experimental_rollout_refactor = True

    return result


def default_fp8_block_scaling_fp32_scales() -> str:
    """Default for NVTE_FP8_BLOCK_SCALING_FP32_SCALES, decided by hardware.

    On Blackwell (SM100+), TE emulates the blockwise FP8 recipe with MXFP8,
    which requires power-of-two scales, so FP32 scales must stay disabled.
    """
    import torch

    if not torch.cuda.is_available():
        return "1"
    major, _minor = torch.cuda.get_device_capability()
    return "0" if major >= 10 else "1"


def default_rocm_enable_mxfp8(fp8_recipe: str | None) -> str | None:
    """Default for NVTE_ROCM_ENABLE_MXFP8, or None when the flag should stay unset.

    ROCm TransformerEngine keeps MXFP8 behind this flag and raises
    "MXFP8 support is not enabled." at the first GEMM without it. Only CDNA4
    (gfx950) has the scaled-MFMA instructions the recipe needs, so the flag is
    set only there, and only when the MXFP8 recipe is actually selected.
    """
    import torch

    if fp8_recipe != "mxfp8":
        return None
    if not torch.version.hip or not torch.cuda.is_available():
        return None
    gfx_arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return "1" if gfx_arch == "gfx950" else None


_printed_experimental_ft_trainer = False


def enable_experimental_ft_trainer() -> bool:
    raw = os.environ.get("MILES_EXPERIMENTAL_FT_TRAINER", "0").lower()
    result = raw in ("1", "true", "on", "yes")

    global _printed_experimental_ft_trainer
    if result and not _printed_experimental_ft_trainer:
        print("MILES_EXPERIMENTAL_FT_TRAINER=1 is enabled (experimental feature)")
        _printed_experimental_ft_trainer = True

    return result
