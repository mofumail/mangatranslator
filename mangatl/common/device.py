import gc

import torch


def get_best_device() -> torch.device:
    """Return the optimal device based on platform and available hardware.

    Priority order: CUDA > XPU > MPS > CPU

    Returns:
        torch.device: The best available device for the current system.

    Examples:
        >>> device = get_best_device()
        >>> model.to(device)
    """
    # CUDA: NVIDIA and AMD (via ROCm)
    if torch.cuda.is_available():
        return torch.device("cuda")

    # XPU: Intel ARC GPUs
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")

    # MPS: Apple Silicon and Intel Macs with AMD GPUs
    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def get_best_dtype(device: torch.device | None = None) -> torch.dtype:
    """Return the optimal dtype for the given device.

    Args:
        device: The target device. If None, uses get_best_device().

    Returns:
        torch.dtype: The optimal dtype for the device.
            - CUDA: bfloat16 if supported, else float16
            - XPU: bfloat16 if supported, else float16
            - MPS: float16
            - CPU: float32

    Examples:
        >>> device = get_best_device()
        >>> dtype = get_best_dtype(device)
        >>> model.to(device, dtype=dtype)
    """
    if device is None:
        device = get_best_device()
    assert device is not None  # (without torch installed, the type checker can't tell)

    device_type = device.type

    if device_type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    if device_type == "xpu":
        # Intel XPU supports bfloat16 on most ARC GPUs
        try:
            if hasattr(torch.xpu, "is_bf16_supported") and torch.xpu.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16

    if device_type == "mps":
        return torch.float16

    return torch.float32


def empty_cache(device: torch.device | None = None) -> None:
    """Clear GPU memory cache in a platform-aware manner.

    Args:
        device: The device to clear cache for. If None, clears all available backends.

    Examples:
        >>> empty_cache()  # Clears cache for all available backends
        >>> empty_cache(torch.device("cuda"))  # Clears CUDA cache only
    """
    gc.collect()

    if device is not None:
        device_type = device.type
        if device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif device_type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
        elif device_type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def synchronize(device: torch.device | None = None) -> None:
    """Synchronize the given device or all available GPU backends.

    Useful for accurate timing measurements and ensuring operations complete.

    Args:
        device: The device to synchronize. If None, synchronizes all available backends.
    """
    if device is not None:
        device_type = device.type
        if device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif device_type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.synchronize()
        elif device_type == "mps" and torch.backends.mps.is_available():
            torch.mps.synchronize()
        return

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()

    if torch.backends.mps.is_available():
        torch.mps.synchronize()
