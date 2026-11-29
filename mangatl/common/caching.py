import hashlib
import pickle
import threading
from typing import Any

import numpy as np
from PIL import Image

from mangatl.common.log import log_message


class UnifiedCache:
    """Unified cache for various MangaTranslator operations."""

    def __init__(self):
        """Initialize the unified cache."""
        from mangatl.typeset.fonts import LRUCache

        self._lock = threading.Lock()
        self._yolo_cache = LRUCache(max_size=1)  # results hold GPU masks (~100 MB on a big page)
        self._manga_ocr_cache = LRUCache(max_size=20)
        self._upscale_cache = LRUCache(max_size=20)
        self._inpaint_cache = LRUCache(max_size=20)

    def _hash_image(self, image: Image.Image) -> str:
        """Compute strict SHA256 hash of PIL Image pixel data.

        Args:
            image: PIL Image to hash

        Returns:
            str: Hash string (16 chars)
        """
        if image.mode == "RGBA":
            rgb_image = Image.new("RGB", image.size, (255, 255, 255))
            rgb_image.paste(image, mask=image.split()[-1])
            data_image = rgb_image
        elif image.mode == "L":
            data_image = image
        else:
            data_image = image

        metadata = f"{data_image.mode}_{data_image.size[0]}_{data_image.size[1]}".encode()
        digest = hashlib.sha256(metadata)
        digest.update(data_image.tobytes())
        return digest.hexdigest()[:16]

    def _hash_numpy(self, array: np.ndarray) -> str:
        """Compute strict SHA256 hash of numpy array contents.

        Args:
            array: Numpy array to hash

        Returns:
            str: Hash string (16 chars)
        """
        if array.size == 0:
            return hashlib.sha256(b"empty_array").hexdigest()[:16]

        metadata = f"{array.shape}_{array.dtype}".encode()
        combined_data = metadata + array.tobytes()
        return hashlib.sha256(combined_data).hexdigest()[:16]

    def _hash_dict(self, data: dict) -> str:
        """Compute hash of dictionary.

        Args:
            data: Dictionary to hash

        Returns:
            str: Hash string (16 chars)
        """
        data_bytes = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
        return hashlib.sha256(data_bytes).hexdigest()[:16]

    def get_yolo_cache_key(self, image: Image.Image, model_path: str, confidence: float) -> str:
        """Compute cache key for YOLO detection.

        Args:
            image: Input image
            model_path: Path to YOLO model
            confidence: Confidence threshold

        Returns:
            str: Cache key
        """
        image_hash = self._hash_image(image)
        model_hash = hashlib.sha256(model_path.encode()).hexdigest()[:16]
        key_string = f"yolo_{image_hash}_{model_hash}_conf{confidence:.3f}"
        return hashlib.sha256(key_string.encode()).hexdigest()

    def get_yolo_detection(self, cache_key: str) -> Any | None:
        """Get cached YOLO detection result.

        Args:
            cache_key: Cache key

        Returns:
            Cached YOLO results or None if not found
        """
        with self._lock:
            return self._yolo_cache.get(cache_key)

    def set_yolo_detection(self, cache_key: str, results: Any, verbose: bool = False) -> None:
        """Cache YOLO detection result.

        Args:
            cache_key: Cache key
            results: YOLO detection results to cache
            verbose: Whether to print verbose logging
        """
        with self._lock:
            self._yolo_cache.put(cache_key, results)
        log_message(
            f"  - Cached YOLO detection (cache size: {len(self._yolo_cache.cache)})",
            verbose=verbose,
        )

    def get_manga_ocr_cache_key(
        self, images_b64: list[str], total_elements: int, prefix: str = "mocr_"
    ) -> str | None:
        """Compute cache key for local OCR results (manga-ocr or paddleocr-vl-1.6).

        Args:
            images_b64: List of base64-encoded cropped images.
            total_elements: Expected number of OCR outputs.
            prefix: Key prefix to distinguish between OCR models (default "mocr_" for manga-ocr;
                    use "pocr16_" for paddleocr-vl-1.6 to avoid cross-model cache collisions).

        Returns:
            str: Cache key (always deterministic)
        """
        images_hash = hashlib.sha256("".join(images_b64).encode()).hexdigest()[:16]
        key_string = f"{prefix}{images_hash}_n{total_elements}"
        return hashlib.sha256(key_string.encode()).hexdigest()

    def get_manga_ocr_result(self, cache_key: str | None) -> list | None:
        """Get cached manga-ocr results."""
        if cache_key is None:
            return None
        with self._lock:
            return self._manga_ocr_cache.get(cache_key)

    def set_manga_ocr_result(self, cache_key: str | None, results: list, verbose: bool = False) -> None:
        """Cache manga-ocr results (including failure markers)."""
        if cache_key is None:
            return
        with self._lock:
            self._manga_ocr_cache.put(cache_key, results)
        log_message(
            f"  - Cached manga-ocr result (cache size: {len(self._manga_ocr_cache.cache)})",
            verbose=verbose,
        )

    def get_upscale_cache_key(self, image: Image.Image, factor: float, model_type: str = "model") -> str:
        """Compute cache key for image upscaling.

        Args:
            image: Input image
            factor: Upscaling factor
            model_type: Model type identifier ("model" or "model_lite")

        Returns:
            str: Cache key
        """
        image_hash = self._hash_image(image)
        key_string = f"upscale_{image_hash}_factor{factor:.3f}_model{model_type}"
        return hashlib.sha256(key_string.encode()).hexdigest()

    def get_upscale_dimension_cache_key(
        self, image: Image.Image, target: int, mode: str, model_type: str = "model"
    ) -> str:
        """Compute cache key for image upscaling to dimension.

        Args:
            image: Input image
            target: Target dimension
            mode: Upscaling mode ('max' or 'min')
            model_type: Model type identifier ("model" or "model_lite")

        Returns:
            str: Cache key
        """
        image_hash = self._hash_image(image)
        key_string = f"upscale_dim_{image_hash}_target{target}_mode{mode}_model{model_type}"
        return hashlib.sha256(key_string.encode()).hexdigest()

    def get_bubble_processing_cache_key(
        self, image: Image.Image, target: int, mode: str, model_type: str = "model"
    ) -> str:
        """Compute cache key for complete bubble processing (upscale + color match).

        Args:
            image: Input image
            target: Target dimension
            mode: Upscaling mode ('max' or 'min')
            model_type: Model type identifier ("model" or "model_lite")

        Returns:
            str: Cache key
        """
        image_hash = self._hash_image(image)
        key_string = f"bubble_proc_{image_hash}_target{target}_mode{mode}_model{model_type}"
        return hashlib.sha256(key_string.encode()).hexdigest()

    def get_upscaled_image(self, cache_key: str) -> Image.Image | None:
        """Get cached upscaled image.

        Args:
            cache_key: Cache key

        Returns:
            Cached upscaled image or None if not found
        """
        with self._lock:
            return self._upscale_cache.get(cache_key)

    def set_upscaled_image(self, cache_key: str, image: Image.Image, verbose: bool = False) -> None:
        """Cache upscaled image.

        Args:
            cache_key: Cache key
            image: Upscaled image to cache
            verbose: Whether to print verbose logging
        """
        with self._lock:
            self._upscale_cache.put(cache_key, image)
        log_message(
            f"  - Cached upscaled image (cache size: {len(self._upscale_cache.cache)})",
            verbose=verbose,
        )

    def get_inpaint_cache_key(
        self,
        image: Image.Image,
        mask: np.ndarray,
        seed: int,
        num_inference_steps: int,
        residual_diff_threshold: float,
        guidance_scale: float,
        prompt: str,
        ocr_params: dict | None = None,
    ) -> str:
        """Compute cache key for an inpainting result.

        Args:
            image: Input image
            mask: Mask array
            seed: Random seed
            num_inference_steps: Number of inference steps
            residual_diff_threshold: Residual diff threshold
            guidance_scale: Guidance scale
            prompt: Inpainting prompt
            ocr_params: Optional OCR parameters dict (e.g., {'min_size': 200})

        Returns:
            str: Cache key
        """
        image_hash = self._hash_image(image)
        mask_hash = self._hash_numpy(mask)

        ocr_params_str = ""
        if ocr_params:
            ocr_params_str = "_" + "_".join(f"{k}{v}" for k, v in sorted(ocr_params.items()))

        key_string = (
            f"inpaint_{image_hash}_{mask_hash}_"
            f"seed{seed}_steps{num_inference_steps}_"
            f"thresh{residual_diff_threshold:.3f}_"
            f"guide{guidance_scale:.2f}_"
            f"{prompt}{ocr_params_str}"
        )
        return hashlib.sha256(key_string.encode()).hexdigest()

    def should_use_inpaint_cache(self, seed: int) -> bool:
        """Determine if inpainting caching should be used.

        Args:
            seed: Random seed value

        Returns:
            bool: True if caching is enabled (seed != -1)
        """
        return seed != -1

    def get_inpainted_image(self, cache_key: str) -> Image.Image | None:
        """Get cached inpainted image.

        Args:
            cache_key: Cache key

        Returns:
            Cached inpainted image or None if not found
        """
        with self._lock:
            return self._inpaint_cache.get(cache_key)

    def set_inpainted_image(self, cache_key: str, image: Image.Image, verbose: bool = False) -> None:
        """Cache inpainted image.

        Args:
            cache_key: Cache key
            image: Inpainted image to cache
            verbose: Whether to print verbose logging
        """
        with self._lock:
            self._inpaint_cache.put(cache_key, image)
        log_message(
            f"  - Cached inpainted image (cache size: {len(self._inpaint_cache.cache)})",
            verbose=verbose,
        )

    def clear_yolo_cache(self, verbose: bool = False) -> None:
        """Clear YOLO detection cache."""
        with self._lock:
            self._yolo_cache.cache.clear()
        log_message("YOLO cache cleared", verbose=verbose)

    def clear_manga_ocr_cache(self, verbose: bool = False) -> None:
        """Clear manga-ocr cache."""
        with self._lock:
            self._manga_ocr_cache.cache.clear()
        log_message("manga-ocr cache cleared", verbose=verbose)

    def clear_upscale_cache(self, verbose: bool = False) -> None:
        """Clear upscaling cache."""
        with self._lock:
            self._upscale_cache.cache.clear()
        log_message("Upscale cache cleared", verbose=verbose)

    def clear_inpaint_cache(self, verbose: bool = False) -> None:
        """Clear inpainting cache."""
        with self._lock:
            self._inpaint_cache.cache.clear()
        log_message("Inpaint cache cleared", verbose=verbose)

    def clear_all(self) -> None:
        """Clear all caches."""
        with self._lock:
            self._yolo_cache.cache.clear()
            self._manga_ocr_cache.cache.clear()
            self._upscale_cache.cache.clear()
            self._inpaint_cache.cache.clear()
        log_message("All caches cleared", always_print=True)

    def get_cache_stats(self) -> dict:
        """Get statistics about cache sizes.

        Returns:
            dict: Cache statistics
        """
        with self._lock:
            return {
                "yolo": len(self._yolo_cache.cache),
                "manga_ocr": len(self._manga_ocr_cache.cache),
                "upscale": len(self._upscale_cache.cache),
                "inpaint": len(self._inpaint_cache.cache),
            }


_global_cache = None
_global_cache_lock = threading.Lock()


def get_cache() -> UnifiedCache:
    """Get the global cache instance (thread-safe).

    Returns:
        UnifiedCache: The global cache instance
    """
    global _global_cache
    if _global_cache is None:
        with _global_cache_lock:
            if _global_cache is None:
                _global_cache = UnifiedCache()
    return _global_cache
