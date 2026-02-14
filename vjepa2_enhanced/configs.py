"""
Configuration Management for V-JEPA 2

Provides model zoo, config builders, masking analyzers, and comparison tools.
Pure Python implementation with zero external dependencies.
"""

from dataclasses import dataclass, replace
from typing import Dict, List, Tuple, Optional
from .analysis import ViTConfig, ViTParameterCounter, ViTFLOPsEstimator


class ModelZoo:
    """Predefined ViT model configurations from V-JEPA 2."""

    # Model configurations mapping
    _MODELS = {
        # Testing
        "vit_synthetic": ViTConfig(embed_dim=1, depth=1, num_heads=1, mlp_ratio=4.0),

        # Standard sizes
        "vit_tiny": ViTConfig(embed_dim=192, depth=12, num_heads=3),
        "vit_small": ViTConfig(embed_dim=384, depth=12, num_heads=6),
        "vit_base": ViTConfig(embed_dim=768, depth=12, num_heads=12),
        "vit_large": ViTConfig(embed_dim=1024, depth=24, num_heads=16),
        "vit_huge": ViTConfig(embed_dim=1280, depth=32, num_heads=16),

        # Giant models
        "vit_giant": ViTConfig(embed_dim=1408, depth=40, num_heads=16, mlp_ratio=48/11),
        "vit_giant_xformers": ViTConfig(embed_dim=1408, depth=40, num_heads=22, mlp_ratio=48/11),
        "vit_gigantic": ViTConfig(embed_dim=1664, depth=48, num_heads=16, mlp_ratio=64/13),
        "vit_gigantic_xformers": ViTConfig(embed_dim=1664, depth=48, num_heads=26, mlp_ratio=64/13),

        # RoPE variants
        "vit_large_rope": ViTConfig(embed_dim=1024, depth=24, num_heads=16, use_rope=True),
        "vit_huge_rope": ViTConfig(embed_dim=1280, depth=32, num_heads=16, use_rope=True),
        "vit_giant_rope": ViTConfig(embed_dim=1408, depth=40, num_heads=16, mlp_ratio=48/11, use_rope=True),
        "vit_giant_xformers_rope": ViTConfig(embed_dim=1408, depth=40, num_heads=22, mlp_ratio=48/11, use_rope=True),

        # V-JEPA 2 training presets
        "vjepa2_large": ViTConfig(embed_dim=1024, depth=24, num_heads=16, use_silu=True),
        "vjepa2_huge": ViTConfig(embed_dim=1280, depth=32, num_heads=16, use_silu=True),
    }

    @staticmethod
    def list_models() -> List[str]:
        """List all available model names."""
        return sorted(ModelZoo._MODELS.keys())

    @staticmethod
    def get(name: str) -> ViTConfig:
        """Get configuration by model name.

        Args:
            name: Model name (e.g., 'vit_base', 'vjepa2_large')

        Returns:
            ViTConfig instance

        Raises:
            ValueError: If model name not found
        """
        if name not in ModelZoo._MODELS:
            available = ", ".join(ModelZoo.list_models())
            raise ValueError(f"Model '{name}' not found. Available: {available}")
        return ModelZoo._MODELS[name]

    @staticmethod
    def get_video_config(name: str, num_frames: int = 16, tubelet_size: int = 2) -> ViTConfig:
        """Get video-ready configuration.

        Args:
            name: Base model name
            num_frames: Number of frames in video
            tubelet_size: Temporal patch size

        Returns:
            ViTConfig configured for video input
        """
        base = ModelZoo.get(name)
        return replace(base, num_frames=num_frames, tubelet_size=tubelet_size)


class VideoConfigBuilder:
    """Builder pattern for constructing video ViT configurations."""

    def __init__(self):
        self._img_size = (224, 224)
        self._patch_size = 16
        self._num_frames = 16
        self._tubelet_size = 2
        self._in_chans = 3
        self._embed_dim = 768
        self._depth = 12
        self._num_heads = 12
        self._mlp_ratio = 4.0
        self._use_silu = False
        self._wide_silu = True
        self._use_rope = False

    def set_resolution(self, h: int, w: int) -> 'VideoConfigBuilder':
        """Set image resolution.

        Args:
            h: Height in pixels
            w: Width in pixels
        """
        self._img_size = (h, w)
        return self

    def set_frames(self, n: int) -> 'VideoConfigBuilder':
        """Set number of frames.

        Args:
            n: Number of frames
        """
        self._num_frames = n
        return self

    def set_tubelet_size(self, t: int) -> 'VideoConfigBuilder':
        """Set temporal patch size.

        Args:
            t: Tubelet size (temporal patch dimension)
        """
        self._tubelet_size = t
        return self

    def set_model_size(self, name: str) -> 'VideoConfigBuilder':
        """Set model architecture from ModelZoo.

        Args:
            name: Model name from ModelZoo
        """
        config = ModelZoo.get(name)
        self._embed_dim = config.embed_dim
        self._depth = config.depth
        self._num_heads = config.num_heads
        self._mlp_ratio = config.mlp_ratio
        self._use_silu = config.use_silu
        self._wide_silu = config.wide_silu
        self._use_rope = config.use_rope
        return self

    def set_patch_size(self, p: int) -> 'VideoConfigBuilder':
        """Set spatial patch size.

        Args:
            p: Patch size (spatial dimension)
        """
        self._patch_size = p
        return self

    def enable_rope(self) -> 'VideoConfigBuilder':
        """Enable Rotary Position Embedding."""
        self._use_rope = True
        return self

    def enable_silu(self) -> 'VideoConfigBuilder':
        """Enable SiLU activation in MLP."""
        self._use_silu = True
        return self

    def estimate_tokens(self) -> int:
        """Estimate total token count before building.

        Returns:
            Number of tokens (patches) that will be generated
        """
        temporal = self._num_frames // self._tubelet_size
        spatial = (self._img_size[0] // self._patch_size) * (self._img_size[1] // self._patch_size)
        return temporal * spatial

    def build(self) -> ViTConfig:
        """Build and validate the configuration.

        Returns:
            Validated ViTConfig instance

        Raises:
            ValueError: If configuration is invalid
        """
        # Validate divisibility constraints
        if self._num_frames % self._tubelet_size != 0:
            raise ValueError(
                f"num_frames ({self._num_frames}) must be divisible by tubelet_size ({self._tubelet_size})"
            )

        if self._img_size[0] % self._patch_size != 0:
            raise ValueError(
                f"Image height ({self._img_size[0]}) must be divisible by patch_size ({self._patch_size})"
            )

        if self._img_size[1] % self._patch_size != 0:
            raise ValueError(
                f"Image width ({self._img_size[1]}) must be divisible by patch_size ({self._patch_size})"
            )

        return ViTConfig(
            img_size=self._img_size,
            patch_size=self._patch_size,
            num_frames=self._num_frames,
            tubelet_size=self._tubelet_size,
            in_chans=self._in_chans,
            embed_dim=self._embed_dim,
            depth=self._depth,
            num_heads=self._num_heads,
            mlp_ratio=self._mlp_ratio,
            use_silu=self._use_silu,
            wide_silu=self._wide_silu,
            use_rope=self._use_rope,
        )


class MaskingConfigAnalyzer:
    """Analyze masking strategies for V-JEPA 2 self-supervised training."""

    @staticmethod
    def analyze_random_masking(config: ViTConfig, mask_ratio: float) -> Dict:
        """Analyze random masking strategy.

        Args:
            config: ViT configuration
            mask_ratio: Fraction of tokens to mask (0.0 to 1.0)

        Returns:
            Dictionary with masking statistics
        """
        total_tokens = config.num_patches
        masked_tokens = int(total_tokens * mask_ratio)
        visible_tokens = total_tokens - masked_tokens

        # Compute savings from masking
        flops_estimator = ViTFLOPsEstimator(config)
        full_flops = flops_estimator.estimate_forward_flops(batch_size=1, mask_ratio=0.0)["total"]
        masked_flops = flops_estimator.estimate_forward_flops(batch_size=1, mask_ratio=mask_ratio)["total"]
        compute_savings = 1.0 - (masked_flops / full_flops) if full_flops > 0 else 0.0

        return {
            "strategy": "random",
            "total_tokens": total_tokens,
            "visible_tokens": visible_tokens,
            "masked_tokens": masked_tokens,
            "mask_ratio": mask_ratio,
            "compute_savings": compute_savings,
        }

    @staticmethod
    def analyze_block_masking(config: ViTConfig, block_size: Tuple[int, int], num_blocks: int) -> Dict:
        """Analyze block masking strategy.

        Args:
            config: ViT configuration
            block_size: (height, width) of each masked block in patches
            num_blocks: Number of blocks to mask

        Returns:
            Dictionary with masking statistics
        """
        total_tokens = config.num_patches
        tokens_per_block = block_size[0] * block_size[1] * config.temporal_patches
        masked_tokens = tokens_per_block * num_blocks
        visible_tokens = max(0, total_tokens - masked_tokens)
        mask_ratio = masked_tokens / total_tokens if total_tokens > 0 else 0.0

        # Compute savings
        flops_estimator = ViTFLOPsEstimator(config)
        full_flops = flops_estimator.estimate_forward_flops(batch_size=1, mask_ratio=0.0)["total"]
        masked_flops = flops_estimator.estimate_forward_flops(batch_size=1, mask_ratio=mask_ratio)["total"]
        compute_savings = 1.0 - (masked_flops / full_flops) if full_flops > 0 else 0.0

        return {
            "strategy": "block",
            "total_tokens": total_tokens,
            "visible_tokens": visible_tokens,
            "masked_tokens": masked_tokens,
            "mask_ratio": mask_ratio,
            "block_size": block_size,
            "num_blocks": num_blocks,
            "tokens_per_block": tokens_per_block,
            "compute_savings": compute_savings,
        }

    @staticmethod
    def analyze_tube_masking(config: ViTConfig, mask_ratio: float) -> Dict:
        """Analyze temporal tube masking strategy.

        Masks the same spatial location across all temporal frames.

        Args:
            config: ViT configuration
            mask_ratio: Fraction of spatial locations to mask

        Returns:
            Dictionary with masking statistics
        """
        total_tokens = config.num_patches
        spatial_tokens = config.spatial_patches[0] * config.spatial_patches[1]
        temporal_depth = config.temporal_patches

        # Mask entire tubes (all frames at spatial location)
        masked_spatial = int(spatial_tokens * mask_ratio)
        masked_tokens = masked_spatial * temporal_depth
        visible_tokens = total_tokens - masked_tokens
        actual_mask_ratio = masked_tokens / total_tokens if total_tokens > 0 else 0.0

        # Compute savings
        flops_estimator = ViTFLOPsEstimator(config)
        full_flops = flops_estimator.estimate_forward_flops(batch_size=1, mask_ratio=0.0)["total"]
        masked_flops = flops_estimator.estimate_forward_flops(batch_size=1, mask_ratio=actual_mask_ratio)["total"]
        compute_savings = 1.0 - (masked_flops / full_flops) if full_flops > 0 else 0.0

        return {
            "strategy": "tube",
            "total_tokens": total_tokens,
            "visible_tokens": visible_tokens,
            "masked_tokens": masked_tokens,
            "mask_ratio": actual_mask_ratio,
            "spatial_tokens": spatial_tokens,
            "temporal_depth": temporal_depth,
            "masked_spatial": masked_spatial,
            "compute_savings": compute_savings,
        }

    @staticmethod
    def compare_strategies(config: ViTConfig, mask_ratio: float = 0.75) -> List[Dict]:
        """Compare different masking strategies.

        Args:
            config: ViT configuration
            mask_ratio: Target mask ratio for comparison

        Returns:
            List of strategy analysis results
        """
        results = []

        # Random masking
        results.append(MaskingConfigAnalyzer.analyze_random_masking(config, mask_ratio))

        # Block masking (4x4 blocks)
        spatial_patches = config.spatial_patches
        block_size = (4, 4)
        total_tokens = config.num_patches
        target_masked = int(total_tokens * mask_ratio)
        tokens_per_block = block_size[0] * block_size[1] * config.temporal_patches
        num_blocks = max(1, target_masked // tokens_per_block) if tokens_per_block > 0 else 1
        results.append(MaskingConfigAnalyzer.analyze_block_masking(config, block_size, num_blocks))

        # Tube masking
        if config.is_video:
            results.append(MaskingConfigAnalyzer.analyze_tube_masking(config, mask_ratio))

        return results


class ConfigComparator:
    """Compare multiple ViT configurations side by side."""

    @staticmethod
    def compare(configs: Dict[str, ViTConfig]) -> Dict:
        """Compare multiple configurations.

        Args:
            configs: Dictionary mapping names to ViTConfig instances

        Returns:
            Dictionary with comparison data for each config
        """
        results = {}

        for name, config in configs.items():
            counter = ViTParameterCounter(config)
            flops_estimator = ViTFLOPsEstimator(config)

            params_dict = counter.count_total()
            flops_dict = flops_estimator.estimate_forward_flops(batch_size=1)

            results[name] = {
                "config": config,
                "params": params_dict["total"],
                "params_formatted": counter.format_params(params_dict["total"]),
                "tokens": config.num_patches,
                "flops": flops_dict["total"],
                "flops_per_token": flops_dict["total"] / config.num_patches if config.num_patches > 0 else 0,
                "depth": config.depth,
                "embed_dim": config.embed_dim,
                "num_heads": config.num_heads,
                "mlp_ratio": config.mlp_ratio,
            }

        return results

    @staticmethod
    def scaling_report(base: str, target: str) -> Dict:
        """Analyze how two configs scale relative to each other.

        Args:
            base: Base model name
            target: Target model name

        Returns:
            Dictionary with scaling metrics
        """
        base_config = ModelZoo.get(base)
        target_config = ModelZoo.get(target)

        base_counter = ViTParameterCounter(base_config)
        target_counter = ViTParameterCounter(target_config)

        base_params = base_counter.count_total()["total"]
        target_params = target_counter.count_total()["total"]

        base_flops_estimator = ViTFLOPsEstimator(base_config)
        target_flops_estimator = ViTFLOPsEstimator(target_config)

        base_flops = base_flops_estimator.estimate_forward_flops(batch_size=1)["total"]
        target_flops = target_flops_estimator.estimate_forward_flops(batch_size=1)["total"]

        return {
            "base_model": base,
            "target_model": target,
            "base_params": base_params,
            "target_params": target_params,
            "param_ratio": target_params / base_params if base_params > 0 else 0,
            "base_flops": base_flops,
            "target_flops": target_flops,
            "flops_ratio": target_flops / base_flops if base_flops > 0 else 0,
            "base_depth": base_config.depth,
            "target_depth": target_config.depth,
            "depth_ratio": target_config.depth / base_config.depth if base_config.depth > 0 else 0,
            "base_embed_dim": base_config.embed_dim,
            "target_embed_dim": target_config.embed_dim,
            "width_ratio": target_config.embed_dim / base_config.embed_dim if base_config.embed_dim > 0 else 0,
        }

    @staticmethod
    def find_closest(target_params: int) -> str:
        """Find the model with closest parameter count.

        Args:
            target_params: Target parameter count

        Returns:
            Name of the closest model
        """
        models = ModelZoo.list_models()
        best_model = None
        best_diff = float('inf')

        for model_name in models:
            config = ModelZoo.get(model_name)
            counter = ViTParameterCounter(config)
            params = counter.count_total()["total"]

            diff = abs(params - target_params)
            if diff < best_diff:
                best_diff = diff
                best_model = model_name

        return best_model if best_model else ""
