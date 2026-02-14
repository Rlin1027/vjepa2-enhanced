"""
ViT Architecture Analysis for V-JEPA 2

Pure Python implementation for analyzing Vision Transformer architectures.
No external dependencies except standard library.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


@dataclass
class ViTConfig:
    """Vision Transformer configuration."""

    img_size: Tuple[int, int] = (224, 224)
    patch_size: int = 16
    num_frames: int = 1
    tubelet_size: int = 2
    in_chans: int = 3
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    use_silu: bool = False
    wide_silu: bool = True
    use_rope: bool = False

    @property
    def num_patches(self) -> int:
        """Total number of patches/tokens."""
        temporal = self.num_frames // self.tubelet_size if self.is_video else 1
        spatial = (self.img_size[0] // self.patch_size) * (self.img_size[1] // self.patch_size)
        return temporal * spatial

    @property
    def is_video(self) -> bool:
        """Whether this is a video model."""
        return self.num_frames > 1

    @property
    def head_dim(self) -> int:
        """Dimension per attention head."""
        return self.embed_dim // self.num_heads

    @property
    def mlp_dim(self) -> int:
        """MLP hidden dimension."""
        return int(self.embed_dim * self.mlp_ratio)

    @property
    def spatial_patches(self) -> Tuple[int, int]:
        """Spatial patch grid dimensions."""
        return (self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size)

    @property
    def temporal_patches(self) -> int:
        """Number of temporal patches."""
        return self.num_frames // self.tubelet_size if self.is_video else 1


class ViTParameterCounter:
    """Count parameters in Vision Transformer components."""

    def __init__(self, config: ViTConfig):
        self.config = config

    def count_patch_embed(self) -> int:
        """Count parameters in patch embedding layer."""
        if self.config.is_video:
            # Conv3d: in_chans * embed_dim * patch_size^2 * tubelet_size
            kernel_params = (self.config.in_chans * self.config.embed_dim *
                           self.config.patch_size ** 2 * self.config.tubelet_size)
        else:
            # Conv2d: in_chans * embed_dim * patch_size^2
            kernel_params = (self.config.in_chans * self.config.embed_dim *
                           self.config.patch_size ** 2)

        bias_params = self.config.embed_dim
        return kernel_params + bias_params

    def count_attention_per_block(self) -> Dict[str, int]:
        """Count parameters in one attention block."""
        embed_dim = self.config.embed_dim

        # QKV projection: 3 separate linear layers
        qkv_params = 3 * (embed_dim * embed_dim + embed_dim)

        # Output projection
        proj_params = embed_dim * embed_dim + embed_dim

        return {
            "qkv": qkv_params,
            "proj": proj_params,
            "total": qkv_params + proj_params
        }

    def count_mlp_per_block(self) -> Dict[str, int]:
        """Count parameters in one MLP block."""
        embed_dim = self.config.embed_dim
        mlp_dim = self.config.mlp_dim

        # First linear layer
        fc1_params = embed_dim * mlp_dim + mlp_dim

        # Second linear layer
        fc2_params = mlp_dim * embed_dim + embed_dim

        return {
            "fc1": fc1_params,
            "fc2": fc2_params,
            "total": fc1_params + fc2_params
        }

    def count_norm_per_block(self) -> Dict[str, int]:
        """Count parameters in LayerNorm layers per block."""
        embed_dim = self.config.embed_dim

        # Each LayerNorm has scale and bias
        norm1_params = 2 * embed_dim
        norm2_params = 2 * embed_dim

        return {
            "norm1": norm1_params,
            "norm2": norm2_params,
            "total": norm1_params + norm2_params
        }

    def count_pos_embed(self) -> int:
        """Count parameters in positional embedding."""
        if self.config.use_rope:
            return 0
        return self.config.num_patches * self.config.embed_dim

    def count_final_norm(self) -> int:
        """Count parameters in final LayerNorm."""
        return 2 * self.config.embed_dim

    def count_total(self) -> Dict[str, int]:
        """Count all parameters in the model."""
        # Patch embedding
        patch_embed = self.count_patch_embed()

        # Positional embedding
        pos_embed = self.count_pos_embed()

        # Per-block components
        attn_dict = self.count_attention_per_block()
        mlp_dict = self.count_mlp_per_block()
        norm_dict = self.count_norm_per_block()

        per_block = attn_dict["total"] + mlp_dict["total"] + norm_dict["total"]
        all_blocks = per_block * self.config.depth

        # Final norm
        final_norm = self.count_final_norm()

        total = patch_embed + pos_embed + all_blocks + final_norm

        return {
            "patch_embed": patch_embed,
            "pos_embed": pos_embed,
            "attention_per_block": attn_dict["total"],
            "mlp_per_block": mlp_dict["total"],
            "norm_per_block": norm_dict["total"],
            "per_block_total": per_block,
            "all_blocks": all_blocks,
            "final_norm": final_norm,
            "total": total
        }

    def format_params(self, n: int) -> str:
        """Format parameter count in human-readable form."""
        if n >= 1_000_000_000:
            return f"{n / 1_000_000_000:.1f}B"
        elif n >= 1_000_000:
            return f"{n / 1_000_000:.1f}M"
        elif n >= 1_000:
            return f"{n / 1_000:.1f}K"
        else:
            return str(n)


class ViTFLOPsEstimator:
    """Estimate FLOPs for Vision Transformer operations."""

    def __init__(self, config: ViTConfig):
        self.config = config

    def estimate_attention_flops(self, num_tokens: Optional[int] = None) -> Dict[str, int]:
        """Estimate FLOPs for one attention block."""
        if num_tokens is None:
            num_tokens = self.config.num_patches

        embed_dim = self.config.embed_dim
        num_heads = self.config.num_heads
        head_dim = self.config.head_dim

        # QKV projection: 3 matrix multiplications
        # Each is: 2 * num_tokens * embed_dim * embed_dim
        qkv_flops = 3 * 2 * num_tokens * embed_dim * embed_dim

        # Attention matrix computation
        # Q @ K^T: 2 * num_heads * num_tokens * num_tokens * head_dim
        # Attn @ V: 2 * num_heads * num_tokens * num_tokens * head_dim
        attn_matrix_flops = 2 * 2 * num_heads * num_tokens * num_tokens * head_dim

        # Output projection: 2 * num_tokens * embed_dim * embed_dim
        proj_flops = 2 * num_tokens * embed_dim * embed_dim

        total = qkv_flops + attn_matrix_flops + proj_flops

        return {
            "qkv_flops": qkv_flops,
            "attn_matrix_flops": attn_matrix_flops,
            "proj_flops": proj_flops,
            "total": total
        }

    def estimate_mlp_flops(self, num_tokens: Optional[int] = None) -> Dict[str, int]:
        """Estimate FLOPs for one MLP block."""
        if num_tokens is None:
            num_tokens = self.config.num_patches

        embed_dim = self.config.embed_dim
        mlp_dim = self.config.mlp_dim

        # fc1: 2 * num_tokens * embed_dim * mlp_dim
        fc1_flops = 2 * num_tokens * embed_dim * mlp_dim

        # fc2: 2 * num_tokens * mlp_dim * embed_dim
        fc2_flops = 2 * num_tokens * mlp_dim * embed_dim

        total = fc1_flops + fc2_flops

        return {
            "fc1_flops": fc1_flops,
            "fc2_flops": fc2_flops,
            "total": total
        }

    def estimate_forward_flops(self, batch_size: int = 1, mask_ratio: float = 0.0) -> Dict[str, int]:
        """Estimate total forward pass FLOPs."""
        # Account for masking
        effective_tokens = int(self.config.num_patches * (1 - mask_ratio))

        # Attention FLOPs per block
        attn_dict = self.estimate_attention_flops(effective_tokens)
        attn_per_block = attn_dict["total"]

        # MLP FLOPs per block
        mlp_dict = self.estimate_mlp_flops(effective_tokens)
        mlp_per_block = mlp_dict["total"]

        # Per block total
        per_block = attn_per_block + mlp_per_block

        # All blocks
        all_blocks = per_block * self.config.depth

        # Total (multiply by batch size)
        total = all_blocks * batch_size

        return {
            "attn_per_block": attn_per_block,
            "mlp_per_block": mlp_per_block,
            "per_block_total": per_block,
            "all_blocks": all_blocks,
            "batch_size": batch_size,
            "effective_tokens": effective_tokens,
            "total": total
        }

    def estimate_step_flops(self, batch_size: int = 1) -> Dict[str, int]:
        """Estimate FLOPs for one training step (forward + backward)."""
        forward_dict = self.estimate_forward_flops(batch_size)
        forward_flops = forward_dict["total"]

        # Backward pass is approximately 2x forward pass
        backward_flops = 2 * forward_flops

        total = forward_flops + backward_flops

        return {
            "forward_flops": forward_flops,
            "backward_flops": backward_flops,
            "total": total
        }


class TokenAnalyzer:
    """Analyze token statistics and masking behavior."""

    def __init__(self, config: ViTConfig):
        self.config = config

    def compute_token_stats(self) -> Dict:
        """Compute basic token statistics."""
        h_patches, w_patches = self.config.spatial_patches
        temporal_patches = self.config.temporal_patches
        total_patches = self.config.num_patches

        # Tokens per frame (for video models)
        tokens_per_frame = h_patches * w_patches

        # Input pixels
        input_pixels = (self.config.num_frames *
                       self.config.img_size[0] *
                       self.config.img_size[1])

        # Compression ratio
        compression_ratio = input_pixels / total_patches if total_patches > 0 else 0

        return {
            "total_patches": total_patches,
            "spatial_patches": (h_patches, w_patches),
            "temporal_patches": temporal_patches,
            "tokens_per_frame": tokens_per_frame,
            "compression_ratio": compression_ratio
        }

    def analyze_masking(self, mask_ratio: float = 0.75) -> Dict:
        """Analyze masking statistics for JEPA training."""
        total_tokens = self.config.num_patches
        visible_tokens = int(total_tokens * (1 - mask_ratio))
        masked_tokens = total_tokens - visible_tokens
        visible_ratio = visible_tokens / total_tokens if total_tokens > 0 else 0

        # FLOPs savings from masking
        # Attention is quadratic in tokens, so masking saves significantly
        flops_savings_ratio = 1 - (visible_tokens / total_tokens) ** 2 if total_tokens > 0 else 0

        return {
            "total_tokens": total_tokens,
            "visible_tokens": visible_tokens,
            "masked_tokens": masked_tokens,
            "visible_ratio": visible_ratio,
            "flops_savings_ratio": flops_savings_ratio
        }

    def analyze_resolution_scaling(self, resolutions: Optional[List[Tuple[int, int]]] = None) -> List[Dict]:
        """Analyze how token count scales with resolution."""
        if resolutions is None:
            resolutions = [(112, 112), (224, 224), (336, 336), (448, 448)]

        results = []
        base_config = self.config
        base_patches = base_config.num_patches

        for res in resolutions:
            # Create temporary config with new resolution
            h_patches = res[0] // base_config.patch_size
            w_patches = res[1] // base_config.patch_size
            temporal = base_config.temporal_patches
            num_patches = temporal * h_patches * w_patches

            # Attention cost scales quadratically
            attention_cost_ratio = (num_patches / base_patches) ** 2 if base_patches > 0 else 0

            results.append({
                "resolution": res,
                "num_patches": num_patches,
                "attention_cost_ratio": attention_cost_ratio
            })

        return results

    def analyze_temporal_scaling(self, frame_counts: Optional[List[int]] = None) -> List[Dict]:
        """Analyze how token count scales with frame count."""
        if frame_counts is None:
            frame_counts = [4, 8, 16, 32, 64]

        results = []
        base_config = self.config
        spatial_patches = base_config.spatial_patches[0] * base_config.spatial_patches[1]

        for frames in frame_counts:
            temporal = frames // base_config.tubelet_size
            num_patches = temporal * spatial_patches

            # Attention cost scales quadratically
            base_patches = base_config.num_patches
            attention_cost_ratio = (num_patches / base_patches) ** 2 if base_patches > 0 else 0

            results.append({
                "num_frames": frames,
                "temporal_patches": temporal,
                "num_patches": num_patches,
                "attention_cost_ratio": attention_cost_ratio
            })

        return results


class ArchitectureComparator:
    """Compare multiple ViT architectures."""

    def __init__(self):
        self.configs: Dict[str, ViTConfig] = {}

    def register(self, name: str, config: ViTConfig):
        """Register a configuration for comparison."""
        self.configs[name] = config

    def compare(self) -> Dict[str, Dict]:
        """Compare all registered configurations."""
        results = {}

        for name, config in self.configs.items():
            counter = ViTParameterCounter(config)
            flops_estimator = ViTFLOPsEstimator(config)
            token_analyzer = TokenAnalyzer(config)

            params = counter.count_total()
            flops = flops_estimator.estimate_forward_flops(batch_size=1)
            tokens = token_analyzer.compute_token_stats()

            results[name] = {
                "config": config,
                "params": params,
                "flops": flops,
                "tokens": tokens,
                "params_formatted": counter.format_params(params["total"])
            }

        return results

    def generate_report(self) -> str:
        """Generate ASCII table comparison report."""
        if not self.configs:
            return "No configurations registered."

        results = self.compare()

        # Header
        lines = []
        lines.append("=" * 120)
        lines.append("Vision Transformer Architecture Comparison")
        lines.append("=" * 120)

        # Column headers
        header = f"{'Model':<20} {'Params':<12} {'Depth':<6} {'Embed':<6} {'Heads':<6} {'Patches':<10} {'FLOPs/Token':<15}"
        lines.append(header)
        lines.append("-" * 120)

        # Data rows
        for name, data in results.items():
            config = data["config"]
            params_fmt = data["params_formatted"]
            depth = config.depth
            embed = config.embed_dim
            heads = config.num_heads
            patches = data["tokens"]["total_patches"]

            # FLOPs per token
            total_flops = data["flops"]["total"]
            effective_tokens = data["flops"]["effective_tokens"]
            flops_per_token = total_flops / effective_tokens if effective_tokens > 0 else 0
            flops_fmt = f"{flops_per_token / 1e9:.2f}G" if flops_per_token >= 1e9 else f"{flops_per_token / 1e6:.2f}M"

            row = f"{name:<20} {params_fmt:<12} {depth:<6} {embed:<6} {heads:<6} {patches:<10} {flops_fmt:<15}"
            lines.append(row)

        lines.append("=" * 120)

        return "\n".join(lines)
