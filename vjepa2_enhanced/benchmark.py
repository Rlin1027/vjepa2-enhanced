"""
Benchmark and Performance Analysis for V-JEPA 2

Pure Python implementation for estimating memory, throughput, costs, and scaling.
No external dependencies except standard library.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from .analysis import ViTConfig


class MemoryEstimator:
    """Estimate GPU memory requirements for ViT models."""

    def __init__(self):
        pass

    def estimate_model_memory(self, config: ViTConfig, dtype_bytes: int = 4) -> Dict:
        """Estimate model parameter memory."""
        embed_dim = config.embed_dim
        mlp_dim = config.mlp_dim
        depth = config.depth
        num_patches = config.num_patches

        # Patch embedding
        if config.num_frames > 1:
            # Conv3d
            patch_embed = (config.in_chans * embed_dim *
                          config.patch_size ** 2 * config.tubelet_size + embed_dim)
        else:
            # Conv2d
            patch_embed = (config.in_chans * embed_dim *
                          config.patch_size ** 2 + embed_dim)

        # Positional embedding
        pos_embed = 0 if config.use_rope else num_patches * embed_dim

        # Attention per block: QKV (3 linear) + projection
        attn_per_block = 3 * (embed_dim * embed_dim + embed_dim) + (embed_dim * embed_dim + embed_dim)

        # MLP per block: fc1 + fc2
        mlp_per_block = (embed_dim * mlp_dim + mlp_dim) + (mlp_dim * embed_dim + embed_dim)

        # LayerNorm per block: 2 norms, each with scale + bias
        norm_per_block = 2 * 2 * embed_dim

        # Total per block
        per_block = attn_per_block + mlp_per_block + norm_per_block

        # All blocks
        all_blocks = per_block * depth

        # Final norm
        final_norm = 2 * embed_dim

        # Total parameters
        total_params = patch_embed + pos_embed + all_blocks + final_norm
        total_bytes = total_params * dtype_bytes
        total_mb = total_bytes / (1024 ** 2)
        total_gb = total_bytes / (1024 ** 3)

        return {
            "total_bytes": total_bytes,
            "total_mb": total_mb,
            "total_gb": total_gb,
            "breakdown": {
                "patch_embed": patch_embed * dtype_bytes,
                "pos_embed": pos_embed * dtype_bytes,
                "attention": attn_per_block * depth * dtype_bytes,
                "mlp": mlp_per_block * depth * dtype_bytes,
                "norm": (norm_per_block * depth + final_norm) * dtype_bytes
            }
        }

    def estimate_activation_memory(self, config: ViTConfig, batch_size: int = 1,
                                   dtype_bytes: int = 4) -> Dict:
        """Estimate activation/intermediate memory."""
        embed_dim = config.embed_dim
        num_patches = config.num_patches
        num_heads = config.num_heads
        depth = config.depth

        # Input tokens: B * N * D
        input_tokens = batch_size * num_patches * embed_dim * dtype_bytes

        # Attention scores per layer: B * H * N * N
        # Stored for backward pass
        attention_scores = batch_size * num_heads * num_patches * num_patches * dtype_bytes

        # MLP intermediates per layer: B * N * mlp_dim
        mlp_intermediates = batch_size * num_patches * config.mlp_dim * dtype_bytes

        # Residual connections: roughly 2 per block (after attn, after mlp)
        residuals = 2 * batch_size * num_patches * embed_dim * dtype_bytes

        # Per-layer total (attention + mlp + residuals)
        per_layer = attention_scores + mlp_intermediates + residuals

        # Total activation memory (all layers)
        total_bytes = input_tokens + per_layer * depth
        total_mb = total_bytes / (1024 ** 2)

        return {
            "total_bytes": total_bytes,
            "total_mb": total_mb,
            "per_layer": per_layer,
            "attention_scores": attention_scores * depth,
            "mlp_intermediates": mlp_intermediates * depth
        }

    def estimate_training_memory(self, config: ViTConfig, batch_size: int = 1,
                                optimizer: str = "adamw") -> Dict:
        """Estimate total training memory."""
        dtype_bytes = 4  # FP32

        # Model parameters
        model_memory = self.estimate_model_memory(config, dtype_bytes)
        model_gb = model_memory["total_gb"]

        # Gradients (same size as model)
        gradients_gb = model_gb

        # Optimizer states
        if optimizer.lower() == "adamw":
            # AdamW stores first and second moments (2x model size)
            optimizer_gb = 2 * model_gb
        elif optimizer.lower() == "sgd":
            # SGD with momentum stores momentum (1x model size)
            optimizer_gb = model_gb
        else:
            # Default to AdamW
            optimizer_gb = 2 * model_gb

        # Activations
        activation_memory = self.estimate_activation_memory(config, batch_size, dtype_bytes)
        activations_gb = activation_memory["total_mb"] / 1024

        # Total
        total_gb = model_gb + gradients_gb + optimizer_gb + activations_gb

        return {
            "total_gb": total_gb,
            "model_gb": model_gb,
            "gradients_gb": gradients_gb,
            "optimizer_gb": optimizer_gb,
            "activations_gb": activations_gb
        }

    def recommend_batch_size(self, config: ViTConfig, gpu_memory_gb: float,
                            dtype_bytes: int = 4) -> Dict:
        """Recommend max batch size for given GPU."""
        # Start with batch size 1
        base_training = self.estimate_training_memory(config, batch_size=1)

        # Model + gradients + optimizer don't scale with batch size
        fixed_memory_gb = (base_training["model_gb"] +
                          base_training["gradients_gb"] +
                          base_training["optimizer_gb"])

        # Per-sample activation memory
        per_sample_activation = self.estimate_activation_memory(config, batch_size=1, dtype_bytes=dtype_bytes)
        per_sample_gb = per_sample_activation["total_mb"] / 1024

        # Leave 20% headroom for safety
        available_gb = gpu_memory_gb * 0.8
        available_for_batch = available_gb - fixed_memory_gb

        if available_for_batch <= 0:
            max_batch_size = 0
        else:
            max_batch_size = int(available_for_batch / per_sample_gb)

        actual_memory = fixed_memory_gb + max_batch_size * per_sample_gb
        memory_utilization = actual_memory / gpu_memory_gb if gpu_memory_gb > 0 else 0

        return {
            "max_batch_size": max_batch_size,
            "memory_utilization": memory_utilization,
            "model_memory_gb": fixed_memory_gb,
            "per_sample_gb": per_sample_gb
        }


class ThroughputEstimator:
    """Estimate processing throughput."""

    def __init__(self):
        pass

    def estimate_flops_per_token(self, config: ViTConfig) -> Dict:
        """Estimate FLOPs breakdown per token."""
        embed_dim = config.embed_dim
        mlp_dim = config.mlp_dim
        num_patches = config.num_patches

        # Attention FLOPs per token
        # QKV projection: 4 * embed_dim * embed_dim (3 for QKV, 1 for output proj)
        # Attention computation: 2 * num_patches * embed_dim
        attention_flops = (4 * embed_dim * embed_dim +
                          2 * num_patches * embed_dim)

        # MLP FLOPs per token
        # fc1 + fc2: 2 * embed_dim * mlp_dim * 2
        mlp_flops = 2 * embed_dim * mlp_dim * 2

        # Total per token per layer
        per_token_per_layer = attention_flops + mlp_flops

        # Total per token (all layers)
        total_per_token = per_token_per_layer * config.depth

        # Total per forward pass
        total_per_forward = total_per_token * num_patches

        return {
            "attention_flops": attention_flops * config.depth,
            "mlp_flops": mlp_flops * config.depth,
            "total_per_token": total_per_token,
            "total_per_forward": total_per_forward
        }

    def estimate_throughput(self, config: ViTConfig, gpu_tflops: float = 312.0,
                           efficiency: float = 0.3) -> Dict:
        """Estimate samples/sec."""
        flops_info = self.estimate_flops_per_token(config)
        total_flops = flops_info["total_per_forward"]

        # Effective TFLOPS accounting for efficiency
        effective_tflops = gpu_tflops * efficiency

        # Convert to FLOPS
        effective_flops_per_sec = effective_tflops * 1e12

        # Samples per second
        samples_per_sec = effective_flops_per_sec / total_flops if total_flops > 0 else 0

        # Tokens per second
        tokens_per_sec = samples_per_sec * config.num_patches

        # Time per sample (ms)
        time_per_sample_ms = 1000.0 / samples_per_sec if samples_per_sec > 0 else 0

        # GPU utilization
        gpu_utilization = efficiency

        return {
            "samples_per_sec": samples_per_sec,
            "tokens_per_sec": tokens_per_sec,
            "time_per_sample_ms": time_per_sample_ms,
            "gpu_utilization": gpu_utilization
        }

    def estimate_video_throughput(self, config: ViTConfig, video_fps: int = 30,
                                  clip_length_sec: float = 2.0,
                                  gpu_tflops: float = 312.0) -> Dict:
        """Estimate video clips processed per second."""
        throughput = self.estimate_throughput(config, gpu_tflops)
        samples_per_sec = throughput["samples_per_sec"]

        # Frames in one clip
        frames_per_clip = int(video_fps * clip_length_sec)

        # Clips per second
        clips_per_sec = samples_per_sec  # Each sample is one clip

        # Realtime ratio (how many clips we can process vs realtime)
        realtime_clips_per_sec = 1.0 / clip_length_sec
        realtime_ratio = clips_per_sec / realtime_clips_per_sec if realtime_clips_per_sec > 0 else 0

        # Frames processed per second
        frames_per_sec_processed = clips_per_sec * frames_per_clip

        # Determine bottleneck
        if realtime_ratio < 1.0:
            bottleneck = "gpu_compute"
        else:
            bottleneck = "none"

        return {
            "clips_per_sec": clips_per_sec,
            "realtime_ratio": realtime_ratio,
            "frames_per_sec_processed": frames_per_sec_processed,
            "bottleneck": bottleneck
        }


class VideoCostAnalyzer:
    """Analyze costs for video processing at scale."""

    def __init__(self):
        self.throughput_estimator = ThroughputEstimator()

    def estimate_dataset_cost(self, config: ViTConfig, num_videos: int,
                             avg_duration_sec: float = 10.0,
                             clip_length_sec: float = 2.0,
                             gpu_cost_per_hour: float = 2.0,
                             gpu_tflops: float = 312.0) -> Dict:
        """Estimate cost to process a video dataset."""
        # Clips per video
        clips_per_video = avg_duration_sec / clip_length_sec

        # Total clips
        total_clips = int(num_videos * clips_per_video)

        # Throughput
        throughput = self.throughput_estimator.estimate_throughput(config, gpu_tflops)
        samples_per_sec = throughput["samples_per_sec"]

        # Time to process all clips
        total_seconds = total_clips / samples_per_sec if samples_per_sec > 0 else 0
        total_hours = total_seconds / 3600.0

        # Cost
        total_cost_usd = total_hours * gpu_cost_per_hour

        # Clips per GPU hour
        clips_per_gpu_hour = samples_per_sec * 3600

        return {
            "total_clips": total_clips,
            "total_gpu_hours": total_hours,
            "total_cost_usd": total_cost_usd,
            "time_estimate_hours": total_hours,
            "clips_per_gpu_hour": clips_per_gpu_hour
        }

    def estimate_training_cost(self, config: ViTConfig, num_epochs: int,
                              dataset_size: int, batch_size: int,
                              num_gpus: int = 8,
                              gpu_cost_per_hour: float = 2.0,
                              gpu_tflops: float = 312.0) -> Dict:
        """Estimate pretraining cost."""
        # Total steps
        steps_per_epoch = dataset_size // batch_size
        total_steps = steps_per_epoch * num_epochs

        # FLOPs per step
        flops_info = self.throughput_estimator.estimate_flops_per_token(config)
        flops_per_sample = flops_info["total_per_forward"]
        flops_per_step = flops_per_sample * batch_size

        # Total FLOPs
        total_flops = flops_per_step * total_steps

        # Throughput (samples per second per GPU)
        throughput = self.throughput_estimator.estimate_throughput(config, gpu_tflops)
        samples_per_sec_per_gpu = throughput["samples_per_sec"]

        # Total samples per second (across all GPUs)
        total_samples_per_sec = samples_per_sec_per_gpu * num_gpus

        # Time to process
        total_samples = dataset_size * num_epochs
        total_seconds = total_samples / total_samples_per_sec if total_samples_per_sec > 0 else 0
        wall_time_hours = total_seconds / 3600.0

        # GPU hours (wall time * num GPUs)
        gpu_hours = wall_time_hours * num_gpus

        # Total cost
        total_cost_usd = gpu_hours * gpu_cost_per_hour

        # Cost per epoch
        cost_per_epoch = total_cost_usd / num_epochs if num_epochs > 0 else 0

        return {
            "total_steps": total_steps,
            "total_flops": total_flops,
            "gpu_hours": gpu_hours,
            "wall_time_hours": wall_time_hours,
            "total_cost_usd": total_cost_usd,
            "cost_per_epoch": cost_per_epoch
        }

    def compare_resolutions(self, config: ViTConfig,
                           resolutions: List[Tuple[int, int]]) -> List[Dict]:
        """Compare processing costs at different resolutions."""
        results = []
        base_flops = self.throughput_estimator.estimate_flops_per_token(config)
        base_total_flops = base_flops["total_per_forward"]

        mem_estimator = MemoryEstimator()
        base_memory = mem_estimator.estimate_model_memory(config)
        base_memory_gb = base_memory["total_gb"]

        for resolution in resolutions:
            # Create temporary config with new resolution
            temp_config = ViTConfig(
                img_size=resolution,
                patch_size=config.patch_size,
                num_frames=config.num_frames,
                tubelet_size=config.tubelet_size,
                in_chans=config.in_chans,
                embed_dim=config.embed_dim,
                depth=config.depth,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                use_silu=config.use_silu,
                wide_silu=config.wide_silu,
                use_rope=config.use_rope
            )

            tokens = temp_config.num_patches
            flops_info = self.throughput_estimator.estimate_flops_per_token(temp_config)
            total_flops = flops_info["total_per_forward"]
            relative_cost = total_flops / base_total_flops if base_total_flops > 0 else 0

            # Memory scales with activations (roughly linear with tokens)
            activation_mem = mem_estimator.estimate_activation_memory(temp_config, batch_size=1)
            activation_gb = activation_mem["total_mb"] / 1024
            memory_gb = base_memory_gb + activation_gb

            results.append({
                "resolution": resolution,
                "tokens": tokens,
                "flops": total_flops,
                "relative_cost": relative_cost,
                "memory_gb": memory_gb
            })

        return results


class ScalingAnalyzer:
    """Analyze how model scales with different parameters."""

    def __init__(self):
        self.mem_estimator = MemoryEstimator()
        self.throughput_estimator = ThroughputEstimator()

    def analyze_depth_scaling(self, config: ViTConfig, depths: List[int]) -> List[Dict]:
        """Analyze how depth affects params, FLOPs, memory."""
        results = []

        for depth in depths:
            temp_config = ViTConfig(
                img_size=config.img_size,
                patch_size=config.patch_size,
                num_frames=config.num_frames,
                tubelet_size=config.tubelet_size,
                in_chans=config.in_chans,
                embed_dim=config.embed_dim,
                depth=depth,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                use_silu=config.use_silu,
                wide_silu=config.wide_silu,
                use_rope=config.use_rope
            )

            memory = self.mem_estimator.estimate_model_memory(temp_config)
            flops = self.throughput_estimator.estimate_flops_per_token(temp_config)

            # Parameter count
            embed_dim = temp_config.embed_dim
            mlp_dim = temp_config.mlp_dim
            attn_per_block = 4 * (embed_dim * embed_dim + embed_dim)
            mlp_per_block = (embed_dim * mlp_dim + mlp_dim) + (mlp_dim * embed_dim + embed_dim)
            norm_per_block = 4 * embed_dim
            per_block = attn_per_block + mlp_per_block + norm_per_block
            total_params = per_block * depth

            results.append({
                "depth": depth,
                "params": total_params,
                "params_mb": memory["total_mb"],
                "flops": flops["total_per_forward"],
                "memory_gb": memory["total_gb"]
            })

        return results

    def analyze_width_scaling(self, config: ViTConfig, embed_dims: List[int]) -> List[Dict]:
        """Analyze how embed_dim affects params, FLOPs, memory."""
        results = []

        for embed_dim in embed_dims:
            # Adjust num_heads to maintain head_dim ~= 64
            num_heads = max(1, embed_dim // 64)

            temp_config = ViTConfig(
                img_size=config.img_size,
                patch_size=config.patch_size,
                num_frames=config.num_frames,
                tubelet_size=config.tubelet_size,
                in_chans=config.in_chans,
                embed_dim=embed_dim,
                depth=config.depth,
                num_heads=num_heads,
                mlp_ratio=config.mlp_ratio,
                use_silu=config.use_silu,
                wide_silu=config.wide_silu,
                use_rope=config.use_rope
            )

            memory = self.mem_estimator.estimate_model_memory(temp_config)
            flops = self.throughput_estimator.estimate_flops_per_token(temp_config)

            # Parameter count scales quadratically with embed_dim
            mlp_dim = temp_config.mlp_dim
            attn_per_block = 4 * (embed_dim * embed_dim + embed_dim)
            mlp_per_block = (embed_dim * mlp_dim + mlp_dim) + (mlp_dim * embed_dim + embed_dim)
            norm_per_block = 4 * embed_dim
            per_block = attn_per_block + mlp_per_block + norm_per_block
            total_params = per_block * config.depth

            results.append({
                "embed_dim": embed_dim,
                "num_heads": num_heads,
                "params": total_params,
                "params_mb": memory["total_mb"],
                "flops": flops["total_per_forward"],
                "memory_gb": memory["total_gb"]
            })

        return results

    def analyze_resolution_scaling(self, config: ViTConfig, scales: List[float]) -> List[Dict]:
        """Analyze how input resolution affects tokens, FLOPs, memory."""
        results = []
        base_h, base_w = config.img_size

        for scale in scales:
            new_h = int(base_h * scale)
            new_w = int(base_w * scale)

            temp_config = ViTConfig(
                img_size=(new_h, new_w),
                patch_size=config.patch_size,
                num_frames=config.num_frames,
                tubelet_size=config.tubelet_size,
                in_chans=config.in_chans,
                embed_dim=config.embed_dim,
                depth=config.depth,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                use_silu=config.use_silu,
                wide_silu=config.wide_silu,
                use_rope=config.use_rope
            )

            tokens = temp_config.num_patches
            memory = self.mem_estimator.estimate_activation_memory(temp_config, batch_size=1)
            flops = self.throughput_estimator.estimate_flops_per_token(temp_config)

            results.append({
                "scale": scale,
                "resolution": (new_h, new_w),
                "tokens": tokens,
                "flops": flops["total_per_forward"],
                "memory_mb": memory["total_mb"]
            })

        return results

    def analyze_temporal_scaling(self, config: ViTConfig, frame_counts: List[int]) -> List[Dict]:
        """Analyze how more frames affect tokens, FLOPs, memory."""
        results = []

        for num_frames in frame_counts:
            temp_config = ViTConfig(
                img_size=config.img_size,
                patch_size=config.patch_size,
                num_frames=num_frames,
                tubelet_size=config.tubelet_size,
                in_chans=config.in_chans,
                embed_dim=config.embed_dim,
                depth=config.depth,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                use_silu=config.use_silu,
                wide_silu=config.wide_silu,
                use_rope=config.use_rope
            )

            tokens = temp_config.num_patches
            memory = self.mem_estimator.estimate_activation_memory(temp_config, batch_size=1)
            flops = self.throughput_estimator.estimate_flops_per_token(temp_config)

            results.append({
                "num_frames": num_frames,
                "temporal_patches": temp_config.temporal_patches,
                "tokens": tokens,
                "flops": flops["total_per_forward"],
                "memory_mb": memory["total_mb"]
            })

        return results

    def find_optimal_config(self, target_flops: float,
                           constraints: Optional[Dict] = None) -> ViTConfig:
        """Find best config given FLOPs budget."""
        if constraints is None:
            constraints = {}

        # Default search space
        img_size = constraints.get("img_size", (224, 224))
        patch_size = constraints.get("patch_size", 16)
        num_frames = constraints.get("num_frames", 16)
        tubelet_size = constraints.get("tubelet_size", 2)
        mlp_ratio = constraints.get("mlp_ratio", 4.0)

        # Search over depth and width
        best_config = None
        best_diff = float('inf')

        # Try different depths
        for depth in [6, 8, 10, 12, 16, 20, 24]:
            # Try different widths
            for embed_dim in [192, 256, 384, 512, 768, 1024]:
                num_heads = max(1, embed_dim // 64)

                temp_config = ViTConfig(
                    img_size=img_size,
                    patch_size=patch_size,
                    num_frames=num_frames,
                    tubelet_size=tubelet_size,
                    embed_dim=embed_dim,
                    depth=depth,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio
                )

                flops = self.throughput_estimator.estimate_flops_per_token(temp_config)
                total_flops = flops["total_per_forward"]

                diff = abs(total_flops - target_flops)
                if diff < best_diff:
                    best_diff = diff
                    best_config = temp_config

        return best_config if best_config else ViTConfig()
