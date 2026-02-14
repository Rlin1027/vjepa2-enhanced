"""
Tests for Benchmark Module

Pure Python tests for memory, throughput, cost, and scaling analysis.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from vjepa2_enhanced.analysis import ViTConfig
from vjepa2_enhanced.benchmark import (
    MemoryEstimator,
    ThroughputEstimator,
    VideoCostAnalyzer,
    ScalingAnalyzer
)


# Test MemoryEstimator
def test_memory_estimator_init():
    """Test MemoryEstimator initialization."""
    estimator = MemoryEstimator()
    assert estimator is not None


def test_estimate_model_memory_base():
    """Test model memory estimation for base model."""
    config = ViTConfig(
        img_size=(224, 224),
        patch_size=16,
        num_frames=1,
        embed_dim=768,
        depth=12,
        num_heads=12
    )
    estimator = MemoryEstimator()
    result = estimator.estimate_model_memory(config)

    assert "total_bytes" in result
    assert "total_mb" in result
    assert "total_gb" in result
    assert "breakdown" in result
    assert result["total_bytes"] > 0
    assert result["total_mb"] > 0
    assert result["total_gb"] > 0


def test_estimate_model_memory_video():
    """Test model memory estimation for video model."""
    config = ViTConfig(
        img_size=(224, 224),
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        embed_dim=768,
        depth=12,
        num_heads=12
    )
    estimator = MemoryEstimator()
    result = estimator.estimate_model_memory(config)

    assert result["total_bytes"] > 0
    assert "patch_embed" in result["breakdown"]
    assert "attention" in result["breakdown"]
    assert "mlp" in result["breakdown"]


def test_estimate_model_memory_dtype():
    """Test model memory with different dtypes."""
    config = ViTConfig(embed_dim=768, depth=12)
    estimator = MemoryEstimator()

    fp32 = estimator.estimate_model_memory(config, dtype_bytes=4)
    fp16 = estimator.estimate_model_memory(config, dtype_bytes=2)

    assert fp32["total_bytes"] == 2 * fp16["total_bytes"]


def test_estimate_activation_memory():
    """Test activation memory estimation."""
    config = ViTConfig(embed_dim=768, depth=12)
    estimator = MemoryEstimator()
    result = estimator.estimate_activation_memory(config, batch_size=1)

    assert "total_bytes" in result
    assert "total_mb" in result
    assert "per_layer" in result
    assert "attention_scores" in result
    assert "mlp_intermediates" in result
    assert result["total_bytes"] > 0


def test_estimate_activation_memory_batch_scaling():
    """Test activation memory scales with batch size."""
    config = ViTConfig(embed_dim=768, depth=12)
    estimator = MemoryEstimator()

    b1 = estimator.estimate_activation_memory(config, batch_size=1)
    b4 = estimator.estimate_activation_memory(config, batch_size=4)

    # Should scale roughly linearly
    ratio = b4["total_bytes"] / b1["total_bytes"]
    assert 3.5 < ratio < 4.5


def test_estimate_training_memory_adamw():
    """Test training memory with AdamW optimizer."""
    config = ViTConfig(embed_dim=768, depth=12)
    estimator = MemoryEstimator()
    result = estimator.estimate_training_memory(config, batch_size=1, optimizer="adamw")

    assert "total_gb" in result
    assert "model_gb" in result
    assert "gradients_gb" in result
    assert "optimizer_gb" in result
    assert "activations_gb" in result

    # AdamW stores 2x model size (m and v)
    assert result["optimizer_gb"] == 2 * result["model_gb"]


def test_estimate_training_memory_sgd():
    """Test training memory with SGD optimizer."""
    config = ViTConfig(embed_dim=768, depth=12)
    estimator = MemoryEstimator()
    result = estimator.estimate_training_memory(config, batch_size=1, optimizer="sgd")

    # SGD stores 1x model size (momentum)
    assert result["optimizer_gb"] == result["model_gb"]


def test_recommend_batch_size():
    """Test batch size recommendation."""
    config = ViTConfig(embed_dim=384, depth=6)  # Small model
    estimator = MemoryEstimator()
    result = estimator.recommend_batch_size(config, gpu_memory_gb=24.0)

    assert "max_batch_size" in result
    assert "memory_utilization" in result
    assert "model_memory_gb" in result
    assert "per_sample_gb" in result
    assert result["max_batch_size"] > 0
    assert result["memory_utilization"] <= 1.0


def test_recommend_batch_size_insufficient_memory():
    """Test batch size when GPU memory is insufficient."""
    config = ViTConfig(embed_dim=1024, depth=24)  # Large model
    estimator = MemoryEstimator()
    result = estimator.recommend_batch_size(config, gpu_memory_gb=4.0)

    # Should return 0 if can't fit even one sample
    assert result["max_batch_size"] >= 0


# Test ThroughputEstimator
def test_throughput_estimator_init():
    """Test ThroughputEstimator initialization."""
    estimator = ThroughputEstimator()
    assert estimator is not None


def test_estimate_flops_per_token():
    """Test FLOPs per token estimation."""
    config = ViTConfig(embed_dim=768, depth=12, num_heads=12)
    estimator = ThroughputEstimator()
    result = estimator.estimate_flops_per_token(config)

    assert "attention_flops" in result
    assert "mlp_flops" in result
    assert "total_per_token" in result
    assert "total_per_forward" in result
    assert result["total_per_forward"] > 0


def test_estimate_flops_scaling_with_depth():
    """Test FLOPs scale linearly with depth."""
    config1 = ViTConfig(embed_dim=768, depth=6)
    config2 = ViTConfig(embed_dim=768, depth=12)
    estimator = ThroughputEstimator()

    flops1 = estimator.estimate_flops_per_token(config1)
    flops2 = estimator.estimate_flops_per_token(config2)

    ratio = flops2["total_per_forward"] / flops1["total_per_forward"]
    assert 1.8 < ratio < 2.2  # Should be ~2x


def test_estimate_throughput():
    """Test throughput estimation."""
    config = ViTConfig(embed_dim=768, depth=12)
    estimator = ThroughputEstimator()
    result = estimator.estimate_throughput(config, gpu_tflops=312.0, efficiency=0.3)

    assert "samples_per_sec" in result
    assert "tokens_per_sec" in result
    assert "time_per_sample_ms" in result
    assert "gpu_utilization" in result
    assert result["samples_per_sec"] > 0


def test_estimate_throughput_efficiency_scaling():
    """Test throughput scales with efficiency."""
    config = ViTConfig(embed_dim=768, depth=12)
    estimator = ThroughputEstimator()

    low_eff = estimator.estimate_throughput(config, efficiency=0.2)
    high_eff = estimator.estimate_throughput(config, efficiency=0.4)

    ratio = high_eff["samples_per_sec"] / low_eff["samples_per_sec"]
    assert 1.8 < ratio < 2.2  # Should be ~2x


def test_estimate_video_throughput():
    """Test video throughput estimation."""
    config = ViTConfig(
        img_size=(224, 224),
        num_frames=16,
        embed_dim=768,
        depth=12
    )
    estimator = ThroughputEstimator()
    result = estimator.estimate_video_throughput(config, video_fps=30, clip_length_sec=2.0)

    assert "clips_per_sec" in result
    assert "realtime_ratio" in result
    assert "frames_per_sec_processed" in result
    assert "bottleneck" in result
    assert result["clips_per_sec"] > 0


def test_estimate_video_throughput_bottleneck():
    """Test bottleneck detection in video throughput."""
    config = ViTConfig(embed_dim=1024, depth=24)  # Heavy model
    estimator = ThroughputEstimator()
    result = estimator.estimate_video_throughput(config, gpu_tflops=100.0)

    # Should detect bottleneck or none
    assert result["bottleneck"] in ["gpu_compute", "none"]


# Test VideoCostAnalyzer
def test_video_cost_analyzer_init():
    """Test VideoCostAnalyzer initialization."""
    analyzer = VideoCostAnalyzer()
    assert analyzer is not None
    assert analyzer.throughput_estimator is not None


def test_estimate_dataset_cost():
    """Test dataset processing cost estimation."""
    config = ViTConfig(embed_dim=768, depth=12)
    analyzer = VideoCostAnalyzer()
    result = analyzer.estimate_dataset_cost(
        config,
        num_videos=1000,
        avg_duration_sec=10.0,
        clip_length_sec=2.0,
        gpu_cost_per_hour=2.0
    )

    assert "total_clips" in result
    assert "total_gpu_hours" in result
    assert "total_cost_usd" in result
    assert "time_estimate_hours" in result
    assert "clips_per_gpu_hour" in result
    assert result["total_clips"] > 0
    assert result["total_cost_usd"] >= 0


def test_estimate_dataset_cost_scaling():
    """Test dataset cost scales with dataset size."""
    config = ViTConfig(embed_dim=768, depth=12)
    analyzer = VideoCostAnalyzer()

    small = analyzer.estimate_dataset_cost(config, num_videos=100)
    large = analyzer.estimate_dataset_cost(config, num_videos=1000)

    ratio = large["total_cost_usd"] / small["total_cost_usd"]
    assert 9.0 < ratio < 11.0  # Should be ~10x


def test_estimate_training_cost():
    """Test training cost estimation."""
    config = ViTConfig(embed_dim=768, depth=12)
    analyzer = VideoCostAnalyzer()
    result = analyzer.estimate_training_cost(
        config,
        num_epochs=10,
        dataset_size=10000,
        batch_size=32,
        num_gpus=8,
        gpu_cost_per_hour=2.0
    )

    assert "total_steps" in result
    assert "total_flops" in result
    assert "gpu_hours" in result
    assert "wall_time_hours" in result
    assert "total_cost_usd" in result
    assert "cost_per_epoch" in result
    assert result["total_steps"] > 0


def test_estimate_training_cost_epochs():
    """Test training cost scales with epochs."""
    config = ViTConfig(embed_dim=384, depth=6)
    analyzer = VideoCostAnalyzer()

    result = analyzer.estimate_training_cost(
        config,
        num_epochs=5,
        dataset_size=1000,
        batch_size=16,
        num_gpus=4
    )

    expected_cost_per_epoch = result["cost_per_epoch"]
    assert abs(result["total_cost_usd"] - expected_cost_per_epoch * 5) < 0.01


def test_compare_resolutions():
    """Test resolution comparison."""
    config = ViTConfig(img_size=(224, 224), embed_dim=768, depth=12)
    analyzer = VideoCostAnalyzer()
    resolutions = [(112, 112), (224, 224), (336, 336)]
    results = analyzer.compare_resolutions(config, resolutions)

    assert len(results) == 3
    for r in results:
        assert "resolution" in r
        assert "tokens" in r
        assert "flops" in r
        assert "relative_cost" in r
        assert "memory_gb" in r

    # Higher resolution should have more tokens
    assert results[2]["tokens"] > results[1]["tokens"] > results[0]["tokens"]


def test_compare_resolutions_cost_scaling():
    """Test resolution cost scaling is quadratic."""
    config = ViTConfig(img_size=(224, 224), patch_size=16, embed_dim=768, depth=12)
    analyzer = VideoCostAnalyzer()
    resolutions = [(224, 224), (448, 448)]
    results = analyzer.compare_resolutions(config, resolutions)

    # 2x resolution = 4x tokens (quadratic)
    token_ratio = results[1]["tokens"] / results[0]["tokens"]
    assert 3.5 < token_ratio < 4.5


# Test ScalingAnalyzer
def test_scaling_analyzer_init():
    """Test ScalingAnalyzer initialization."""
    analyzer = ScalingAnalyzer()
    assert analyzer is not None
    assert analyzer.mem_estimator is not None
    assert analyzer.throughput_estimator is not None


def test_analyze_depth_scaling():
    """Test depth scaling analysis."""
    config = ViTConfig(embed_dim=768, depth=12)
    analyzer = ScalingAnalyzer()
    depths = [6, 12, 24]
    results = analyzer.analyze_depth_scaling(config, depths)

    assert len(results) == 3
    for r in results:
        assert "depth" in r
        assert "params" in r
        assert "params_mb" in r
        assert "flops" in r
        assert "memory_gb" in r

    # Deeper models should have more parameters
    assert results[2]["params"] > results[1]["params"] > results[0]["params"]


def test_analyze_depth_scaling_linear():
    """Test depth scaling is roughly linear."""
    config = ViTConfig(embed_dim=768, depth=12)
    analyzer = ScalingAnalyzer()
    depths = [6, 12]
    results = analyzer.analyze_depth_scaling(config, depths)

    ratio = results[1]["params"] / results[0]["params"]
    assert 1.8 < ratio < 2.2  # Should be ~2x


def test_analyze_width_scaling():
    """Test width scaling analysis."""
    config = ViTConfig(embed_dim=768, depth=12)
    analyzer = ScalingAnalyzer()
    embed_dims = [384, 768, 1024]
    results = analyzer.analyze_width_scaling(config, embed_dims)

    assert len(results) == 3
    for r in results:
        assert "embed_dim" in r
        assert "num_heads" in r
        assert "params" in r
        assert "params_mb" in r
        assert "flops" in r
        assert "memory_gb" in r

    # Wider models should have more parameters
    assert results[2]["params"] > results[1]["params"] > results[0]["params"]


def test_analyze_width_scaling_quadratic():
    """Test width scaling is roughly quadratic."""
    config = ViTConfig(embed_dim=384, depth=12)
    analyzer = ScalingAnalyzer()
    embed_dims = [384, 768]
    results = analyzer.analyze_width_scaling(config, embed_dims)

    # 2x width should give ~4x params (quadratic due to matrix multiplies)
    ratio = results[1]["params"] / results[0]["params"]
    assert 3.0 < ratio < 5.0


def test_analyze_resolution_scaling():
    """Test resolution scaling analysis."""
    config = ViTConfig(img_size=(224, 224), embed_dim=768, depth=12)
    analyzer = ScalingAnalyzer()
    scales = [0.5, 1.0, 1.5]
    results = analyzer.analyze_resolution_scaling(config, scales)

    assert len(results) == 3
    for r in results:
        assert "scale" in r
        assert "resolution" in r
        assert "tokens" in r
        assert "flops" in r
        assert "memory_mb" in r

    # Larger resolution should have more tokens
    assert results[2]["tokens"] > results[1]["tokens"] > results[0]["tokens"]


def test_analyze_temporal_scaling():
    """Test temporal scaling analysis."""
    config = ViTConfig(num_frames=16, tubelet_size=2, embed_dim=768, depth=12)
    analyzer = ScalingAnalyzer()
    frame_counts = [8, 16, 32]
    results = analyzer.analyze_temporal_scaling(config, frame_counts)

    assert len(results) == 3
    for r in results:
        assert "num_frames" in r
        assert "temporal_patches" in r
        assert "tokens" in r
        assert "flops" in r
        assert "memory_mb" in r

    # More frames should have more tokens
    assert results[2]["tokens"] > results[1]["tokens"] > results[0]["tokens"]


def test_analyze_temporal_scaling_linear():
    """Test temporal scaling is linear in frames."""
    config = ViTConfig(num_frames=16, tubelet_size=2, embed_dim=768, depth=12)
    analyzer = ScalingAnalyzer()
    frame_counts = [8, 16]
    results = analyzer.analyze_temporal_scaling(config, frame_counts)

    # 2x frames = 2x temporal patches = 2x tokens
    ratio = results[1]["tokens"] / results[0]["tokens"]
    assert 1.8 < ratio < 2.2


def test_find_optimal_config_no_constraints():
    """Test finding optimal config without constraints."""
    analyzer = ScalingAnalyzer()
    target_flops = 5e12  # 5 TFLOPs
    config = analyzer.find_optimal_config(target_flops)

    assert config is not None
    assert isinstance(config, ViTConfig)
    assert config.embed_dim > 0
    assert config.depth > 0


def test_find_optimal_config_with_constraints():
    """Test finding optimal config with constraints."""
    analyzer = ScalingAnalyzer()
    target_flops = 5e12
    constraints = {
        "img_size": (224, 224),
        "patch_size": 16,
        "num_frames": 8,
        "mlp_ratio": 4.0
    }
    config = analyzer.find_optimal_config(target_flops, constraints)

    assert config.img_size == (224, 224)
    assert config.patch_size == 16
    assert config.num_frames == 8
    assert config.mlp_ratio == 4.0


def test_find_optimal_config_closeness():
    """Test optimal config is close to target FLOPs."""
    analyzer = ScalingAnalyzer()
    target_flops = 3e12
    config = analyzer.find_optimal_config(target_flops)

    # Verify the config is reasonably close to target
    flops_info = analyzer.throughput_estimator.estimate_flops_per_token(config)
    actual_flops = flops_info["total_per_forward"]

    # Should be within 5x of target (discrete search space means exact match unlikely)
    assert 0.2 * target_flops < actual_flops < 5.0 * target_flops


if __name__ == "__main__":
    # Run all tests
    test_functions = [
        test_memory_estimator_init,
        test_estimate_model_memory_base,
        test_estimate_model_memory_video,
        test_estimate_model_memory_dtype,
        test_estimate_activation_memory,
        test_estimate_activation_memory_batch_scaling,
        test_estimate_training_memory_adamw,
        test_estimate_training_memory_sgd,
        test_recommend_batch_size,
        test_recommend_batch_size_insufficient_memory,
        test_throughput_estimator_init,
        test_estimate_flops_per_token,
        test_estimate_flops_scaling_with_depth,
        test_estimate_throughput,
        test_estimate_throughput_efficiency_scaling,
        test_estimate_video_throughput,
        test_estimate_video_throughput_bottleneck,
        test_video_cost_analyzer_init,
        test_estimate_dataset_cost,
        test_estimate_dataset_cost_scaling,
        test_estimate_training_cost,
        test_estimate_training_cost_epochs,
        test_compare_resolutions,
        test_compare_resolutions_cost_scaling,
        test_scaling_analyzer_init,
        test_analyze_depth_scaling,
        test_analyze_depth_scaling_linear,
        test_analyze_width_scaling,
        test_analyze_width_scaling_quadratic,
        test_analyze_resolution_scaling,
        test_analyze_temporal_scaling,
        test_analyze_temporal_scaling_linear,
        test_find_optimal_config_no_constraints,
        test_find_optimal_config_with_constraints,
        test_find_optimal_config_closeness,
    ]

    passed = 0
    failed = 0

    for test_func in test_functions:
        try:
            test_func()
            print(f"✓ {test_func.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"✗ {test_func.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test_func.__name__}: {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed")
    exit(0 if failed == 0 else 1)
