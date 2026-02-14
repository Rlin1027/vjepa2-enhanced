"""
Tests for ViT Architecture Analysis module.
Pure Python tests without external dependencies.
"""

import pytest
import math
from vjepa2_enhanced.analysis import (
    ViTConfig,
    ViTParameterCounter,
    ViTFLOPsEstimator,
    TokenAnalyzer,
    ArchitectureComparator
)


# ViTConfig Tests

def test_vit_config_default():
    """Test default ViTConfig initialization."""
    config = ViTConfig()
    assert config.img_size == (224, 224)
    assert config.patch_size == 16
    assert config.num_frames == 1
    assert config.embed_dim == 768
    assert config.depth == 12
    assert config.num_heads == 12


def test_vit_config_num_patches_image():
    """Test num_patches for image model."""
    config = ViTConfig(img_size=(224, 224), patch_size=16, num_frames=1)
    expected = (224 // 16) * (224 // 16)  # 14 * 14 = 196
    assert config.num_patches == expected


def test_vit_config_num_patches_video():
    """Test num_patches for video model."""
    config = ViTConfig(img_size=(224, 224), patch_size=16, num_frames=8, tubelet_size=2)
    temporal = 8 // 2  # 4
    spatial = (224 // 16) * (224 // 16)  # 196
    expected = temporal * spatial  # 784
    assert config.num_patches == expected


def test_vit_config_is_video():
    """Test is_video property."""
    img_config = ViTConfig(num_frames=1)
    video_config = ViTConfig(num_frames=8)
    assert not img_config.is_video
    assert video_config.is_video


def test_vit_config_head_dim():
    """Test head_dim calculation."""
    config = ViTConfig(embed_dim=768, num_heads=12)
    assert config.head_dim == 64


def test_vit_config_mlp_dim():
    """Test mlp_dim calculation."""
    config = ViTConfig(embed_dim=768, mlp_ratio=4.0)
    assert config.mlp_dim == 3072


def test_vit_config_spatial_patches():
    """Test spatial_patches property."""
    config = ViTConfig(img_size=(224, 224), patch_size=16)
    assert config.spatial_patches == (14, 14)


def test_vit_config_temporal_patches():
    """Test temporal_patches property."""
    img_config = ViTConfig(num_frames=1)
    video_config = ViTConfig(num_frames=16, tubelet_size=2)
    assert img_config.temporal_patches == 1
    assert video_config.temporal_patches == 8


# ViTParameterCounter Tests

def test_parameter_counter_patch_embed_2d():
    """Test patch embedding parameter count for 2D."""
    config = ViTConfig(in_chans=3, embed_dim=768, patch_size=16, num_frames=1)
    counter = ViTParameterCounter(config)
    # Conv2d: 3 * 768 * 16 * 16 + 768
    expected = 3 * 768 * 16 * 16 + 768
    assert counter.count_patch_embed() == expected


def test_parameter_counter_patch_embed_3d():
    """Test patch embedding parameter count for 3D."""
    config = ViTConfig(in_chans=3, embed_dim=768, patch_size=16, num_frames=8, tubelet_size=2)
    counter = ViTParameterCounter(config)
    # Conv3d: 3 * 768 * 16 * 16 * 2 + 768
    expected = 3 * 768 * 16 * 16 * 2 + 768
    assert counter.count_patch_embed() == expected


def test_parameter_counter_attention():
    """Test attention parameter count."""
    config = ViTConfig(embed_dim=768)
    counter = ViTParameterCounter(config)
    result = counter.count_attention_per_block()

    # QKV: 3 * (768 * 768 + 768)
    qkv_expected = 3 * (768 * 768 + 768)
    # Proj: 768 * 768 + 768
    proj_expected = 768 * 768 + 768

    assert result["qkv"] == qkv_expected
    assert result["proj"] == proj_expected
    assert result["total"] == qkv_expected + proj_expected


def test_parameter_counter_mlp():
    """Test MLP parameter count."""
    config = ViTConfig(embed_dim=768, mlp_ratio=4.0)
    counter = ViTParameterCounter(config)
    result = counter.count_mlp_per_block()

    mlp_dim = 3072
    # fc1: 768 * 3072 + 3072
    fc1_expected = 768 * mlp_dim + mlp_dim
    # fc2: 3072 * 768 + 768
    fc2_expected = mlp_dim * 768 + 768

    assert result["fc1"] == fc1_expected
    assert result["fc2"] == fc2_expected
    assert result["total"] == fc1_expected + fc2_expected


def test_parameter_counter_norm():
    """Test LayerNorm parameter count."""
    config = ViTConfig(embed_dim=768)
    counter = ViTParameterCounter(config)
    result = counter.count_norm_per_block()

    # Each norm: 2 * 768 (scale + bias)
    assert result["norm1"] == 2 * 768
    assert result["norm2"] == 2 * 768
    assert result["total"] == 4 * 768


def test_parameter_counter_pos_embed():
    """Test positional embedding parameter count."""
    config = ViTConfig(img_size=(224, 224), patch_size=16, embed_dim=768)
    counter = ViTParameterCounter(config)
    # 196 patches * 768
    expected = 196 * 768
    assert counter.count_pos_embed() == expected


def test_parameter_counter_pos_embed_rope():
    """Test positional embedding is zero for RoPE."""
    config = ViTConfig(use_rope=True)
    counter = ViTParameterCounter(config)
    assert counter.count_pos_embed() == 0


def test_parameter_counter_final_norm():
    """Test final LayerNorm parameter count."""
    config = ViTConfig(embed_dim=768)
    counter = ViTParameterCounter(config)
    assert counter.count_final_norm() == 2 * 768


def test_parameter_counter_total():
    """Test total parameter count."""
    config = ViTConfig(embed_dim=768, depth=12)
    counter = ViTParameterCounter(config)
    result = counter.count_total()

    # Should have all components
    assert "patch_embed" in result
    assert "pos_embed" in result
    assert "all_blocks" in result
    assert "final_norm" in result
    assert "total" in result

    # Total should be sum of components
    expected_total = (result["patch_embed"] + result["pos_embed"] +
                     result["all_blocks"] + result["final_norm"])
    assert result["total"] == expected_total


def test_parameter_counter_format_params():
    """Test parameter formatting."""
    config = ViTConfig()
    counter = ViTParameterCounter(config)

    assert counter.format_params(500) == "500"
    assert counter.format_params(5000) == "5.0K"
    assert counter.format_params(5_000_000) == "5.0M"
    assert counter.format_params(5_000_000_000) == "5.0B"


# ViTFLOPsEstimator Tests

def test_flops_estimator_attention():
    """Test attention FLOPs estimation."""
    config = ViTConfig(embed_dim=768, num_heads=12)
    estimator = ViTFLOPsEstimator(config)
    num_tokens = 196

    result = estimator.estimate_attention_flops(num_tokens)

    assert "qkv_flops" in result
    assert "attn_matrix_flops" in result
    assert "proj_flops" in result
    assert result["total"] == result["qkv_flops"] + result["attn_matrix_flops"] + result["proj_flops"]


def test_flops_estimator_mlp():
    """Test MLP FLOPs estimation."""
    config = ViTConfig(embed_dim=768, mlp_ratio=4.0)
    estimator = ViTFLOPsEstimator(config)
    num_tokens = 196

    result = estimator.estimate_mlp_flops(num_tokens)

    assert "fc1_flops" in result
    assert "fc2_flops" in result
    assert result["total"] == result["fc1_flops"] + result["fc2_flops"]


def test_flops_estimator_forward():
    """Test forward pass FLOPs estimation."""
    config = ViTConfig(embed_dim=768, depth=12)
    estimator = ViTFLOPsEstimator(config)

    result = estimator.estimate_forward_flops(batch_size=1)

    assert "attn_per_block" in result
    assert "mlp_per_block" in result
    assert "all_blocks" in result
    assert "total" in result
    assert result["batch_size"] == 1


def test_flops_estimator_forward_with_masking():
    """Test forward FLOPs with masking."""
    config = ViTConfig()
    estimator = ViTFLOPsEstimator(config)

    result_no_mask = estimator.estimate_forward_flops(mask_ratio=0.0)
    result_masked = estimator.estimate_forward_flops(mask_ratio=0.75)

    # Masking should reduce effective tokens
    assert result_masked["effective_tokens"] < result_no_mask["effective_tokens"]
    assert result_masked["total"] < result_no_mask["total"]


def test_flops_estimator_step():
    """Test training step FLOPs estimation."""
    config = ViTConfig()
    estimator = ViTFLOPsEstimator(config)

    result = estimator.estimate_step_flops(batch_size=8)

    assert "forward_flops" in result
    assert "backward_flops" in result
    assert result["backward_flops"] == 2 * result["forward_flops"]
    assert result["total"] == result["forward_flops"] + result["backward_flops"]


# TokenAnalyzer Tests

def test_token_analyzer_compute_stats():
    """Test token statistics computation."""
    config = ViTConfig(img_size=(224, 224), patch_size=16, num_frames=1)
    analyzer = TokenAnalyzer(config)

    result = analyzer.compute_token_stats()

    assert result["total_patches"] == 196
    assert result["spatial_patches"] == (14, 14)
    assert result["temporal_patches"] == 1
    assert result["tokens_per_frame"] == 196
    assert result["compression_ratio"] > 0


def test_token_analyzer_masking():
    """Test masking analysis."""
    config = ViTConfig()
    analyzer = TokenAnalyzer(config)

    result = analyzer.analyze_masking(mask_ratio=0.75)

    assert result["total_tokens"] == config.num_patches
    assert result["visible_ratio"] == 0.25
    assert result["masked_tokens"] == int(config.num_patches * 0.75)
    assert result["flops_savings_ratio"] > 0


def test_token_analyzer_resolution_scaling():
    """Test resolution scaling analysis."""
    config = ViTConfig(img_size=(224, 224), patch_size=16)
    analyzer = TokenAnalyzer(config)

    resolutions = [(112, 112), (224, 224), (448, 448)]
    result = analyzer.analyze_resolution_scaling(resolutions)

    assert len(result) == 3
    # Higher resolution should have more patches
    assert result[1]["num_patches"] > result[0]["num_patches"]
    assert result[2]["num_patches"] > result[1]["num_patches"]
    # Attention cost scales quadratically
    assert result[2]["attention_cost_ratio"] > result[1]["attention_cost_ratio"]


def test_token_analyzer_temporal_scaling():
    """Test temporal scaling analysis."""
    config = ViTConfig(num_frames=8, tubelet_size=2)
    analyzer = TokenAnalyzer(config)

    frame_counts = [4, 8, 16, 32]
    result = analyzer.analyze_temporal_scaling(frame_counts)

    assert len(result) == 4
    # More frames should have more patches
    assert result[1]["num_patches"] > result[0]["num_patches"]
    assert result[2]["num_patches"] > result[1]["num_patches"]


# ArchitectureComparator Tests

def test_comparator_register():
    """Test registering configurations."""
    comparator = ArchitectureComparator()
    config = ViTConfig()

    comparator.register("base", config)
    assert "base" in comparator.configs


def test_comparator_compare():
    """Test comparing configurations."""
    comparator = ArchitectureComparator()

    tiny = ViTConfig(embed_dim=192, depth=12, num_heads=3)
    base = ViTConfig(embed_dim=768, depth=12, num_heads=12)

    comparator.register("tiny", tiny)
    comparator.register("base", base)

    result = comparator.compare()

    assert "tiny" in result
    assert "base" in result
    # Base should have more parameters
    assert result["base"]["params"]["total"] > result["tiny"]["params"]["total"]


def test_comparator_generate_report():
    """Test report generation."""
    comparator = ArchitectureComparator()

    config = ViTConfig(embed_dim=768, depth=12, num_heads=12)
    comparator.register("base", config)

    report = comparator.generate_report()

    assert "Vision Transformer Architecture Comparison" in report
    assert "base" in report
    assert "Params" in report


def test_comparator_empty_report():
    """Test report generation with no configs."""
    comparator = ArchitectureComparator()
    report = comparator.generate_report()
    assert "No configurations registered" in report


# Edge Cases and Integration Tests

def test_tiny_vit_config():
    """Test tiny ViT configuration."""
    config = ViTConfig(embed_dim=192, depth=12, num_heads=3, mlp_ratio=4.0)
    counter = ViTParameterCounter(config)

    result = counter.count_total()
    assert result["total"] > 0
    assert config.head_dim == 64


def test_giant_vit_config():
    """Test giant ViT configuration."""
    config = ViTConfig(embed_dim=1408, depth=40, num_heads=16, mlp_ratio=4.0)
    counter = ViTParameterCounter(config)

    result = counter.count_total()
    assert result["total"] > 900_000_000  # Should be ~950M for this config


def test_video_model_full_pipeline():
    """Test full pipeline for video model."""
    config = ViTConfig(
        img_size=(224, 224),
        patch_size=16,
        num_frames=16,
        tubelet_size=2,
        embed_dim=768,
        depth=12,
        num_heads=12
    )

    # Parameter counting
    counter = ViTParameterCounter(config)
    params = counter.count_total()
    assert params["total"] > 0

    # FLOPs estimation
    estimator = ViTFLOPsEstimator(config)
    flops = estimator.estimate_forward_flops()
    assert flops["total"] > 0

    # Token analysis
    analyzer = TokenAnalyzer(config)
    tokens = analyzer.compute_token_stats()
    assert tokens["temporal_patches"] == 8
    assert tokens["total_patches"] == 8 * 14 * 14


def test_masking_extreme_ratios():
    """Test masking with extreme ratios."""
    config = ViTConfig()
    analyzer = TokenAnalyzer(config)

    # No masking
    result_0 = analyzer.analyze_masking(mask_ratio=0.0)
    assert result_0["visible_ratio"] == 1.0
    assert result_0["flops_savings_ratio"] == 0.0

    # Nearly all masked
    result_99 = analyzer.analyze_masking(mask_ratio=0.99)
    assert result_99["visible_ratio"] < 0.02
    assert result_99["flops_savings_ratio"] > 0.95


def test_different_mlp_ratios():
    """Test different MLP expansion ratios."""
    config_4 = ViTConfig(mlp_ratio=4.0)
    config_8 = ViTConfig(mlp_ratio=8.0)

    counter_4 = ViTParameterCounter(config_4)
    counter_8 = ViTParameterCounter(config_8)

    params_4 = counter_4.count_mlp_per_block()
    params_8 = counter_8.count_mlp_per_block()

    # Higher ratio should have more MLP parameters
    assert params_8["total"] > params_4["total"]


def test_batch_size_scaling():
    """Test FLOPs scaling with batch size."""
    config = ViTConfig()
    estimator = ViTFLOPsEstimator(config)

    result_1 = estimator.estimate_forward_flops(batch_size=1)
    result_8 = estimator.estimate_forward_flops(batch_size=8)

    # FLOPs should scale linearly with batch size
    assert abs(result_8["total"] - 8 * result_1["total"]) < 1e-6
