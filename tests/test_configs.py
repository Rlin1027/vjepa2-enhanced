"""
Tests for V-JEPA 2 Configuration Management

Tests for ModelZoo, VideoConfigBuilder, MaskingConfigAnalyzer, and ConfigComparator.
"""

import pytest
from vjepa2_enhanced.configs import (
    ModelZoo,
    VideoConfigBuilder,
    MaskingConfigAnalyzer,
    ConfigComparator,
)
from vjepa2_enhanced.analysis import ViTConfig


class TestModelZoo:
    """Test ModelZoo functionality."""

    def test_list_models(self):
        """Test listing all available models."""
        models = ModelZoo.list_models()
        assert isinstance(models, list)
        assert len(models) > 0
        assert all(isinstance(m, str) for m in models)
        # Should be sorted
        assert models == sorted(models)

    def test_get_standard_models(self):
        """Test getting standard model configs."""
        for model in ["vit_tiny", "vit_small", "vit_base", "vit_large", "vit_huge"]:
            config = ModelZoo.get(model)
            assert isinstance(config, ViTConfig)
            assert config.embed_dim > 0
            assert config.depth > 0
            assert config.num_heads > 0

    def test_get_giant_models(self):
        """Test getting giant model configs."""
        for model in ["vit_giant", "vit_gigantic"]:
            config = ModelZoo.get(model)
            assert config.embed_dim >= 1408
            assert config.depth >= 40

    def test_get_rope_variants(self):
        """Test RoPE variant models."""
        for model in ["vit_large_rope", "vit_huge_rope"]:
            config = ModelZoo.get(model)
            assert config.use_rope is True

    def test_get_vjepa2_presets(self):
        """Test V-JEPA 2 training presets."""
        config = ModelZoo.get("vjepa2_large")
        assert config.embed_dim == 1024
        assert config.depth == 24
        assert config.use_silu is True

        config = ModelZoo.get("vjepa2_huge")
        assert config.embed_dim == 1280
        assert config.depth == 32
        assert config.use_silu is True

    def test_get_invalid_model(self):
        """Test error on invalid model name."""
        with pytest.raises(ValueError, match="Model 'invalid' not found"):
            ModelZoo.get("invalid")

    def test_get_video_config(self):
        """Test creating video configs from base models."""
        config = ModelZoo.get_video_config("vit_base", num_frames=16, tubelet_size=2)
        assert config.num_frames == 16
        assert config.tubelet_size == 2
        assert config.embed_dim == 768  # From vit_base

    def test_all_models_have_valid_configs(self):
        """Test that all models return valid configs."""
        for model_name in ModelZoo.list_models():
            config = ModelZoo.get(model_name)
            assert config.embed_dim > 0
            assert config.depth > 0
            assert config.num_heads > 0
            assert config.embed_dim % config.num_heads == 0


class TestVideoConfigBuilder:
    """Test VideoConfigBuilder functionality."""

    def test_default_build(self):
        """Test building with default settings."""
        builder = VideoConfigBuilder()
        config = builder.build()
        assert config.img_size == (224, 224)
        assert config.patch_size == 16
        assert config.num_frames == 16
        assert config.tubelet_size == 2

    def test_set_resolution(self):
        """Test setting custom resolution."""
        builder = VideoConfigBuilder()
        config = builder.set_resolution(448, 448).build()
        assert config.img_size == (448, 448)

    def test_set_frames(self):
        """Test setting number of frames."""
        builder = VideoConfigBuilder()
        config = builder.set_frames(32).build()
        assert config.num_frames == 32

    def test_set_tubelet_size(self):
        """Test setting tubelet size."""
        builder = VideoConfigBuilder()
        config = builder.set_tubelet_size(4).build()
        assert config.tubelet_size == 4

    def test_set_model_size(self):
        """Test loading model architecture from ModelZoo."""
        builder = VideoConfigBuilder()
        config = builder.set_model_size("vit_large").build()
        assert config.embed_dim == 1024
        assert config.depth == 24
        assert config.num_heads == 16

    def test_set_patch_size(self):
        """Test setting patch size."""
        builder = VideoConfigBuilder()
        config = builder.set_patch_size(32).build()
        assert config.patch_size == 32

    def test_enable_rope(self):
        """Test enabling RoPE."""
        builder = VideoConfigBuilder()
        config = builder.enable_rope().build()
        assert config.use_rope is True

    def test_enable_silu(self):
        """Test enabling SiLU."""
        builder = VideoConfigBuilder()
        config = builder.enable_silu().build()
        assert config.use_silu is True

    def test_estimate_tokens(self):
        """Test token estimation before building."""
        builder = VideoConfigBuilder()
        builder.set_resolution(224, 224).set_frames(16).set_patch_size(16).set_tubelet_size(2)
        tokens = builder.estimate_tokens()
        # 224/16 = 14 patches per dimension, 16/2 = 8 temporal patches
        # 14 * 14 * 8 = 1568
        assert tokens == 1568

    def test_chained_building(self):
        """Test method chaining."""
        config = (
            VideoConfigBuilder()
            .set_resolution(336, 336)
            .set_frames(32)
            .set_patch_size(16)
            .set_tubelet_size(4)
            .set_model_size("vit_base")
            .enable_rope()
            .build()
        )
        assert config.img_size == (336, 336)
        assert config.num_frames == 32
        assert config.tubelet_size == 4
        assert config.embed_dim == 768
        assert config.use_rope is True

    def test_validation_frames_tubelet(self):
        """Test validation of frames divisible by tubelet_size."""
        builder = VideoConfigBuilder()
        builder.set_frames(15).set_tubelet_size(2)
        with pytest.raises(ValueError, match="num_frames.*must be divisible by tubelet_size"):
            builder.build()

    def test_validation_height_patch(self):
        """Test validation of height divisible by patch_size."""
        builder = VideoConfigBuilder()
        builder.set_resolution(225, 224).set_patch_size(16)
        with pytest.raises(ValueError, match="Image height.*must be divisible by patch_size"):
            builder.build()

    def test_validation_width_patch(self):
        """Test validation of width divisible by patch_size."""
        builder = VideoConfigBuilder()
        builder.set_resolution(224, 225).set_patch_size(16)
        with pytest.raises(ValueError, match="Image width.*must be divisible by patch_size"):
            builder.build()


class TestMaskingConfigAnalyzer:
    """Test MaskingConfigAnalyzer functionality."""

    def test_analyze_random_masking(self):
        """Test random masking analysis."""
        config = ModelZoo.get_video_config("vit_base", num_frames=16, tubelet_size=2)
        result = MaskingConfigAnalyzer.analyze_random_masking(config, mask_ratio=0.75)

        assert result["strategy"] == "random"
        assert result["mask_ratio"] == 0.75
        assert result["total_tokens"] == config.num_patches
        assert result["visible_tokens"] + result["masked_tokens"] == result["total_tokens"]
        assert 0.0 <= result["compute_savings"] <= 1.0

    def test_analyze_block_masking(self):
        """Test block masking analysis."""
        config = ModelZoo.get_video_config("vit_base", num_frames=16, tubelet_size=2)
        result = MaskingConfigAnalyzer.analyze_block_masking(config, block_size=(4, 4), num_blocks=10)

        assert result["strategy"] == "block"
        assert result["block_size"] == (4, 4)
        assert result["num_blocks"] == 10
        assert result["tokens_per_block"] == 4 * 4 * config.temporal_patches
        assert result["masked_tokens"] == result["tokens_per_block"] * 10
        assert 0.0 <= result["compute_savings"] <= 1.0

    def test_analyze_tube_masking(self):
        """Test tube masking analysis."""
        config = ModelZoo.get_video_config("vit_base", num_frames=16, tubelet_size=2)
        result = MaskingConfigAnalyzer.analyze_tube_masking(config, mask_ratio=0.75)

        assert result["strategy"] == "tube"
        assert result["spatial_tokens"] == config.spatial_patches[0] * config.spatial_patches[1]
        assert result["temporal_depth"] == config.temporal_patches
        assert result["masked_tokens"] == result["masked_spatial"] * result["temporal_depth"]
        assert 0.0 <= result["compute_savings"] <= 1.0

    def test_compare_strategies_video(self):
        """Test comparing masking strategies for video."""
        config = ModelZoo.get_video_config("vit_base", num_frames=16, tubelet_size=2)
        results = MaskingConfigAnalyzer.compare_strategies(config, mask_ratio=0.75)

        # Should return 3 strategies for video (random, block, tube)
        assert len(results) == 3
        strategies = [r["strategy"] for r in results]
        assert "random" in strategies
        assert "block" in strategies
        assert "tube" in strategies

    def test_compare_strategies_image(self):
        """Test comparing masking strategies for images."""
        config = ModelZoo.get("vit_base")  # Image model
        results = MaskingConfigAnalyzer.compare_strategies(config, mask_ratio=0.75)

        # Should return 2 strategies for images (random, block, no tube)
        assert len(results) == 2
        strategies = [r["strategy"] for r in results]
        assert "random" in strategies
        assert "block" in strategies
        assert "tube" not in strategies

    def test_masking_compute_savings(self):
        """Test that masking provides compute savings."""
        config = ModelZoo.get_video_config("vit_base", num_frames=16, tubelet_size=2)
        result = MaskingConfigAnalyzer.analyze_random_masking(config, mask_ratio=0.75)

        # 75% masking should save significant compute
        assert result["compute_savings"] > 0.5


class TestConfigComparator:
    """Test ConfigComparator functionality."""

    def test_compare_multiple_configs(self):
        """Test comparing multiple configurations."""
        configs = {
            "tiny": ModelZoo.get("vit_tiny"),
            "base": ModelZoo.get("vit_base"),
            "large": ModelZoo.get("vit_large"),
        }
        results = ConfigComparator.compare(configs)

        assert len(results) == 3
        assert "tiny" in results
        assert "base" in results
        assert "large" in results

        # Check that each has required fields
        for name, data in results.items():
            assert "config" in data
            assert "params" in data
            assert "params_formatted" in data
            assert "tokens" in data
            assert "flops" in data
            assert "depth" in data
            assert "embed_dim" in data

        # Verify ordering: tiny < base < large
        assert results["tiny"]["params"] < results["base"]["params"]
        assert results["base"]["params"] < results["large"]["params"]

    def test_scaling_report(self):
        """Test scaling analysis between two models."""
        report = ConfigComparator.scaling_report("vit_base", "vit_large")

        assert report["base_model"] == "vit_base"
        assert report["target_model"] == "vit_large"
        assert report["param_ratio"] > 1.0  # Large has more params
        assert report["flops_ratio"] > 1.0  # Large has more FLOPs
        assert report["depth_ratio"] == 2.0  # Large has 2x depth
        assert report["width_ratio"] > 1.0  # Large has wider embed_dim

    def test_scaling_report_same_model(self):
        """Test scaling report with same model."""
        report = ConfigComparator.scaling_report("vit_base", "vit_base")

        assert report["param_ratio"] == 1.0
        assert report["flops_ratio"] == 1.0
        assert report["depth_ratio"] == 1.0
        assert report["width_ratio"] == 1.0

    def test_find_closest_exact(self):
        """Test finding closest model with exact match."""
        base_config = ModelZoo.get("vit_base")
        from vjepa2_enhanced.analysis import ViTParameterCounter
        counter = ViTParameterCounter(base_config)
        params = counter.count_total()["total"]

        closest = ConfigComparator.find_closest(params)
        assert closest == "vit_base"

    def test_find_closest_approximate(self):
        """Test finding closest model with approximate target."""
        # Target somewhere between tiny and base
        closest = ConfigComparator.find_closest(50_000_000)
        # Should find one of the smaller models
        assert closest in ["vit_synthetic", "vit_tiny", "vit_small"]

    def test_find_closest_large_target(self):
        """Test finding closest model with very large target."""
        # Very large target should find gigantic
        closest = ConfigComparator.find_closest(10_000_000_000)
        assert closest in ["vit_gigantic", "vit_gigantic_xformers"]

    def test_compare_video_configs(self):
        """Test comparing video configurations."""
        configs = {
            "video_base_16f": ModelZoo.get_video_config("vit_base", num_frames=16),
            "video_base_32f": ModelZoo.get_video_config("vit_base", num_frames=32),
        }
        results = ConfigComparator.compare(configs)

        # Same model architecture (embed_dim, depth, heads), but different token counts due to frames
        # Note: param count varies due to positional embeddings (unless using RoPE)
        assert results["video_base_16f"]["embed_dim"] == results["video_base_32f"]["embed_dim"]
        assert results["video_base_16f"]["depth"] == results["video_base_32f"]["depth"]
        assert results["video_base_32f"]["tokens"] == 2 * results["video_base_16f"]["tokens"]

    def test_params_formatted(self):
        """Test parameter formatting in comparisons."""
        configs = {
            "base": ModelZoo.get("vit_base"),
            "huge": ModelZoo.get("vit_huge"),
        }
        results = ConfigComparator.compare(configs)

        # Check formatting strings are reasonable
        assert "M" in results["base"]["params_formatted"] or "K" in results["base"]["params_formatted"]
        assert "M" in results["huge"]["params_formatted"] or "B" in results["huge"]["params_formatted"]


class TestIntegration:
    """Integration tests across multiple components."""

    def test_builder_with_zoo_model(self):
        """Test using builder with ModelZoo models."""
        config = (
            VideoConfigBuilder()
            .set_model_size("vit_large")
            .set_resolution(224, 224)
            .set_frames(16)
            .build()
        )

        # Verify it matches the zoo model architecture
        zoo_config = ModelZoo.get("vit_large")
        assert config.embed_dim == zoo_config.embed_dim
        assert config.depth == zoo_config.depth
        assert config.num_heads == zoo_config.num_heads

    def test_masking_with_builder_config(self):
        """Test masking analysis with builder-created config."""
        config = (
            VideoConfigBuilder()
            .set_model_size("vit_base")
            .set_frames(32)
            .set_tubelet_size(4)
            .build()
        )

        result = MaskingConfigAnalyzer.analyze_random_masking(config, mask_ratio=0.8)
        assert result["total_tokens"] == config.num_patches
        assert result["mask_ratio"] == 0.8

    def test_comparator_with_builder_configs(self):
        """Test comparator with builder-created configs."""
        configs = {
            "config_a": VideoConfigBuilder().set_frames(16).build(),
            "config_b": VideoConfigBuilder().set_frames(32).build(),
        }
        results = ConfigComparator.compare(configs)

        assert len(results) == 2
        # Same architecture, different token counts
        assert results["config_b"]["tokens"] == 2 * results["config_a"]["tokens"]
