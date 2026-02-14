# VJEPA2 Enhanced

**Architecture Analysis, Configuration Management & Performance Benchmarking for V-JEPA 2**

Enhanced version of Meta's V-JEPA 2 self-supervised video learning framework with three utility modules for analysis, configuration, and performance estimation. Pure Python, zero external dependencies.

**Original:** [V-JEPA 2](https://github.com/facebookresearch/vjepa2) by Meta

## What's New

Three new pure-Python modules enhance the original framework with tools for researchers and practitioners:

### Module 1: Analysis (`analysis.py`)
Comprehensive ViT architecture analysis without external dependencies.

**Classes:**
- `ViTConfig` — Dataclass for Vision Transformer configuration (image/patch sizes, frames, embedding dims, depth, attention heads, MLP ratios, RoPE, SiLU activation)
- `ViTParameterCounter` — Count parameters in each component (patch embedding, attention, MLP, norms, positional embeddings)
- `ViTFLOPsEstimator` — Estimate FLOPs for forward/backward passes, training steps, with masking support
- `TokenAnalyzer` — Analyze token statistics, masking patterns, resolution/temporal scaling effects
- `ArchitectureComparator` — Compare multiple ViT architectures with ASCII reports

**37 tests** covering config validation, parameter counting, FLOPs estimation, and architectural comparisons.

### Module 2: Configuration (`configs.py`)
Model zoo and configuration builder with validation.

**Classes:**
- `ModelZoo` — 16 predefined ViT configurations (tiny → gigantic, including RoPE variants and V-JEPA 2 training presets)
- `VideoConfigBuilder` — Fluent builder pattern for constructing video ViT configs with automatic validation
- `MaskingConfigAnalyzer` — Analyze masking strategies (random, block, tube) for self-supervised learning
- `ConfigComparator` — Compare multiple configs, scaling reports, find closest model by parameter count

**38 tests** covering model zoo access, builder validation, masking analysis, and config comparisons.

### Module 3: Benchmark (`benchmark.py`)
Memory, throughput, and cost estimation tools.

**Classes:**
- `MemoryEstimator` — GPU memory estimation (model parameters, activations, training overhead), batch size recommendations
- `ThroughputEstimator` — FLOPs per token, samples/sec, video clip throughput predictions
- `VideoCostAnalyzer` — Dataset processing cost, training cost, resolution comparisons
- `ScalingAnalyzer` — Depth/width/resolution/temporal scaling analysis, optimal config finder

**35 tests** covering memory estimation, throughput prediction, cost analysis, and scaling experiments.

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Rlin1027/vjepa2-enhanced.git
cd vjepa2-enhanced

# Install as editable package (no external dependencies)
pip install -e .
```

### Basic Usage

#### Analyze a Model

```python
from vjepa2_enhanced import ViTConfig, ViTParameterCounter, ViTFLOPsEstimator

# Define or use a configuration
config = ViTConfig(
    embed_dim=768,
    depth=12,
    num_heads=12,
    num_frames=16,  # Video model
    tubelet_size=2
)

# Count parameters
counter = ViTParameterCounter(config)
params = counter.count_total()
total_params = params['total']
print(f"Total parameters: {counter.format_params(total_params)}")

# Estimate FLOPs
estimator = ViTFLOPsEstimator(config)
forward_flops = estimator.estimate_forward_flops()
training_flops = estimator.estimate_step_flops(batch_size=8)
print(f"Forward FLOPs: {forward_flops['total'] / 1e9:.2f}G")
print(f"Training FLOPs: {training_flops['total'] / 1e9:.2f}G")
```

#### Use Predefined Models

```python
from vjepa2_enhanced import ModelZoo

# List all models
models = ModelZoo.list_models()
print(models)  # ['vit_base', 'vit_giant', 'vjepa2_large', ...]

# Get a specific model
config = ModelZoo.get("vjepa2_large")

# Get video-ready config
video_config = ModelZoo.get_video_config("vit_base", num_frames=16, tubelet_size=2)
```

#### Build Custom Video Config

```python
from vjepa2_enhanced import VideoConfigBuilder

config = (VideoConfigBuilder()
    .set_model_size("vit_large")
    .set_resolution(512, 512)
    .set_frames(32)
    .set_tubelet_size(4)
    .enable_rope()
    .enable_silu()
    .build())

print(f"Config has {config.num_patches} tokens")
```

#### Estimate Memory & Throughput

```python
from vjepa2_enhanced import MemoryEstimator, ThroughputEstimator

config = ModelZoo.get("vjepa2_huge")

# Memory estimation
mem = MemoryEstimator()
model_mem = mem.estimate_model_memory(config)
print(f"Model: {model_mem['total_gb']:.2f} GB")

# Batch size recommendation
batch_rec = mem.recommend_batch_size(config, gpu_memory_gb=40)
print(f"Recommended batch size: {batch_rec['max_batch_size']}")

# Throughput estimation
throughput = ThroughputEstimator()
tput = throughput.estimate_throughput(config)
print(f"Throughput: {tput['samples_per_sec']:.2f} samples/sec")
```

#### Analyze Masking Strategies

```python
from vjepa2_enhanced import MaskingConfigAnalyzer, ModelZoo

config = ModelZoo.get("vjepa2_large")
analyzer = MaskingConfigAnalyzer()

# Analyze different masking approaches
random_mask = analyzer.analyze_random_masking(config, mask_ratio=0.75)
block_mask = analyzer.analyze_block_masking(config, block_size=(4, 4), num_blocks=2)
tube_mask = analyzer.analyze_tube_masking(config, mask_ratio=0.75)

print(f"Random masking: {random_mask['masked_tokens']} tokens, {random_mask['compute_savings']:.1%} saved")
print(f"Block masking: {block_mask['masked_tokens']} tokens, {block_mask['compute_savings']:.1%} saved")
print(f"Tube masking: {tube_mask['masked_tokens']} tokens, {tube_mask['compute_savings']:.1%} saved")
```

#### Compare Architectures

```python
from vjepa2_enhanced import ArchitectureComparator, ModelZoo

comparator = ArchitectureComparator()
for name in ["vit_base", "vit_large", "vjepa2_large"]:
    config = ModelZoo.get(name)
    comparator.register(name, config)

report = comparator.generate_report()
print(report)
```

## Module Details

### analysis.py (37 tests)
Pure Python ViT architecture analysis. No dependencies.

**Key Features:**
- Accurate parameter counting (2D/3D patch embeddings, attention, MLP, norms)
- FLOPs estimation for forward/backward/training
- Token masking analysis with compute savings
- Resolution/temporal scaling predictions
- ASCII-based architecture comparison reports

### configs.py (38 tests)
Configuration management and builder pattern.

**Key Features:**
- 16 predefined models (tiny to gigantic, with RoPE and V-JEPA 2 variants)
- Fluent builder with validation (frames ≥ tubelet_size, resolution ≥ patches, etc.)
- Masking strategy analyzer (random, block, tube masking)
- Configuration comparator with parameter-based search

### benchmark.py (35 tests)
Memory, throughput, and cost estimation.

**Key Features:**
- GPU memory estimation (model, activations, optimizer states)
- Batch size recommendations based on available memory
- Throughput prediction (samples/sec, FLOPs/token)
- Cost analysis (dataset processing, training time/memory)
- Scaling analysis (depth, width, resolution, temporal)
- Optimal config finder with constraints

## Testing

All 110 tests pass with 100% coverage of the three modules.

```bash
# Run all tests
python3 -m pytest tests/test_analysis.py tests/test_configs.py tests/test_benchmark.py -v

# Run specific module tests
python3 -m pytest tests/test_analysis.py -v
python3 -m pytest tests/test_configs.py -v
python3 -m pytest tests/test_benchmark.py -v

# Run with coverage
python3 -m pytest tests/ --cov=vjepa2_enhanced
```

## Design Principles

- **Zero External Dependencies** — Pure Python with only standard library imports
- **Original Files Untouched** — All enhancements in new `vjepa2_enhanced` package
- **Validation Built-In** — Configuration builders validate constraints automatically
- **Deterministic** — All estimations are based on mathematical formulas, no sampling
- **Composable** — Classes work independently but integrate seamlessly

## API Reference

### ViTConfig
```python
ViTConfig(
    img_size: Tuple[int, int] = (224, 224),
    patch_size: int = 16,
    num_frames: int = 1,
    tubelet_size: int = 2,
    in_chans: int = 3,
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    mlp_ratio: float = 4.0,
    use_silu: bool = False,
    wide_silu: bool = True,
    use_rope: bool = False
)

# Properties
.num_patches       # Total tokens (spatial × temporal)
.is_video          # True if num_frames > 1
.head_dim          # embed_dim // num_heads
.mlp_dim           # int(embed_dim * mlp_ratio)
.spatial_patches   # (height_patches, width_patches)
.temporal_patches  # num_frames // tubelet_size
```

### ModelZoo
```python
ModelZoo.list_models()                          # Returns list of model names
ModelZoo.get(name: str) -> ViTConfig            # Get config by name
ModelZoo.get_video_config(name: str, num_frames: int, tubelet_size: int) -> ViTConfig
```

### VideoConfigBuilder
```python
builder = VideoConfigBuilder()
    .set_model_size(name: str)        # Load from ModelZoo (vit_base, vit_large, etc.)
    .set_resolution(h: int, w: int)   # Set image height/width
    .set_frames(frames: int)           # Set num_frames
    .set_tubelet_size(size: int)       # Set temporal patch size
    .set_patch_size(size: int)         # Set spatial patch size
    .enable_rope()                     # Enable Rotary Position Embedding
    .enable_silu()                     # Enable SiLU activation
    .estimate_tokens() -> int          # Preview token count before build
    .build() -> ViTConfig              # Build and validate
```

### MemoryEstimator
```python
estimator = MemoryEstimator()
estimator.estimate_model_memory(config: ViTConfig, dtype_bytes: int = 4) -> Dict
estimator.estimate_activation_memory(config: ViTConfig, batch_size: int = 1, dtype_bytes: int = 4) -> Dict
estimator.estimate_training_memory(config: ViTConfig, batch_size: int = 1, optimizer: str = "adamw", dtype_bytes: int = 4) -> Dict
estimator.recommend_batch_size(config: ViTConfig, available_gb: float, dtype_bytes: int = 4) -> Dict
```

### ThroughputEstimator
```python
estimator = ThroughputEstimator()
estimator.estimate_flops_per_token(config: ViTConfig, include_backward: bool = False) -> float
estimator.estimate_throughput(config: ViTConfig, batch_size: int = 1, gpu_gflops: float = 312.0, efficiency: float = 0.3) -> float
estimator.estimate_video_throughput(config: ViTConfig, batch_size: int = 1) -> Dict
```

## Contributing

Enhancements welcome! Please:
1. Add tests for any new functionality
2. Ensure all tests pass: `pytest tests/ -v`
3. Keep the zero-dependency constraint
4. Document with docstrings and examples

## Credits

**Enhanced by:** Claude Code
**Original Framework:** [V-JEPA 2](https://github.com/facebookresearch/vjepa2) by Meta (Facebook Research)

## License

Same as V-JEPA 2 (Apache 2.0). See LICENSE file.
