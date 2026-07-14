# SAM 3D Objects for Apple Silicon

Efficient 3D object reconstruction from images on macOS using Metal Performance Shaders (MPS). Meshes are colored on Apple Silicon with **no CUDA** — per-vertex color by default, or a baked UV texture atlas (`--bake`) sourced from the mesh vertex colors or the denser Gaussian appearance field.

**Original Image**
<p align="left">
  <img src="images/shutterstock_stylish_kidsroom_1640806567/image.png" width="600"/>
</p>

<table>
<tr>
<th>Mask</th>
<th>3D Reconstruction</th>
</tr>
<tr>
<td><img src="images/shutterstock_stylish_kidsroom_1640806567/14.png" width="300"/></td>
<td><img src="demo-1.png" width="300"/></td>
</tr>
<tr>
<td><img src="images/shutterstock_stylish_kidsroom_1640806567/0.png" width="300"/></td>
<td><img src="demo-2.png" width="300"/></td>
</tr>
</table>

Using **SAM 3D** by Meta AI:
- [Paper (arXiv)](https://arxiv.org/abs/2511.16624)
- [Official GitHub](https://github.com/facebookresearch/sam-3d-objects)
- [Model Weights (Hugging Face)](https://huggingface.co/facebook/sam-3d-objects)

## Installation

1. **Clone and install dependencies**:
   ```bash
   git clone <this-repo>
   cd Sam3D-MLX
   uv sync
   ```

2. **Download checkpoints** from [Hugging Face](https://huggingface.co/facebook/sam-3d-objects) and place them in `checkpoints/hf/`:
   ```bash
   mkdir -p checkpoints/hf
   # Download pipeline.yaml and all .pt/.safetensors files into checkpoints/hf/
   ```

3. **Configure environment**
   ```fish
   set -x PYTORCH_MPS_HIGH_WATERMARK_RATIO 0.0
   set -x SPARSE_BACKEND mps
   set -x SPARSE_ATTN_BACKEND sdpa
   set -x PYTHONPATH .
   ```

## Usage

```bash
uv run python main.py \
    --image images/shutterstock_stylish_kidsroom_1640806567/image.png \
    --mask-dir images/shutterstock_stylish_kidsroom_1640806567 \
    --mask-index 0 \
    --mesh \
    --output outputs/reconstruction.glb
```

### Key Arguments
| Argument | Description |
|----------|-------------|
| `--image` | Input image path |
| `--mask-dir` / `--mask-index` | SAM-style mask directory and index |
| `--steps` | Diffusion steps (default: 12) |
| `--mesh` | Output a full smooth GLB mesh |
| `--output` | File path for results (.glb, .stl) |
| `--bake` | Bake a UV texture atlas instead of per-vertex color (portable, no CUDA) |
| `--bake-source` | Texture color source: `gaussian` (default, higher fidelity) or `vertex` |
| `--texture-size` | Baked texture edge length in pixels (default: 2048) |

By default the mesh is exported with **per-vertex color** (the mesh decoder already predicts it). Pass `--bake` to instead bake a **UV texture atlas** — either from the vertex colors (`--bake-source vertex`) or, higher fidelity, from the decoded **Gaussian** appearance field (`--bake-source gaussian`, the default). Both bake paths are pure-Python/Metal (xatlas UV unwrap + a software rasterizer + cv2 seam inpaint) — no CUDA. Baking defaults to `--simplify 0.9` because the rasterizer is slow on full-res meshes.

## Structure
```
checkpoints/hf/     # Model weights (download from HuggingFace)
images/             # Example dataset
outputs/            # 3D model results
.cache/             # Intermediate latent files
sam3d_objects/      # Core model logic
```

## What Was Done

This port adapts the original CUDA-based [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) pipeline to run on Apple Silicon:

1. **Removed CUDA dependencies**: Replaced `spconv-cu121`, `xformers`, and other CUDA-specific packages.
2. **[MPS Backend](https://developer.apple.com/metal/pytorch/)**: Rewired model loading and inference to use PyTorch's Metal Performance Shaders backend.
3. **Metal Sparse Convolution**: Custom Metal compute shaders for voxel processing:
   - [`sparse_conv.metal`](sam3d_objects/model/backbone/tdfy_dit/modules/sparse/conv/sparse_conv.metal) — GPU kernels
   - [`conv_metal.py`](sam3d_objects/model/backbone/tdfy_dit/modules/sparse/conv/conv_metal.py) — PyObjC wrapper
4. **Metal Flash Attention**: GPU-accelerated attention for sparse transformers:
   - [`flash_attn.metal`](sam3d_objects/model/backbone/tdfy_dit/modules/sparse/attention/flash_attn.metal) — GPU kernels
   - [`metal_flash_attn.py`](sam3d_objects/model/backbone/tdfy_dit/modules/sparse/attention/metal_flash_attn.py) — Python wrapper
5. **[Low-Memory Pipeline](sam3d_objects/pipeline/inference_pipeline_low_memory.py)**: Sequential model loading to fit within 48GB RAM.
