# Metal Sparse Convolution Backend for SAM-3D
# Uses PyObjC to interface with Metal compute shaders
#
# Provides 5-10x speedup over naive PyTorch gather/scatter implementation

import os
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, Dict
import math
from pathlib import Path

__all__ = [
    'MetalSparseConvTensor',
    'MetalSubMConv3d',
    'MetalSparseConv3d',
    'is_metal_available',
]

# ============================================================================
# METAL FRAMEWORK INITIALIZATION
# ============================================================================

_metal_device = None
_metal_library = None
_metal_command_queue = None
_metal_functions = {}

def is_metal_available() -> bool:
    """Check if Metal is available and initialized."""
    try:
        _ensure_metal_initialized()
        return _metal_device is not None
    except Exception:
        return False

def _ensure_metal_initialized():
    """Lazy initialization of Metal framework."""
    global _metal_device, _metal_library, _metal_command_queue, _metal_functions
    
    if _metal_device is not None:
        return
    
    try:
        import Metal
        import objc
        
        # Get default GPU device
        _metal_device = Metal.MTLCreateSystemDefaultDevice()
        if _metal_device is None:
            raise RuntimeError("No Metal GPU device found")
        
        # Load compiled shader library
        shader_path = Path(__file__).parent / "sparse_conv.metal"
        if not shader_path.exists():
            raise FileNotFoundError(f"Metal shader not found: {shader_path}")
        
        # Compile Metal source
        source = shader_path.read_text()
        options = Metal.MTLCompileOptions.alloc().init()
        library, error = _metal_device.newLibraryWithSource_options_error_(
            source, options, None
        )
        if error:
            raise RuntimeError(f"Metal compilation error: {error}")
        _metal_library = library
        
        # Create command queue
        _metal_command_queue = _metal_device.newCommandQueue()
        
        # Get kernel functions
        for kernel_name in ["build_hash_table", "sparse_conv3x3x3_subm", 
                           "sparse_conv3x3x3_strided", "sparse_linear"]:
            fn = _metal_library.newFunctionWithName_(kernel_name)
            if fn is None:
                raise RuntimeError(f"Kernel '{kernel_name}' not found in shader")
            
            pipeline, error = _metal_device.newComputePipelineStateWithFunction_error_(
                fn, None
            )
            if error:
                raise RuntimeError(f"Pipeline creation error for {kernel_name}: {error}")
            _metal_functions[kernel_name] = pipeline
        
        print(f"[METAL] Initialized with device: {_metal_device.name()}")
        
    except ImportError:
        raise ImportError(
            "PyObjC Metal framework not found. Install with: pip install pyobjc-framework-Metal"
        )

def _numpy_to_metal_buffer(arr: np.ndarray, options=0):
    """Create a Metal buffer from a numpy array."""
    import Metal
    
    _ensure_metal_initialized()
    
    # Ensure contiguous C array
    arr = np.ascontiguousarray(arr)

    # Create buffer
    buffer = _metal_device.newBufferWithBytes_length_options_(
        arr.tobytes(),
        arr.nbytes,
        options
    )
    if buffer is None:
        raise RuntimeError(
            f"Metal buffer allocation failed ({arr.nbytes} bytes) — likely out of memory"
        )
    return buffer

def _metal_buffer_to_numpy(buffer, dtype, shape):
    """Read a Metal buffer back to numpy."""
    # PyObjC returns an objc.varlist from MTLBuffer.contents(); as_buffer()
    # exposes it as a memoryview over the shared-storage buffer.
    # (Deriving a raw pointer from the varlist object is NOT possible — e.g.
    # id(contents) is the address of the Python wrapper, not the buffer —
    # and previously caused garbage/NaN reads.)
    mv = buffer.contents().as_buffer(buffer.length())
    size = int(np.prod(shape))
    arr = np.frombuffer(mv, dtype=np.float32, count=size).copy()
    return arr.reshape(shape).astype(dtype)

# ============================================================================
# SPARSE TENSOR CLASS
# ============================================================================

class MetalSparseConvTensor:
    """
    Sparse tensor for Metal-accelerated sparse convolution.
    Compatible with existing MPSSparseConvTensor API.
    """
    def __init__(
        self,
        features: torch.Tensor,
        indices: torch.Tensor,
        spatial_shape: Tuple[int, int, int],
        batch_size: int = 1,
    ):
        # Keep tensors on MPS for compatibility, but we'll convert for Metal kernels
        self._features = features.contiguous()
        self.indices = indices.contiguous()
        self.spatial_shape = spatial_shape
        self.batch_size = batch_size
        self._indice_dict: Dict[str, torch.Tensor] = {}
        
        # Cached Metal buffers (lazy creation)
        self._metal_features_buffer = None
        self._metal_indices_buffer = None
        self._metal_hash_table = None
    
    @property
    def features(self):
        return self._features
    
    @features.setter
    def features(self, value):
        self._features = value.contiguous()
        self._metal_features_buffer = None  # Invalidate cache
    
    @property
    def device(self):
        return self._features.device
    
    def replace_feature(self, new_features: torch.Tensor) -> 'MetalSparseConvTensor':
        return MetalSparseConvTensor(
            new_features, self.indices, self.spatial_shape, self.batch_size
        )
    
    def _get_metal_hash_table(self):
        """Build or return cached hash table."""
        if self._metal_hash_table is not None:
            return self._metal_hash_table
        
        # Build hash table using Metal kernel
        self._metal_hash_table = _build_hash_table_metal(
            self.indices.cpu().numpy().astype(np.int32),
            self.spatial_shape,
            self.batch_size
        )
        return self._metal_hash_table

# ============================================================================
# METAL KERNEL EXECUTION
# ============================================================================

def _build_hash_table_metal(coords: np.ndarray, spatial_shape: Tuple[int, int, int], 
                            batch_size: int) -> 'objc':
    """Build spatial hash table using Metal kernel."""
    import Metal
    import objc

    _ensure_metal_initialized()

    with objc.autorelease_pool():
        return _build_hash_table_metal_impl(coords, spatial_shape, batch_size)


def _build_hash_table_metal_impl(coords, spatial_shape, batch_size):
    import Metal

    N = coords.shape[0]
    D, H, W = spatial_shape
    table_size = batch_size * D * H * W
    
    # Create buffers
    coords_buffer = _numpy_to_metal_buffer(coords.astype(np.int32))
    
    # Initialize hash table with -1 (HASH_EMPTY)
    hash_table = np.full(table_size, -1, dtype=np.int32)
    hash_table_buffer = _numpy_to_metal_buffer(hash_table)
    
    # Create constant buffers
    n_buffer = _numpy_to_metal_buffer(np.array([N], dtype=np.int32))
    spatial_buffer = _numpy_to_metal_buffer(np.array(spatial_shape, dtype=np.int32))
    table_size_buffer = _numpy_to_metal_buffer(np.array([table_size], dtype=np.int32))
    
    # Create command buffer and encoder
    cmd_buffer = _metal_command_queue.commandBuffer()
    encoder = cmd_buffer.computeCommandEncoder()
    
    # Set pipeline and buffers
    encoder.setComputePipelineState_(_metal_functions["build_hash_table"])
    encoder.setBuffer_offset_atIndex_(coords_buffer, 0, 0)
    encoder.setBuffer_offset_atIndex_(hash_table_buffer, 0, 1)
    encoder.setBuffer_offset_atIndex_(n_buffer, 0, 2)
    encoder.setBuffer_offset_atIndex_(spatial_buffer, 0, 3)
    encoder.setBuffer_offset_atIndex_(table_size_buffer, 0, 4)
    
    # Dispatch threads
    pipeline = _metal_functions["build_hash_table"]
    threads_per_group = min(256, pipeline.maxTotalThreadsPerThreadgroup())
    num_groups = (N + threads_per_group - 1) // threads_per_group
    
    encoder.dispatchThreadgroups_threadsPerThreadgroup_(
        Metal.MTLSize(num_groups, 1, 1),
        Metal.MTLSize(threads_per_group, 1, 1)
    )
    
    encoder.endEncoding()
    cmd_buffer.commit()
    cmd_buffer.waitUntilCompleted()
    
    return hash_table_buffer

def _sparse_conv_metal(
    features: np.ndarray,  # [N, C_in]
    coords: np.ndarray,    # [N, 4]
    weights: np.ndarray,   # [27, C_in, C_out]
    bias: Optional[np.ndarray],  # [C_out] or None
    hash_table_buffer,
    spatial_shape: Tuple[int, int, int],
    table_size: int,
) -> np.ndarray:
    """Execute sparse convolution using Metal kernel."""
    import Metal
    import objc

    _ensure_metal_initialized()

    # Drain autoreleased ObjC objects (command buffers, encoders) per call:
    # without this, thousands of conv calls accumulate deferred releases and
    # add real memory pressure during long stage-2 runs.
    with objc.autorelease_pool():
        return _sparse_conv_metal_impl(
            features, coords, weights, bias, hash_table_buffer, spatial_shape, table_size
        )


def _sparse_conv_metal_impl(
    features, coords, weights, bias, hash_table_buffer, spatial_shape, table_size
):
    import Metal

    N, C_in = features.shape
    C_out = weights.shape[2]
    
    # Create buffers
    features_buffer = _numpy_to_metal_buffer(features.astype(np.float32))
    coords_buffer = _numpy_to_metal_buffer(coords.astype(np.int32))
    weights_buffer = _numpy_to_metal_buffer(weights.astype(np.float32))
    
    if bias is not None:
        bias_buffer = _numpy_to_metal_buffer(bias.astype(np.float32))
        has_bias = 1
    else:
        bias_buffer = _numpy_to_metal_buffer(np.zeros(C_out, dtype=np.float32))
        has_bias = 0
    
    output = np.zeros((N, C_out), dtype=np.float32)
    output_buffer = _numpy_to_metal_buffer(output)
    
    # Constant buffers
    n_buffer = _numpy_to_metal_buffer(np.array([N], dtype=np.int32))
    c_in_buffer = _numpy_to_metal_buffer(np.array([C_in], dtype=np.int32))
    c_out_buffer = _numpy_to_metal_buffer(np.array([C_out], dtype=np.int32))
    spatial_buffer = _numpy_to_metal_buffer(np.array(spatial_shape, dtype=np.int32))
    table_size_buffer = _numpy_to_metal_buffer(np.array([table_size], dtype=np.int32))
    has_bias_buffer = _numpy_to_metal_buffer(np.array([has_bias], dtype=np.int32))
    
    # Create command buffer and encoder
    cmd_buffer = _metal_command_queue.commandBuffer()
    encoder = cmd_buffer.computeCommandEncoder()
    
    # Set pipeline and buffers
    encoder.setComputePipelineState_(_metal_functions["sparse_conv3x3x3_subm"])
    encoder.setBuffer_offset_atIndex_(features_buffer, 0, 0)
    encoder.setBuffer_offset_atIndex_(coords_buffer, 0, 1)
    encoder.setBuffer_offset_atIndex_(weights_buffer, 0, 2)
    encoder.setBuffer_offset_atIndex_(bias_buffer, 0, 3)
    encoder.setBuffer_offset_atIndex_(hash_table_buffer, 0, 4)
    encoder.setBuffer_offset_atIndex_(output_buffer, 0, 5)
    encoder.setBuffer_offset_atIndex_(n_buffer, 0, 6)
    encoder.setBuffer_offset_atIndex_(c_in_buffer, 0, 7)
    encoder.setBuffer_offset_atIndex_(c_out_buffer, 0, 8)
    encoder.setBuffer_offset_atIndex_(spatial_buffer, 0, 9)
    encoder.setBuffer_offset_atIndex_(table_size_buffer, 0, 10)
    encoder.setBuffer_offset_atIndex_(has_bias_buffer, 0, 11)
    
    # Calculate grid dimensions
    # Each thread handles 8 output channels
    num_ch_groups = (C_out + 7) // 8
    
    encoder.dispatchThreadgroups_threadsPerThreadgroup_(
        Metal.MTLSize(N, num_ch_groups, 1),
        Metal.MTLSize(1, 1, 1)  # One thread per (voxel, channel_group)
    )
    
    encoder.endEncoding()
    cmd_buffer.commit()
    cmd_buffer.waitUntilCompleted()

    if cmd_buffer.error() is not None:
        raise RuntimeError(f"Metal sparse conv kernel failed: {cmd_buffer.error()}")

    # Read back results
    output = _metal_buffer_to_numpy(output_buffer, np.float32, (N, C_out))
    return output

# ============================================================================
# CONVOLUTION MODULES
# ============================================================================

class InnerSubMConv(nn.Module):
    """Inner module to hold weights with spconv-compatible layout."""
    def __init__(self, out_channels, kernel_size, in_channels, bias=True):
        super().__init__()
        self.out_channels = out_channels
        # Weight layout matches spconv: [out_channels, kz, ky, kx, in_channels]
        self.weight = nn.Parameter(
            torch.empty(out_channels, kernel_size, kernel_size, kernel_size, in_channels)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)


class MetalSubMConv3d(nn.Module):
    """
    Submanifold Sparse 3D Convolution using Metal compute shaders.
    
    Falls back to MPS implementation if Metal is not available.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
        indice_key: Optional[str] = None,
        dilation: int = 1,
        algo=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.indice_key = indice_key
        
        # Nest weights in 'conv' to match spconv checkpoint structure
        self.conv = InnerSubMConv(out_channels, kernel_size, in_channels, bias)
        
        self._reset_parameters()
        self._use_metal = is_metal_available()
        
        if self._use_metal:
            print(f"[METAL] MetalSubMConv3d: Using Metal acceleration")
    
    def _reset_parameters(self):
        fan_in = self.in_channels * (self.kernel_size ** 3)
        std = math.sqrt(2.0 / fan_in)
        nn.init.normal_(self.conv.weight, 0, std)
    
    def forward(self, x):
        # Handle SparseTensor wrapper
        if hasattr(x, 'data'):
            data = x.data
            is_wrapper = True
        else:
            data = x
            is_wrapper = False
        
        if self._use_metal and isinstance(data, MetalSparseConvTensor):
            output = self._forward_metal(data)
        else:
            output = self._forward_fallback(data)
        
        if is_wrapper:
            return x.replace(output)
        return data.replace_feature(output)
    
    def _forward_1x1(self, data) -> torch.Tensor:
        """1x1x1 submanifold conv is a per-voxel linear layer; run it directly
        in torch on the feature device (no Metal kernel / CPU roundtrip)."""
        features = data.features
        weight = self.conv.weight.to(device=features.device, dtype=features.dtype)
        weight = weight.reshape(self.out_channels, self.in_channels)
        output = features @ weight.t()
        if self.conv.bias is not None:
            output = output + self.conv.bias.to(device=features.device, dtype=features.dtype)
        return output

    def _forward_metal(self, data: MetalSparseConvTensor) -> torch.Tensor:
        """Execute using Metal kernels."""
        if self.kernel_size == 1:
            return self._forward_1x1(data)
        if self.kernel_size != 3:
            # The Metal shader hardcodes 3x3x3 offsets; use the generic path
            return self._forward_fallback(data)

        features = data.features.cpu().numpy().astype(np.float32)
        coords = data.indices.cpu().numpy().astype(np.int32)

        # Reshape weights: [C_out, kz, ky, kx, C_in] -> [K=27, C_in, C_out]
        weight = self.conv.weight.detach().cpu().numpy()  # [C_out, 3, 3, 3, C_in]
        weight = weight.transpose(1, 2, 3, 4, 0)  # [3, 3, 3, C_in, C_out]
        weight = weight.reshape(27, self.in_channels, self.out_channels)
        
        bias = None
        if self.conv.bias is not None:
            bias = self.conv.bias.detach().cpu().numpy()
        
        # Get or build hash table
        hash_table = data._get_metal_hash_table()
        D, H, W = data.spatial_shape
        table_size = data.batch_size * D * H * W
        
        # Execute Metal kernel
        output_np = _sparse_conv_metal(
            features, coords, weight, bias, hash_table, data.spatial_shape, table_size
        )
        
        # Convert back to torch
        output = torch.from_numpy(output_np).to(device=data.device, dtype=data.features.dtype)
        return output
    
    def _forward_fallback(self, data) -> torch.Tensor:
        """Fall back to existing MPS implementation."""
        from .conv_mps import build_neighbor_map
        
        features = data.features
        indices = data.indices
        N, C_in = features.shape
        K = self.kernel_size ** 3
        
        neighbor_indices, neighbor_mask = build_neighbor_map(
            indices, data.spatial_shape, self.kernel_size, data.batch_size
        )
        # Ensure tensors are on same device for indexing
        neighbor_indices = neighbor_indices.to(device=features.device)
        neighbor_mask = neighbor_mask.to(device=features.device)
        
        gathered = features[neighbor_indices]
        gathered = gathered * neighbor_mask.unsqueeze(-1).to(dtype=features.dtype)
        
        weight_reshaped = self.conv.weight.to(device=features.device, dtype=features.dtype)
        weight_reshaped = weight_reshaped.permute(1, 2, 3, 4, 0).reshape(K, self.in_channels, self.out_channels)
        
        output = torch.einsum('nki,kio->no', gathered, weight_reshaped)
        
        if self.conv.bias is not None:
            output = output + self.conv.bias.to(dtype=features.dtype)
        
        return output


class MetalSparseConv3d(nn.Module):
    """
    Sparse 3D Convolution with optional stride using Metal acceleration.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = None,
        dilation: int = 1,
        bias: bool = True,
        indice_key: Optional[str] = None,
        algo=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.indice_key = indice_key
        
        self.use_subm = (stride == 1 and padding is None)
        self.conv = InnerSubMConv(out_channels, kernel_size, in_channels, bias)
        
        self._reset_parameters()
        self._use_metal = is_metal_available()
    
    def _reset_parameters(self):
        fan_in = self.in_channels * (self.kernel_size ** 3)
        std = math.sqrt(2.0 / fan_in)
        nn.init.normal_(self.conv.weight, 0, std)
    
    def forward(self, x):
        if hasattr(x, 'data'):
            data = x.data
            is_wrapper = True
        else:
            data = x
            is_wrapper = False
        
        if self.use_subm:
            # Submanifold conv - reuse MetalSubMConv3d logic
            subm = MetalSubMConv3d(
                self.in_channels, self.out_channels, self.kernel_size,
                bias=self.conv.bias is not None
            )
            subm.conv = self.conv  # Share weights
            return subm(x)
        else:
            # Strided conv - fall back to MPS for now
            from .conv_mps import MPSSparseConv3d
            fallback = MPSSparseConv3d(
                self.in_channels, self.out_channels, self.kernel_size,
                stride=self.stride, bias=self.conv.bias is not None
            )
            fallback.conv = self.conv
            return fallback(x)


# ============================================================================
# TESTING
# ============================================================================

def test_metal_sparse_conv():
    """Test Metal sparse convolution."""
    print("Testing Metal Sparse Convolution...")
    
    if not is_metal_available():
        print("Metal not available, skipping test")
        return
    
    N = 1000
    C_in = 64
    C_out = 128
    spatial_shape = (64, 64, 64)
    
    # Create test data
    indices = torch.randint(0, 64, (N, 4))
    indices[:, 0] = 0  # batch 0
    features = torch.randn(N, C_in)
    
    sparse_tensor = MetalSparseConvTensor(features, indices, spatial_shape, batch_size=1)
    
    conv = MetalSubMConv3d(C_in, C_out, kernel_size=3)
    
    import time
    start = time.time()
    output = conv._forward_metal(sparse_tensor)
    elapsed = time.time() - start
    
    print(f"Input: {N} voxels, {C_in} channels")
    print(f"Output shape: {output.shape}")
    print(f"Time: {elapsed*1000:.2f} ms")
    
    return output


if __name__ == "__main__":
    test_metal_sparse_conv()
