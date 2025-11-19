from typing import Optional
import torch

from vllm.triton_utils import tl, triton

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 128, 'BLOCK_K': 32}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64,  'BLOCK_K': 32}, num_stages=4, num_warps=4),
    ],
    key=['n_patches', 'out_ch']
)
@triton.jit
def _fused_patch_embed_kernel(
    x_ptr, w_ptr, out_ptr,
    n_patches, k_vector, out_ch,
    stride_x_n, stride_x_k,
    stride_w_k, stride_w_n,
    stride_out_n, stride_out_c,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % n_patches
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % out_ch
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = x_ptr + (offs_am[:, None] * stride_x_n + offs_k[None, :] * stride_x_k)
    b_ptrs = w_ptr + (offs_k[:, None] * stride_w_k + offs_bn[None, :] * stride_w_n)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, k_vector, BLOCK_K):
        mask_a = offs_k[None, :] < (k_vector - k)
        mask_b = offs_k[:, None] < (k_vector - k)

        a = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)

        accumulator += tl.dot(a, b)

        a_ptrs += BLOCK_K * stride_x_k
        b_ptrs += BLOCK_K * stride_w_k

    c = accumulator.to(tl.float16)
    out_ptrs = out_ptr + (offs_am[:, None] * stride_out_n + offs_bn[None, :] * stride_out_c)
    tl.store(out_ptrs, c, mask=(offs_am[:, None] < n_patches) & (offs_bn[None, :] < out_ch))


def apply_fused_patch_embed(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    temporal_patch_size: int = 2,
    patch_size: int = 14
) -> torch.Tensor:
    """
    Fused implementation of Qwen2-VL patch embedding.
    Args:
        hidden_states: [Batch, Channel, Time, Height, Width]
        weight: [Out_Channels, In_Channels, kT, kH, kW] (Standard PyTorch Layout)
    """
    # 1. Prepare Input (The V2 "Copy Tax")
    B, C, T, H, W = hidden_states.shape
    kT, kH, kW = temporal_patch_size, patch_size, patch_size

    # Unfold and make contiguous (Copy Tax)
    x_patches = hidden_states.unfold(2, kT, kT).unfold(3, kH, kH).unfold(4, kW, kW)
    x_patches = x_patches.permute(0, 2, 3, 4, 1, 5, 6, 7).contiguous()
    input_matrix = x_patches.view(-1, C * kT * kH * kW)

    # 2. Prepare Weights (Reshape on the fly - cached by caller ideally, but fast enough here)
    # Note: In the Model file, we will cache this.
    # Here we assume the caller passes the original 5D weight for compatibility
    out_ch = weight.shape[0]
    if weight.ndim == 5:
        weight_matrix = weight.view(out_ch, -1).t().contiguous()
    else:
        weight_matrix = weight # Already processed

    # 3. Kernel Launch
    n_patches = input_matrix.shape[0]
    k_vector = input_matrix.shape[1]

    output = torch.empty((n_patches, out_ch), device=hidden_states.device, dtype=torch.float16)

    grid = lambda META: (
        triton.cdiv(n_patches, META['BLOCK_M']),
        triton.cdiv(out_ch, META['BLOCK_N']),
    )

    _fused_patch_embed_kernel[grid](
        input_matrix, weight_matrix, output,
        n_patches, k_vector, out_ch,
        input_matrix.stride(0), input_matrix.stride(1),
        weight_matrix.stride(0), weight_matrix.stride(1),
        output.stride(0), output.stride(1)
    )

    return output.view(B, -1, out_ch)
