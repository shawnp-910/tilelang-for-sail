import argparse
import itertools
import logging

import tilelang.language as T
from tilelang.autotuner import autotune
from tilelang import jit

from utils import print_benchmark_summary

# Configure logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def ref_program(A, B):
    """
    A reference matrix multiplication program, used to compare performance.

    matmul_rs computes C = A @ B with trans_A=True (K-major A) and trans_B=False (K-major B),
    which means A has shape (K, M) and B has shape (K, N), result C is (M, N).
    Internally A is loaded into register (fragment) before MMA.

    Parameters
    ----------
    A : numpy.ndarray
        The matrix with shape (K, M).
    B : numpy.ndarray
        The matrix with shape (K, N).

    Returns
    -------
    np.ndarray
        The result of A.T @ B, shape (M, N).
    """
    return A.T @ B


def get_configs(*args, **kwargs):
    """
    Generate a list of configuration dictionaries that will be used for tuning.

    Returns
    -------
    list of dict
        Each configuration dict includes various block sizes, pipeline stages,
        thread numbers, and other parameters to explore during autotuning.
    """
    iter_params = dict(
        block_M=[64, 128, 256],
        block_N=[64, 128, 256],
        block_K=[32, 64],
        num_stages=[0, 1, 2, 3],
        thread_num=[128, 256],
    )
    return [{k: v for k, v in zip(iter_params, values)} for values in itertools.product(*iter_params.values())]


@autotune(
    configs=get_configs,
    warmup=10,
    rep=100,
    ref_prog=ref_program,
)
@jit(
    out_idx=[2],
)
def matmul(
    M,
    N,
    K,
    in_dtype=T.float16,
    out_dtype=T.float16,
    accum_dtype=T.float32,
    block_M=None,
    block_N=None,
    block_K=None,
    num_stages=None,
    thread_num=None,
):
    """
    Create an autotuned register-source matrix multiplication kernel for matrices of shape:
      - A: (K, M)   -- trans_A=True, K-major
      - B: (K, N)   -- trans_B=False, K-major
      - C: (M, N)

    A is loaded via shared memory into register (fragment) before MMA,
    which is called "register source" for the A operand.
    B remains in shared memory ("shared source").

    Returns
    -------
    (best_latency, best_config, ref_latency)
        best_latency : float
            The best latency found among the tuned configurations.
        best_config : dict
            The parameter configuration that yielded best_latency.
        ref_latency : float
            The baseline latency of the reference program (for computing speedup).
    """
    # Provide concrete defaults so the kernel can be elaborated (e.g. for
    # cache-key / validation TIR generation by the autotuner) before the
    # actual tunable values are supplied. These are overridden by autotune.
    block_M = block_M or 64
    block_N = block_N or 64
    block_K = block_K or 32
    num_stages = num_stages if num_stages is not None else 1
    thread_num = thread_num or 128

    trans_A = True
    trans_B = False

    A_shape = (K, M) if trans_A else (M, K)
    B_shape = (N, K) if trans_B else (K, N)
    A_shared_shape = (block_K, block_M) if trans_A else (block_M, block_K)
    B_shared_shape = (block_N, block_K) if trans_B else (block_K, block_N)

    @T.prim_func
    def main(
        A: T.Tensor(A_shape, in_dtype),
        B: T.Tensor(B_shape, in_dtype),
        C: T.Tensor((M, N), out_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=thread_num) as (bx, by):
            A_shared = T.alloc_shared(A_shared_shape, in_dtype, scope="shared")
            A_local = T.alloc_fragment(A_shared_shape, in_dtype)
            B_shared = T.alloc_shared(B_shared_shape, in_dtype, scope="shared")
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[k * block_K, by * block_M], A_shared)
                T.copy(A_shared, A_local)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_local, B_shared, C_local, trans_A, trans_B)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autotuned Register-Source MatMul Benchmark")
    parser.add_argument("--m", type=int, default=16384, help="Matrix dimension M")
    parser.add_argument("--n", type=int, default=16384, help="Matrix dimension N")
    parser.add_argument("--k", type=int, default=16384, help="Matrix dimension K")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "int8"], help="Input data type")
    args = parser.parse_args()

    M, N, K = args.m, args.n, args.k
    in_dtype = T.dtype(args.dtype)
    out_dtype = T.float32 if in_dtype == T.int8 else T.float16
    accum_dtype = T.float32

    # Compute total floating-point operations
    total_flops = 2 * M * N * K

    # Run autotuning
    best_result = matmul(M, N, K, in_dtype, out_dtype, accum_dtype)
    best_latency = best_result.latency
    best_config = best_result.config
    ref_latency = best_result.ref_latency

    # Print benchmark results
    tilelang_tflops = total_flops / best_latency * 1e-9
    ref_tflops = total_flops / ref_latency * 1e-9 if ref_latency is not None else 0.0
    print_benchmark_summary(
        "MatMul RS",
        f"M={M}, N={N}, K={K}",
        best_latency,
        tilelang_tflops,
        ref_latency if ref_latency is not None else 0.0,
        ref_tflops,
        "Reference",
        best_config,
    )
