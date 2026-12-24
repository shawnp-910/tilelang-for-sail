# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

# PPU variant of testing/python/layout/test_tilelang_layout_inference_z3_context.py.
# Same test bodies and assertions; only the dialect, the device gate and the compile
# target are switched to PPU.  1 case(s) measured green on both boards.
import torch

import tilelang
import tilelang.ppu.language as T
import tilelang.testing
from tilelang.autotuner.grouped_compile import compile_grouped_unit_tvm_ffi
from tilelang.autotuner.param import CompileArgs
from tilelang.backend.target import determine_target


def _make_grouped_output_kernel(size: int):
    @T.prim_func
    def kernel(A, B):
        A: T.Tensor[[size], T.float32]
        B: T.Tensor[[size], T.float32]
        with T.Kernel(1, threads=1):
            for i in T.serial(size):
                B[i] = A[i] + 1.0

    return kernel


@tilelang.testing.requires_ppu
def test_grouped_tvm_ffi_manual_out_idx_uses_callee_allocation():
    unit_items = [(0, {"size": 17}), (1, {"size": 23})]
    compile_args = CompileArgs(
        out_idx=[1],
        execution_backend="tvm_ffi",
        target=determine_target("ppu", return_object=True),
    )

    results = compile_grouped_unit_tvm_ffi(
        unit_items=unit_items,
        compile_args=compile_args,
        elaborate_func=_make_grouped_output_kernel,
    )

    assert len(results) == len(unit_items)
    for _, config, kernel, error in results:
        if error is not None:
            raise error
        assert kernel is not None
        assert kernel.adapter._ffi_callee_allocated_output_abi
        value = torch.arange(config["size"], dtype=torch.float32, device="cuda")
        torch.testing.assert_close(kernel(value), value + 1.0)


if __name__ == "__main__":
    tilelang.testing.main()
