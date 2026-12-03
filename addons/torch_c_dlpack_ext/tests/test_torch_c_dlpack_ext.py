# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file to
# you under the Apache License, Version 2.0 (the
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
"""Tests for an installed torch-c-dlpack-ext wheel.

Run them where ``torch``, ``apache-tvm-ffi`` and the wheel under test are installed.
"""

from __future__ import annotations

import sys
import sysconfig
import threading

import pytest
import torch
import tvm_ffi

try:
    import torch_c_dlpack_ext
except ImportError:
    # The wheel has no library for this torch version, tvm_ffi builds one instead.
    torch_c_dlpack_ext = None


def test_exchange_api_is_available() -> None:
    """Torch, this package or tvm_ffi provides the DLPack exchange API."""
    assert hasattr(torch.Tensor, "__dlpack_c_exchange_api__")


def test_no_library_is_loaded_when_torch_has_the_api() -> None:
    """With the API built into torch the package imports and loads nothing."""
    torch_version = tuple(int(x) for x in torch.__version__.split(".")[:2])
    if torch_version < (2, 10):
        pytest.skip("torch does not provide the DLPack exchange API itself")
    assert torch_c_dlpack_ext is not None
    assert torch_c_dlpack_ext.core._lib is None


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="requires free-threaded Python"
)
def test_gil_stays_disabled() -> None:
    """Importing the packages above does not turn the GIL back on."""
    assert not sys._is_gil_enabled()


def test_round_trip_from_threads() -> None:
    """Exchange tensors with tvm_ffi from several threads at the same time."""
    echo = tvm_ffi.get_global_func("testing.echo")
    num_threads = 8
    num_iterations = 200
    barrier = threading.Barrier(num_threads)
    shared = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    errors: list[BaseException] = []

    def check(source: torch.Tensor) -> None:
        echoed = echo(source)
        assert isinstance(echoed, torch.Tensor)
        assert echoed.data_ptr() == source.data_ptr()
        assert echoed.shape == source.shape
        assert echoed.dtype == source.dtype
        converted = tvm_ffi.from_dlpack(source)
        assert converted.shape == tuple(source.shape)
        assert torch.equal(torch.from_dlpack(converted), source)

    def worker(index: int) -> None:
        try:
            barrier.wait()
            for i in range(num_iterations):
                check(shared)
                check(torch.full((index + 1, 3), i, dtype=torch.int64))
        except BaseException as err:
            errors.append(err)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
