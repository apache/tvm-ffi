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
from __future__ import annotations

import ctypes
import gc
import sys
import threading
from typing import Any

import numpy as np
import pytest
import tvm_ffi
import tvm_ffi.cpp

try:
    import torch
except ImportError:
    torch = None  # ty: ignore[invalid-assignment]

_HAS_TORCH_DLPACK_API = torch is not None and hasattr(torch.Tensor, "__dlpack_c_exchange_api__")


def test_echo() -> None:
    fecho = tvm_ffi.get_global_func("testing.echo")
    assert isinstance(fecho, tvm_ffi.Function)
    # test each type
    assert fecho(None) is None

    # test bool
    bool_result = fecho(True)
    assert isinstance(bool_result, bool)
    assert bool_result is True
    bool_result = fecho(False)
    assert isinstance(bool_result, bool)
    assert bool_result is False

    # test int/float
    assert fecho(1) == 1
    assert fecho(1.2) == 1.2

    # test str
    str_result = fecho("hello")
    assert isinstance(str_result, str)
    assert str_result == "hello"

    # test bytes
    bytes_result = fecho(b"abc")
    assert isinstance(bytes_result, bytes)
    assert bytes_result == b"abc"

    # test dtype
    dtype_result = fecho(tvm_ffi.dtype("float32"))
    assert isinstance(dtype_result, tvm_ffi.dtype)
    assert dtype_result == tvm_ffi.dtype("float32")

    c_dtype_result = fecho(tvm_ffi.core.DataType("float32"))
    assert isinstance(c_dtype_result, tvm_ffi.dtype)
    assert c_dtype_result == tvm_ffi.dtype("float32")

    # test device
    device_result = fecho(tvm_ffi.device("cuda:1"))
    assert isinstance(device_result, tvm_ffi.Device)
    assert device_result.dlpack_device_type() == tvm_ffi.DLDeviceType.kDLCUDA
    assert device_result.index == 1
    assert str(device_result) == "cuda:1"
    assert device_result.__repr__() == "device(type='cuda', index=1)"

    # test c_void_p
    c_void_p_result = fecho(ctypes.c_void_p(0x12345678))
    assert isinstance(c_void_p_result, ctypes.c_void_p)
    assert c_void_p_result.value == 0x12345678

    # test c_void_p for nullptr
    c_void_p_nullptr_result = fecho(ctypes.c_void_p(0))
    c_void_p_nullptr_result is None

    # test function: aka object
    fadd = tvm_ffi.convert(lambda a, b: a + b)
    fadd1 = fecho(fadd)
    assert fadd1(1, 2) == 3
    assert fadd1.same_as(fadd)

    def check_tensor() -> None:
        np_data = np.arange(10, dtype="int32")
        if not hasattr(np_data, "__dlpack__"):
            return
        # test Tensor
        x = tvm_ffi.from_dlpack(np_data)
        assert isinstance(x, tvm_ffi.Tensor)
        tensor_result = fecho(x)
        assert isinstance(tensor_result, tvm_ffi.Tensor)
        assert tensor_result.shape == (10,)
        assert tensor_result.dtype == tvm_ffi.dtype("int32")
        assert tensor_result.device.dlpack_device_type() == tvm_ffi.DLDeviceType.kDLCPU
        assert tensor_result.device.index == 0

    check_tensor()


def test_typed_device_arg_accepts_string() -> None:
    schema_id_device = tvm_ffi.get_global_func("testing.schema_id_device")
    result = schema_id_device("cpu")
    assert isinstance(result, tvm_ffi.Device)
    assert result == tvm_ffi.device("cpu", 0)

    result = schema_id_device("cuda:1")
    assert result == tvm_ffi.device("cuda", 1)


def test_return_raw_str_bytes() -> None:
    assert tvm_ffi.convert(lambda: "hello")() == "hello"
    assert tvm_ffi.convert(lambda: b"hello")() == b"hello"
    assert tvm_ffi.convert(lambda: bytearray(b"hello"))() == b"hello"


def test_string_bytes_passing() -> None:
    fecho = tvm_ffi.get_global_func("testing.echo")
    use_count = tvm_ffi.get_global_func("testing.object_use_count")
    # small string
    assert fecho("hello") == "hello"
    # large string
    x = "hello" * 100
    y = fecho(x)
    assert y == x
    assert y._tvm_ffi_cached_object is not None
    use_count(y) == 1
    # small bytes
    assert fecho(b"hello") == b"hello"
    # large bytes
    x2 = b"hello" * 100
    y2 = fecho(x2)
    assert y2 == x2
    assert y2._tvm_ffi_cached_object is not None
    fecho(y2) == 1


def test_nested_container_passing() -> None:
    # test and make sure our ref counting is correct
    fecho = tvm_ffi.get_global_func("testing.echo")
    use_count = tvm_ffi.get_global_func("testing.object_use_count")
    obj = tvm_ffi.convert((1, 2, 3))
    assert use_count(obj) == 1
    y = fecho([obj, {"a": 1, "b": obj}])
    assert use_count(y) == 1
    assert use_count(obj) == 3
    assert use_count(y[1]) == 2


def test_pyfunc_convert() -> None:
    def add(a: int, b: int) -> int:
        return a + b

    fadd = tvm_ffi.convert(add)
    assert isinstance(fadd, tvm_ffi.Function)
    assert fadd(1, 2) == 3

    def fapply(f: Any, *args: Any) -> Any:
        return f(*args)

    fapply = tvm_ffi.convert(fapply)
    assert fapply(add, 1, 3.3) == 4.3


def test_global_func() -> None:
    @tvm_ffi.register_global_func("mytest.echo")
    def echo(x: Any) -> Any:
        return x

    f = tvm_ffi.get_global_func("mytest.echo")
    assert f.same_as(echo)
    assert f(1) == 1

    assert "mytest.echo" in tvm_ffi.registry.list_global_func_names()

    tvm_ffi.registry.remove_global_func("mytest.echo")
    assert "mytest.echo" not in tvm_ffi.registry.list_global_func_names()
    assert tvm_ffi.get_global_func("mytest.echo", allow_missing=True) is None


def test_rvalue_ref() -> None:
    use_count = tvm_ffi.get_global_func("testing.object_use_count")

    def callback(x: Any, expected_count: int) -> Any:
        # The use count of TVM FFI objects is decremented as part of
        # `ObjectRef.__del__`, which runs when the Python object is
        # destructed.  However, Python object destruction is not
        # deterministic, and even CPython's reference-counting is
        # considered an implementation detail.  Therefore, to ensure
        # correct results from this test, `gc.collect()` must be
        # explicitly called.
        gc.collect()
        assert expected_count == use_count(x)
        return x._move()

    f = tvm_ffi.convert(callback)

    def check0() -> None:
        x = tvm_ffi.convert([1, 2])
        assert use_count(x) == 1
        f(x, 2)
        f(x._move(), 1)
        assert x.__ctypes_handle__().value is None

    def check1() -> None:
        x = tvm_ffi.convert([1, 2])
        assert use_count(x) == 1
        y = f(x, 2)
        f(x._move(), 2)
        assert x.__ctypes_handle__().value is None
        assert y.__ctypes_handle__().value is not None

    check0()
    check1()


def test_echo_with_opaque_object() -> None:
    class MyObject:
        def __init__(self, value: Any) -> None:
            self.value = value

    fecho = tvm_ffi.get_global_func("testing.echo")
    x = MyObject("hello")
    assert sys.getrefcount(x) == 2
    y = fecho(x)
    assert isinstance(y, MyObject)
    assert y is x
    assert sys.getrefcount(x) == 3

    def py_callback(z: Any) -> Any:
        """Python callback with opaque object."""
        assert z is x
        return z

    fcallback = tvm_ffi.convert(py_callback)
    z = fcallback(x)
    assert z is x
    assert sys.getrefcount(x) == 4


def test_function_from_c_symbol() -> None:
    add_one_c_symbol = tvm_ffi.get_global_func("testing.get_add_one_c_symbol")()
    fadd_one = tvm_ffi.Function.__from_extern_c__(add_one_c_symbol)
    assert fadd_one(1) == 2
    assert fadd_one(2) == 3

    with pytest.raises(TypeError):
        fadd_one(None)

    keep_alive = [1, 2, 3]
    base_ref_count = sys.getrefcount(keep_alive)
    fadd_one = tvm_ffi.Function.__from_extern_c__(add_one_c_symbol, keep_alive_object=keep_alive)
    assert fadd_one(1) == 2
    assert fadd_one(2) == 3
    assert sys.getrefcount(keep_alive) == base_ref_count + 1
    fadd_one = None
    assert sys.getrefcount(keep_alive) == base_ref_count


def test_function_from_mlir_packed_safe_call() -> None:
    add_one_c_symbol = tvm_ffi.get_global_func("testing.get_mlir_add_one_c_symbol")()
    fadd_one = tvm_ffi.Function.__from_mlir_packed_safe_call__(add_one_c_symbol)
    assert fadd_one(1) == 2
    assert fadd_one(2) == 3

    keep_alive = [1, 2, 3]
    base_ref_count = sys.getrefcount(keep_alive)
    fadd_one = tvm_ffi.Function.__from_mlir_packed_safe_call__(
        add_one_c_symbol, keep_alive_object=keep_alive
    )

    with pytest.raises(TypeError):
        fadd_one(None)

    assert fadd_one(1) == 2
    assert fadd_one(2) == 3
    assert sys.getrefcount(keep_alive) == base_ref_count + 1
    fadd_one = None
    assert sys.getrefcount(keep_alive) == base_ref_count


def test_function_subclass() -> None:
    class JitFunction:
        def __init__(self, metadata: Any) -> None:
            self.metadata = metadata

    class MyFunction(tvm_ffi.Function, JitFunction):
        def __init__(self, metadata: Any) -> None:
            # Explicitly initialize the mixin. `super()` is not used because `tvm_ffi.Function`
            # is an extension type without a standard `__init__`.
            JitFunction.__init__(self, metadata)

        # When subclassing a Cython cdef class and overriding `__init__`,
        # special methods like `__call__` may not be inherited automatically.
        # This explicit assignment ensures the subclass remains callable.
        __call__ = tvm_ffi.Function.__call__

    f = tvm_ffi.convert(lambda x: x)
    assert isinstance(f, tvm_ffi.Function)
    f_sub = MyFunction(128)
    # move handle from f to f_sub an existing function
    f_sub.__move_handle_from__(f)
    assert isinstance(f_sub, MyFunction)
    assert isinstance(f_sub, JitFunction)
    assert f_sub.metadata == 128

    y: int = f_sub(2)
    assert y == 2
    echo = tvm_ffi.get_global_func("testing.echo")
    fechoed = echo(f_sub)
    assert isinstance(fechoed, tvm_ffi.Function)
    assert fechoed.__chandle__() == f_sub.__chandle__()
    assert fechoed(10) == 10


def test_function_with_opaque_ptr_protocol() -> None:
    class MyObject:
        def __init__(self, value: Any) -> None:
            self.value = value

        def __tvm_ffi_opaque_ptr__(self) -> Any:
            return self.value

    fecho = tvm_ffi.get_global_func("testing.echo")
    x = MyObject(10)
    y = fecho(x)
    assert isinstance(y, ctypes.c_void_p)
    assert y.value == 10


def test_function_with_opaque_ptr_handler() -> None:
    """The setup map converts an exact third-party class to an opaque pointer."""

    class ForeignEvent:
        __slots__ = ("address",)

        def __init__(self, address: int) -> None:
            self.address = address

    handlers = tvm_ffi.core._OPAQUE_PTR_HANDLERS
    handlers[ForeignEvent] = lambda value: value.address
    try:
        fecho = tvm_ffi.get_global_func("testing.echo")
        event = ForeignEvent(0xCAFE)
        result = fecho(event)
        assert isinstance(result, ctypes.c_void_p)
        assert result.value == 0xCAFE
        tvm_ffi.core.TypeSchema.from_annotation(ctypes.c_void_p).check_value(event)
    finally:
        del handlers[ForeignEvent]


def test_function_with_ctypes_pointer() -> None:
    """Typed ctypes._Pointer values convert directly to kTVMFFIOpaquePtr."""
    fecho = tvm_ffi.get_global_func("testing.echo")

    buf = (ctypes.c_int32 * 4)(1, 2, 3, 4)
    ptr = ctypes.cast(buf, ctypes.POINTER(ctypes.c_int32))
    result = fecho(ptr)
    assert isinstance(result, ctypes.c_void_p)
    assert result.value == ctypes.addressof(buf)
    tvm_ffi.core.TypeSchema.from_annotation(ctypes.c_void_p).check_value(ptr)

    null_ptr = ctypes.POINTER(ctypes.c_float)()
    null_result = fecho(null_ptr)
    assert isinstance(null_result, ctypes.c_void_p)
    assert null_result.value is None
    tvm_ffi.core.TypeSchema.from_annotation(ctypes.c_void_p).check_value(null_ptr)

    converted = tvm_ffi.convert(ptr)
    assert isinstance(converted, ctypes.c_void_p)
    assert converted.value == ctypes.addressof(buf)

    # Explicit __tvm_ffi_opaque_ptr__ protocol still takes precedence on subclasses.
    class CustomPtr(ctypes._Pointer):
        _type_ = ctypes.c_int32

        def __tvm_ffi_opaque_ptr__(self) -> int:
            return 0xBEEF

    custom_res = fecho(CustomPtr())
    assert isinstance(custom_res, ctypes.c_void_p)
    assert custom_res.value == 0xBEEF


def test_function_with_memoryview() -> None:
    """1D C-contiguous byte memoryview converts directly to FFI bytes without intermediate copy."""
    fecho = tvm_ffi.get_global_func("testing.echo")
    bytes_schema = tvm_ffi.core.TypeSchema.from_annotation(bytes)

    # Empty, small (<= 7 bytes, SmallBytes), large (> 7 bytes, Bytes), and sliced bytearray views.
    raw_buf = bytearray(b"prefix-0123456789abcdef-suffix")
    for mv, expected in (
        (memoryview(b""), b""),
        (memoryview(b"abc"), b"abc"),
        (memoryview(b"0123456789abcdef"), b"0123456789abcdef"),
        (memoryview(raw_buf)[7:23], b"0123456789abcdef"),
    ):
        out = fecho(mv)
        assert isinstance(out, bytes)
        assert out == expected
        bytes_schema.check_value(mv)
        converted = tvm_ffi.convert(mv)
        assert isinstance(converted, tvm_ffi.core.Bytes)
        assert converted == expected

    # Non-contiguous, multi-dimensional, or multi-byte memoryviews stay opaque in untyped calls
    # and are rejected by TypeSchema(bytes).
    strided = memoryview(b"0123456789")[::2]
    assert fecho(strided) is strided
    with pytest.raises(TypeError):
        bytes_schema.check_value(strided)

    typed_i32 = memoryview(bytearray(16)).cast("I")
    assert fecho(typed_i32) is typed_i32
    with pytest.raises(TypeError):
        bytes_schema.check_value(typed_i32)

    nd_view = memoryview(bytearray(16)).cast("B", (4, 4))
    assert fecho(nd_view) is nd_view
    with pytest.raises(TypeError):
        bytes_schema.check_value(nd_view)

    # Released memoryview raises ValueError on FFI call and TypeError on schema check.
    released = memoryview(bytearray(8))
    released.release()
    with pytest.raises(ValueError, match="released memoryview"):
        fecho(released)
    with pytest.raises(TypeError):
        bytes_schema.check_value(released)


def test_function_with_ctypes_byref_and_scalars() -> None:
    """ctypes.byref and ctypes primitive scalars convert to native FFI values."""
    fecho = tvm_ffi.get_global_func("testing.echo")

    # ctypes.byref (with and without offset) -> opaque pointer.
    buf = (ctypes.c_int32 * 4)(10, 20, 30, 40)
    ref = ctypes.byref(buf)
    ref_off = ctypes.byref(buf, 8)
    out_ref = fecho(ref)
    out_off = fecho(ref_off)
    assert isinstance(out_ref, ctypes.c_void_p) and out_ref.value == ctypes.addressof(buf)
    assert isinstance(out_off, ctypes.c_void_p) and out_off.value == ctypes.addressof(buf) + 8
    ptr_schema = tvm_ffi.core.TypeSchema.from_annotation(ctypes.c_void_p)
    ptr_schema.check_value(ref)
    ptr_schema.check_value(ref_off)
    converted_ref = tvm_ffi.convert(ref)
    assert isinstance(converted_ref, ctypes.c_void_p)
    assert converted_ref.value == ctypes.addressof(buf)

    # ctypes.c_bool -> bool.
    for flag in (True, False):
        cflag = ctypes.c_bool(flag)
        out = fecho(cflag)
        assert type(out) is bool and out is flag
        tvm_ffi.core.TypeSchema.from_annotation(bool).check_value(cflag)
        assert tvm_ffi.convert(cflag) is flag

    # ctypes integer scalars -> int (including uint64 > INT64_MAX via BigInt).
    int_schema = tvm_ffi.core.TypeSchema.from_annotation(int)
    for cval, expected in (
        (ctypes.c_int8(-7), -7),
        (ctypes.c_uint8(200), 200),
        (ctypes.c_int32(-123456), -123456),
        (ctypes.c_uint32(3_000_000_000), 3_000_000_000),
        (ctypes.c_int64(-(2**62)), -(2**62)),
        (ctypes.c_size_t(4096), 4096),
        (ctypes.c_ssize_t(-4096), -4096),
    ):
        out = fecho(cval)
        assert type(out) is int and out == expected
        int_schema.check_value(cval)
        assert tvm_ffi.convert(cval) == expected

    big_u64 = ctypes.c_uint64(2**63 + 7)
    out_big = fecho(big_u64)
    assert type(out_big) is int and out_big == 2**63 + 7
    assert tvm_ffi.convert(big_u64) == 2**63 + 7

    # ctypes floating-point scalars -> float.
    float_schema = tvm_ffi.core.TypeSchema.from_annotation(float)
    for cfloat, expected_f in (
        (ctypes.c_float(1.5), 1.5),
        (ctypes.c_double(-3.25), -3.25),
    ):
        out_f = fecho(cfloat)
        assert type(out_f) is float and out_f == expected_f
        float_schema.check_value(cfloat)
        assert tvm_ffi.convert(cfloat) == expected_f

    # Non-scalar ctypes types (c_char, Structure) stay opaque Python objects.
    class Point(ctypes.Structure):
        _fields_ = (("x", ctypes.c_int32), ("y", ctypes.c_int32))

    pt = Point(1, 2)
    assert fecho(pt) is pt
    ch = ctypes.c_char(b"a")
    assert fecho(ch) is ch


def test_function_with_high_bit_opaque_ptr() -> None:
    """Opaque pointer and stream setters accept unsigned 64-bit addresses >= 2**63."""
    if ctypes.sizeof(ctypes.c_void_p) < 8:
        pytest.skip("requires 64-bit pointers")

    fecho = tvm_ffi.get_global_func("testing.echo")
    high_addrs = (0x8000_0000_0000_1234, 0xFFFF_FFFF_FFFF_FF00)

    class ProtocolPtr:
        def __init__(self, addr: int) -> None:
            self.addr = addr

        def __tvm_ffi_opaque_ptr__(self) -> int:
            return self.addr

    class StreamPtr:
        def __init__(self, addr: int) -> None:
            self.addr = addr

        def __cuda_stream__(self) -> tuple[int, int]:
            return (0, self.addr)

    class RegisteredPtr:
        def __init__(self, addr: int) -> None:
            self.addr = addr

    handlers = tvm_ffi.core._OPAQUE_PTR_HANDLERS
    handlers[RegisteredPtr] = lambda value: value.addr
    try:
        for addr in high_addrs:
            for obj in (ProtocolPtr(addr), StreamPtr(addr), RegisteredPtr(addr)):
                out = fecho(obj)
                assert isinstance(out, ctypes.c_void_p)
                assert out.value == addr
        with pytest.raises(OverflowError):
            fecho(ProtocolPtr(-1))
        with pytest.raises(OverflowError):
            fecho(RegisteredPtr(-1))
    finally:
        del handlers[RegisteredPtr]


def test_register_opaque_ptr_handler_mro_and_precedence() -> None:
    """register_opaque_ptr_handler matches subclasses via MRO while respecting protocol precedence."""

    class BaseHandle:
        def __init__(self, address: int) -> None:
            self.address = address

    class DerivedHandle(BaseHandle):
        pass

    class OverrideHandle(BaseHandle):
        pass

    class ProtocolOverrideHandle(BaseHandle):
        def __tvm_ffi_opaque_ptr__(self) -> int:
            return 0xBEEF

    with pytest.raises(TypeError):
        tvm_ffi.register_opaque_ptr_handler("not_a_type", lambda x: 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tvm_ffi.register_opaque_ptr_handler(BaseHandle, 123)  # type: ignore[arg-type]

    handlers = tvm_ffi.core._OPAQUE_PTR_HANDLERS
    tvm_ffi.register_opaque_ptr_handler(BaseHandle, lambda value: value.address)
    tvm_ffi.register_opaque_ptr_handler(OverrideHandle, lambda value: value.address + 0x10)
    try:
        fecho = tvm_ffi.get_global_func("testing.echo")
        schema = tvm_ffi.core.TypeSchema.from_annotation(ctypes.c_void_p)

        base = BaseHandle(0x1000)
        derived = DerivedHandle(0x2000)
        override = OverrideHandle(0x3000)
        proto = ProtocolOverrideHandle(0x4000)

        for obj, expected in (
            (base, 0x1000),
            (derived, 0x2000),
            (override, 0x3010),
            (proto, 0xBEEF),
        ):
            res = fecho(obj)
            assert isinstance(res, ctypes.c_void_p)
            assert res.value == expected
            schema.check_value(obj)
            assert tvm_ffi.convert(obj) is obj

        # Subclass MRO resolution is cached per-thread without mutating _OPAQUE_PTR_HANDLERS.
        assert DerivedHandle not in handlers

        # Multi-threaded calls exercise cold factory population and warm TLS handler hits.
        errors: list[BaseException] = []

        def worker(offset: int) -> None:
            try:
                for step in range(4):
                    addr_base = 0x10000 + offset + step
                    addr_derived = 0x20000 + offset + step
                    addr_override = 0x30000 + offset + step
                    assert fecho(BaseHandle(addr_base)).value == addr_base
                    assert fecho(DerivedHandle(addr_derived)).value == addr_derived
                    assert fecho(OverrideHandle(addr_override)).value == addr_override + 0x10
                    assert fecho(ProtocolOverrideHandle(addr_base)).value == 0xBEEF
            except BaseException as err:
                errors.append(err)

        threads = [threading.Thread(target=worker, args=(tid * 0x100,)) for tid in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors
        assert DerivedHandle not in handlers
    finally:
        handlers.pop(BaseHandle, None)
        handlers.pop(OverrideHandle, None)


def test_function_with_dlpack_data_type_protocol() -> None:
    class DLPackDataTypeProtocol:
        def __init__(self, dlpack_data_type: tuple[int, int, int]) -> None:
            self.dlpack_data_type = dlpack_data_type

        def __dlpack_data_type__(self) -> tuple[int, int, int]:
            return self.dlpack_data_type

    dtype = tvm_ffi.dtype("float32")
    fecho = tvm_ffi.get_global_func("testing.echo")
    x = DLPackDataTypeProtocol((dtype.type_code, dtype.bits, dtype.lanes))
    y = fecho(x)
    assert y == dtype
    converted_y = tvm_ffi.convert(x)
    assert converted_y == dtype


def test_function_with_dlpack_device_protocol() -> None:
    device = tvm_ffi.device("cuda:1")

    class DLPackDeviceProtocol:
        def __init__(self, device: tvm_ffi.Device) -> None:
            self.device = device

        def __dlpack_device__(self) -> tuple[int, int]:
            return (self.device.dlpack_device_type(), self.device.index)

    fecho = tvm_ffi.get_global_func("testing.echo")
    x = DLPackDeviceProtocol(device)
    y = fecho(x)
    assert y == device


class _DLPackExporter:
    """Exports a tensor that differs from the scalar value of the classes below."""

    def __dlpack__(self, **kwargs: Any) -> Any:
        return np.array([8, 9]).__dlpack__(**kwargs)

    def __dlpack_device__(self) -> Any:
        return (1, 0)


class _ExportingInt(np.int64):
    __dlpack__ = _DLPackExporter.__dlpack__
    __dlpack_device__ = _DLPackExporter.__dlpack_device__


class _ExportingMixinInt(_DLPackExporter, np.int64):
    pass


class _ExportingStr(np.str_):
    __dlpack__ = _DLPackExporter.__dlpack__
    __dlpack_device__ = _DLPackExporter.__dlpack_device__


class _ExportingVoid(np.void):
    __dlpack__ = _DLPackExporter.__dlpack__
    __dlpack_device__ = _DLPackExporter.__dlpack_device__


class _DeviceOnlyInt(np.int64):
    __dlpack_device__ = _DLPackExporter.__dlpack_device__


class _ExchangeAPIScalar(np.generic, tvm_ffi.core.DLTensorTestWrapper):
    """Inherits NumPy's ``__dlpack__``, but exports through ``__dlpack_c_exchange_api__``."""

    def __new__(cls, *_args: Any) -> Any:
        return tvm_ffi.core.DLTensorTestWrapper.__new__(cls)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.int8(-3), -3),
        (np.int64(3), 3),
        (np.uint64(2**63 + 7), 2**63 + 7),
        (np.float16(1.5), 1.5),
        (np.float32(1.5), 1.5),
        (np.float64(1.5), 1.5),
        (np.str_("abc"), "abc"),
        (np.bytes_(b"abc"), b"abc"),
        (_DeviceOnlyInt(3), 3),
    ],
)
def test_numpy_scalar_passing(value: Any, expected: Any) -> None:
    """NumPy scalars are not tensors, even though NumPy 2.6 gives them ``__dlpack__``."""
    fecho = tvm_ffi.get_global_func("testing.echo")
    for result in (
        fecho(value),
        tvm_ffi.Array([value])[0],
        tvm_ffi.Map({"key": value})["key"],
        tvm_ffi.convert(lambda: value)(),
    ):
        assert isinstance(result, type(expected))
        assert result == expected
    assert not isinstance(tvm_ffi.convert(value), tvm_ffi.Tensor)


@pytest.mark.parametrize(
    "value",
    [
        np.bool_(True),
        np.complex64(1 + 2j),
        np.datetime64("2026-01-01"),
        np.void(b"abc"),
    ],
)
def test_numpy_scalar_without_ffi_type_stays_opaque(value: Any) -> None:
    fecho = tvm_ffi.get_global_func("testing.echo")
    assert fecho(value) is value
    converted = tvm_ffi.convert(value)
    if isinstance(value, np.number):
        assert converted is value
    else:
        assert isinstance(converted, tvm_ffi.core.OpaquePyObject)


@pytest.mark.parametrize(
    "value",
    [
        _ExportingInt(3),
        _ExportingMixinInt(3),
        _ExportingStr("abc"),
        # np.void(...) never returns a subclass instance, indexing an array does
        np.zeros(1, dtype=np.dtype((_ExportingVoid, "V2")))[0],
        _ExchangeAPIScalar(tvm_ffi.from_dlpack(np.array([8, 9]))),
    ],
    ids=lambda value: type(value).__name__,
)
def test_numpy_scalar_subclass_exporting_dlpack(value: Any) -> None:
    """A scalar subclass that declares its own export is still a tensor."""
    fecho = tvm_ffi.get_global_func("testing.echo")
    results = [fecho(value), tvm_ffi.Array([value])[0], tvm_ffi.convert(lambda: value)()]
    if isinstance(value, (np.number, str)):
        # convert keeps numbers and strings ahead of the DLPack protocol
        assert not isinstance(tvm_ffi.convert(value), tvm_ffi.Tensor)
    else:
        results.append(tvm_ffi.convert(value))
    for result in results:
        assert isinstance(result, tvm_ffi.Tensor)
        assert np.from_dlpack(result).tolist() == [8, 9]


def test_numpy_zero_dim_array_passing() -> None:
    fecho = tvm_ffi.get_global_func("testing.echo")
    for value in (np.array(3), np.array(1.5, dtype="float32")):
        for result in (fecho(value), tvm_ffi.convert(value)):
            assert isinstance(result, tvm_ffi.Tensor)
            assert result.shape == ()
            assert np.from_dlpack(result) == value


def test_integral_float_variants_passing() -> None:
    fecho = tvm_ffi.get_global_func("testing.echo")
    y = fecho(np.int32(1))
    assert isinstance(y, int)
    assert y == 1

    y = fecho(np.float64(2.0))
    assert isinstance(y, float)
    assert y == 2.0

    class IntProtocol:
        def __init__(self, value: int) -> None:
            self.value = value

        def __tvm_ffi_int__(self) -> int:
            return self.value

    y = fecho(IntProtocol(10))
    assert isinstance(y, int)
    assert y == 10

    class FloatProtocol:
        def __init__(self, value: float) -> None:
            self.value = value

        def __tvm_ffi_float__(self) -> float:
            return self.value

    y = fecho(FloatProtocol(10))
    assert isinstance(y, float)
    assert y == 10


def test_function_with_value_protocol() -> None:
    class ValueProtocol:
        def __init__(self, value: Any) -> None:
            self.value = value

        def __tvm_ffi_value__(self) -> Any:
            return self.value

    fecho = tvm_ffi.get_global_func("testing.echo")
    assert fecho(ValueProtocol(10)) == 10
    assert tuple(fecho(ValueProtocol([1, 2, 3]))) == (1, 2, 3)
    assert tuple(fecho(ValueProtocol([1, 2, ValueProtocol(3)]))) == (1, 2, 3)
    nested_value_protocol = ValueProtocol(ValueProtocol(ValueProtocol(10)))
    assert fecho(nested_value_protocol) == 10

    nested_value_protocol = ValueProtocol([ValueProtocol(1), ValueProtocol(2), ValueProtocol(3)])
    assert tuple(fecho(nested_value_protocol)) == (1, 2, 3)


def test_convert_func_tensor_cls_missing_attribute() -> None:
    """Passing a class without __dlpack_c_exchange_api__ raises TypeError."""

    class DummyTensor:
        pass

    with pytest.raises(TypeError, match="__dlpack_c_exchange_api__"):
        tvm_ffi.convert_func(lambda x: x, tensor_cls=DummyTensor)

    with pytest.raises(TypeError, match="__dlpack_c_exchange_api__"):
        tvm_ffi.convert_func(lambda x: x, tensor_cls=object)


def test_convert_func_raises_propagates() -> None:
    """An exception raised inside the callback propagates out to the caller."""

    def raises(x: int) -> None:
        raise ValueError(f"boom {x}")

    f = tvm_ffi.convert_func(raises)
    with pytest.raises(ValueError, match="boom 42"):
        f(42)


@pytest.mark.skipif(
    not _HAS_TORCH_DLPACK_API,
    reason="torch.Tensor.__dlpack_c_exchange_api__ not available",
)
def test_convert_func_with_torch_tensor_cls() -> None:
    """tensor_cls=torch.Tensor delivers torch.Tensor instances to the callback.

    Asserts the type *inside* the callback (which runs on the C++ -> Python
    side of the FFI boundary) — the return value's Python type depends on
    the outer caller's conversion path, so we verify shape survives the
    round-trip rather than isinstance on the return.
    """
    assert torch is not None
    torch_mod = torch
    calls = 0

    def callback(a: Any, b: Any, c: Any) -> Any:
        nonlocal calls
        calls += 1
        assert isinstance(a, torch_mod.Tensor)
        assert isinstance(b, torch_mod.Tensor)
        assert isinstance(c, torch_mod.Tensor)
        assert list(a.shape) == [2]
        assert list(b.shape) == [3]
        assert list(c.shape) == [4]
        return b

    f = tvm_ffi.convert_func(callback, tensor_cls=torch_mod.Tensor)
    a = torch_mod.zeros(2)
    b = torch_mod.ones(3)
    c = torch_mod.full((4,), 2.0)
    out = f(a, b, c)
    assert calls == 1
    assert tuple(out.shape) == (3,)


def test_callback_rawstr_and_bytearrayptr_args() -> None:
    """Regression: C++ -> Python callback with kTVMFFIRawStr / kTVMFFIByteArrayPtr args.

    When C++ invokes a Python callback with non-owning RawStr or ByteArrayPtr
    arg shapes, the callback arg setter must materialise a Python str / bytes
    directly rather than hitting the ``raise ValueError`` guard that formerly
    existed in ``TVMFFICyCallbackArgSetterFactory``.

    Two trampolines are compiled via cpp.load_inline:
    - ``invoke_with_raw_str(callback)``    — calls ``callback("hello rawstr")``
      using a C-string literal, which the TypeTraits pack as kTVMFFIRawStr.
    - ``invoke_with_byte_array_ptr(callback)`` — calls ``callback(&byte_arr)``
      where ``byte_arr`` is a ``TVMFFIByteArray`` on the stack, packed as
      kTVMFFIByteArrayPtr.
    """
    mod = tvm_ffi.cpp.load_inline(
        name="test_callback_rawstr_bytearrayptr",
        cpp_sources=r"""
            void invoke_with_raw_str(tvm::ffi::Function callback) {
              // Passing a string literal packs as kTVMFFIRawStr (const char* TypeTraits).
              callback("hello rawstr");
            }

            void invoke_with_byte_array_ptr(tvm::ffi::Function callback) {
              // Passing a TVMFFIByteArray* packs as kTVMFFIByteArrayPtr.
              static const char kData[] = "hello bytearrayptr";
              TVMFFIByteArray byte_arr{kData, sizeof(kData) - 1};
              callback(&byte_arr);
            }
        """,
        functions=["invoke_with_raw_str", "invoke_with_byte_array_ptr"],
    )

    # --- kTVMFFIRawStr path ---
    str_received: list[Any] = []
    str_cb = tvm_ffi.convert(str_received.append)
    mod.invoke_with_raw_str(str_cb)
    assert len(str_received) == 1
    assert isinstance(str_received[0], str), f"expected str, got {type(str_received[0])}"
    assert str_received[0] == "hello rawstr"

    # --- kTVMFFIByteArrayPtr path ---
    bytes_received: list[Any] = []
    bytes_cb = tvm_ffi.convert(bytes_received.append)
    mod.invoke_with_byte_array_ptr(bytes_cb)
    assert len(bytes_received) == 1
    assert isinstance(bytes_received[0], bytes), f"expected bytes, got {type(bytes_received[0])}"
    assert bytes_received[0] == b"hello bytearrayptr"
