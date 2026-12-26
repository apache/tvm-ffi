<!--- Licensed to the Apache Software Foundation (ASF) under one -->
<!--- or more contributor license agreements.  See the NOTICE file -->
<!--- distributed with this work for additional information -->
<!--- regarding copyright ownership.  The ASF licenses this file -->
<!--- to you under the Apache License, Version 2.0 (the -->
<!--- "License"); you may not use this file except in compliance -->
<!--- with the License.  You may obtain a copy of the License at -->

<!---   http://www.apache.org/licenses/LICENSE-2.0 -->

<!--- Unless required by applicable law or agreed to in writing, -->
<!--- software distributed under the License is distributed on an -->
<!--- "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY -->
<!--- KIND, either express or implied.  See the License for the -->
<!--- specific language governing permissions and limitations -->
<!--- under the License. -->

# TVM-FFI OrcJIT

A Python package that enables dynamic loading of compiled object files (`.o`)
using LLVM ORC JIT v2, providing a flexible JIT execution environment for
TVM-FFI exported functions.

## Features

- **JIT Execution**: Load and execute compiled object files at runtime using LLVM's ORC JIT v2
- **High-Level Loading**: `default_session().load_module(...)` mirrors `tvm_ffi.load_module`, returning a plain `tvm_ffi.Module`
- **Unified Input**: Load from a file path, in-memory object bytes, or a list mixing both
- **Shared Session**: A process-wide session so callers share process-symbol resolution and the Linux slab pool while loaded modules remain isolated
- **Symbol Isolation**: Separate `load_module` calls define independent symbol namespaces, so they can define the same symbol without conflicts
- **Bounded-Range Memory**: A growable Linux slab pool keeps JIT code/data close enough for 32-bit PC-relative relocations and supports explicit drained-slab reclamation
- **Init/Fini Support**: Handles static constructors/destructors across ELF (`.init_array`/`.ctors`), Mach-O (`__mod_init_func`), and COFF (`.CRT$XC*`/`.CRT$XT*`)
- **Cross-Platform**: Linux (x86_64, aarch64), macOS (arm64), Windows (AMD64, ARM64)
- **Multi-Compiler**: Tested with LLVM Clang, GCC, Apple Clang, MSVC, and clang-cl
- **TVM-FFI Integration**: Seamlessly works with TVM-FFI's stable C ABI
- **Python API**: Simple Pythonic interface for JIT compilation and execution

## Supported Platforms and Compilers

Object files compiled with any of the following compiler/platform combinations
can be loaded and executed by the ORC JIT:

| Platform | Compilers | C | C++ |
| -------- | --------- | :-: | :-: |
| Linux (x86_64, aarch64) | LLVM Clang, GCC | yes | yes |
| macOS (arm64) | LLVM Clang, Apple Clang | yes | yes |
| Windows (AMD64, ARM64) | LLVM Clang, MSVC, clang-cl | yes | no |

Windows is C-only across all compilers. C++ objects compiled with
`TVM_FFI_DLL_EXPORT_TYPED_FUNC` use `try`/`catch` (via `TVM_FFI_SAFE_CALL_BEGIN/END`),
which requires Itanium exception ABI symbols (`__cxa_begin_catch`,
`__gxx_personality_v0`, etc.) that the MSVC-built host process cannot provide.
Pure C objects using the `TVMFFISafeCallType` ABI work on all platforms.

Windows ARM64 uses LLVM's `RTDyldObjectLinkingLayer` because LLVM 23.1.1
does not implement COFF/AArch64 in JITLink. RuntimeDyld handles ARM64 relocations,
long-branch stubs, and DLL-import slots; the addon preserves `.CRT$XC*` / `.CRT$XT*`
constructor/destructor handling. Windows AMD64 continues to use JITLink.

## Installation

### Install from PyPI

```bash
pip install apache-tvm-ffi apache-tvm_ffi_orcjit
```

### Build from Source

#### Prerequisites

- Python 3.10+, CMake 3.24+, C++20 compiler

The build automatically installs [mlc-llvm-static](https://pypi.org/project/mlc-llvm-static/)
from PyPI. It supplies LLVM 23.1.1, static zlib/zstd, and the Linux ORC runtime.
CMake uses the SDK in the build environment and links its exported static targets.
A separate LLVM installation is not used. The SDK is linked statically and is not a
runtime dependency of the resulting addon wheel.

The base SDK contains the native backend used by ORC JIT.
`mlc-llvm-static-extra-targets` adds cross-compilation backends and is not required
for this addon. Clang and other compilers are separate tools; the SDK does not
include them.

#### Build and install

```bash
git clone --recursive https://github.com/apache/tvm-ffi.git
cd tvm-ffi

# Install tvm-ffi first
pip install -e .

# Build and install the orcjit addon
cd addons/tvm_ffi_orcjit
pip install -e .
```

For a build with `--no-build-isolation`, install the build requirements, including
`mlc-llvm-static==23.1.1.post0`, into the same Python environment first. `LLVM_PREFIX`
and `LLVM_DIR` do not select a different SDK.

On Linux, each `load_module` call follows the same default compiler selection
as `tvm_ffi.cpp.build`: `$CXX`, or `c++` when unset. ORC asks that compiler for
its `libstdc++.so.6` and optional `libstdc++_nonshared.a`, then keeps both local
to the new JITDylib. Discovery is cached, and `load_module(..., cxx="g++-14")`
can select a different toolchain without supplying runtime-library paths.

## Experimental ELF binding

On little-endian Linux AArch64 with glibc 2.36+, an optional auditor packs short
functions from trusted shared libraries when glibc binds a PLT slot.
The regular loader is unchanged. Build the auditor alongside the addon with
`-DTVM_FFI_ORCJIT_BUILD_ELF_AUDIT=ON` or build it independently from this directory.

```bash
cc -std=c11 -O2 -fPIC -shared -Wl,-z,now src/ffi/elf_audit.c -o libtvm_ffi_orcjit_audit.so
TVM_FFI_ORCJIT_LAZY_DSOS=libA.so:libB.so \
  LD_AUDIT="$PWD/libtvm_ffi_orcjit_audit.so" ./app
```

List exact provider basenames separated by colons. The same list applies to
lazy and eager binding. With lazy binding, the first call triggers copying.
With eager binding (including `RTLD_NOW`), glibc binds slots at load time, so
unused functions may also be copied. In both cases glibc stores the returned
address in the caller's usual slot. The auditor needs no function list,
profile, per-call hook, Python or LLVM in the binding callback.
Copies share one aligned 2 MiB region with separate RW and RX views of a memfd.
The original libraries own the data and GOT. The region is independent of
the ORC object allocator and lives until process exit.

Each body must be at most 1 KiB of instructions within a single file-backed
read-execute `PT_LOAD` segment. Internal branches keep their offsets.
Out-of-range calls use a local veneer that loads the original address into
`x16` and branches there. For non-call exits, a bounded scan must first show
that `x16` can be overwritten. Uncertain register use or incompatible landing
instructions on potentially guarded pages cause native fallback. Supported
endings include `ret`, unconditional `b` and a final call reachable by direct
branch back to that instruction in the original body. The auditor adjusts
in-range `adr`, `adrp` and literal references to the original addresses.

At preinit the auditor opens and retains `libgcc_s.so.1` in the application's
namespace. To copy a function with calls it needs that unwinder and an exact
matching frame descriptor (FDE) in the GNU unwind index. It registers a rebased
copy of the frame before returning the entry. It handles DWARF32 `zR`, `zPR`
and `zPLR` frames with relative CFI advances and 32-bit PC-relative code
pointers. For supported C++ frames it rebases references to the original
personality slot and language-specific data area (LSDA). Only ULEB128 call
sites with a verified landing pad in the copy or an explicit PC-relative
base in the original library qualify. Unsupported encodings, displacements
and call-site tables fall back to native code. Leaf copies have no registered
frames or debug information.

For each new PLT root, the auditor checks up to four external `bl` sites for
one same-library callee with a supported FDE. It can copy that callee even
without an exported symbol and redirect calls inside the new root. Discovery
stops after one hop. Other calls retain their original targets. Existing code
and published copies are never patched. Contention, capacity limits and new
bindings after fork fall back to native code.

### Optional non-PLT calls

With `TVM_FFI_ORCJIT_GOT=1`, list **both** the caller and the provider in
`TVM_FFI_ORCJIT_LAZY_DSOS`. The auditor also considers resolved AArch64
`GLOB_DAT` function slots in GNU RELRO. It processes startup objects at
preinit and pending `dlopen` groups at the next audited `dlsym` lookup
(such as a Python extension's initialization symbol). Without a subsequent
lookup these slots stay native. The lookup itself returns the original address.

For example, a caller built with `-fno-plt` may load a function address
with `adrp` and `ldr`, then call it with `blr`. A bounded scan gives these
slots priority. It reads up to 64 KiB per executable segment, starting at
the first 2 MiB region containing a copy source or at the segment start.
It recognizes up to four intervening instructions that preserve the target
register. A match only affects placement order. The auditor verifies the
relocation and resolved target independently and redirects the slot, leaving
the call instructions intact. Other eligible slots can reuse existing copies
and start new copies within a 64 KiB budget per caller library. All copies
share the same 2 MiB limit.

This option temporarily makes individual RELRO data pages writable, restores
read-only protection and aborts if restoration fails. It changes the value
of function pointers read through redirected slots. Leave it off for code
that depends on pointer identity across lookups or disallows permission
changes. Data symbols and ordinary writable function-pointer variables are
excluded.

## Usage

### Basic Example

The high-level API mirrors `tvm_ffi.load_module`: a process-wide shared session
plus a `load_module` that accepts a path, in-memory object bytes, or a list of
either, and returns a plain `tvm_ffi.Module`.

```python
import tvm_ffi_orcjit as oj

# Shared process-wide session (created once, cached).
session = oj.default_session()

# Load a single object file by path.
mod = session.load_module("example.o")

# Call an exported function.
result = mod.add(1, 2)
print(f"Result: {result}")  # Output: Result: 3
```

### Loading Multiple Objects and In-Memory Bytes

Objects passed together are linked into one module (the same way a multi-object
shared library links). Each element may be a path or an object-file image in
memory.

```python
from pathlib import Path

session = oj.default_session()

mod = session.load_module(
    [
        "math_ops.o",                    # path
        Path("kernel.o").read_bytes(),   # in-memory object bytes
    ]
)
result = mod.call_math(10, 20)
```

### Isolated Sessions

`default_session()` is shared across the process. For an isolated symbol
namespace or a tuned memory arena, construct an `ExecutionSession` directly:

```python
from tvm_ffi_orcjit import ExecutionSession

session = ExecutionSession()          # independent LLVM ExecutionSession
mod = session.load_module("impl.o")
```

## Writing Functions for OrcJIT

### C++ (Linux/macOS)

```cpp
#include <tvm/ffi/function.h>

TVM_FFI_DLL_EXPORT_TYPED_FUNC(add, [](int a, int b) {
    return a + b;
});
```

Compile: `clang++ -std=c++20 -fPIC -O2 -c -o example.o example.cc`

### Pure C (all platforms including Windows)

```c
#include <tvm/ffi/c_api.h>

TVM_FFI_DLL_EXPORT int __tvm_ffi_add(
    void* self, const TVMFFIAny* args, int32_t num_args, TVMFFIAny* result) {
  result->type_index = kTVMFFIInt;
  result->v_int64 = args[0].v_int64 + args[1].v_int64;
  return 0;
}
```

Compile: `clang -O2 -c -o example.o example.c`

## How It Works

- **LLJIT**: Built on LLVM's ORC JIT v2 with `ObjectLinkingLayer` (JITLink) for
  all platforms.
- **ELF Lifecycle** (Linux): LLVM 23.1.1+ `ELFNixPlatform` runs ordered
  constructors and destructors through `LLJIT::initialize` / `deinitialize`.
- **InitFiniPlugin** (macOS/Windows): A local `ObjectLinkingLayer::Plugin`
  handles Mach-O `__mod_init_func`/`__mod_term_func` and COFF
  `.CRT$XC*`/`.CRT$XT*` while those ORC platforms remain unsuitable.
- **DLL Import Stubs** (Windows): Custom `DefinitionGenerator` that resolves host
  process symbols from all loaded DLLs and creates `__imp_*` pointer stubs in
  JIT memory, keeping all fixups within PCRel32 range.
- **SEH Stripping** (Windows): `ObjectTransformLayer` strips `.pdata`/`.xdata`
  relocations from COFF objects before JITLink graph building, working around a
  JITLink limitation with COMDAT section symbols.

Refer to [ORCJIT_PRIMER.md](./ORCJIT_PRIMER.md) for background on object files,
linking, LLVM ORC JIT v2, and the addon's architecture.

## Project Structure

```text
tvm_ffi_orcjit/
├── CMakeLists.txt              # Build configuration
├── pyproject.toml              # Python package metadata
├── src/ffi/
│   ├── orcjit_session.cc       # ExecutionSession (LLJIT setup, plugins)
│   ├── orcjit_session.h
│   ├── orcjit_dylib.cc         # JIT dylib module (object loading, symbol lookup)
│   ├── orcjit_dylib.h
│   ├── orcjit_memory_manager.*  # Growable Linux slab pool
│   ├── orcjit_slab.*            # Contiguous-VA allocator and page protection
│   ├── llvm_patches/            # Isolated upstream LLVM workarounds
│   └── orcjit_utils.h          # LLVM error handling utilities
├── python/tvm_ffi_orcjit/
│   ├── __init__.py             # Module exports and library loading
│   └── session.py              # Python ExecutionSession + default_session
├── tests/                      # See tests/README.md
└── examples/quick-start/       # Complete example with CMake
```

## CI

Runs on Linux (x86_64, aarch64), macOS (arm64), Windows (AMD64, ARM64) via
`cibuildwheel`. Each platform builds test objects with multiple compilers
and runs the full test suite. See the `orcjit` job in `.github/workflows/ci_test.yml`.

## Troubleshooting

### "Cannot find global function" error

The shared library wasn't loaded. Reinstall: `pip install --force-reinstall apache-tvm_ffi_orcjit`

### "Duplicate definition of symbol" error

Use separate libraries for different implementations of the same symbol.

### "Symbol not found" error

Ensure functions are exported with TVM-FFI macros (`TVM_FFI_DLL_EXPORT_TYPED_FUNC`
for C++, or `__tvm_ffi_` prefix for C).

### Relocation errors on Windows

MSVC/clang-cl objects must be compiled with `/GS-` to disable buffer security
checks (`__security_cookie`) which are CRT symbols the JIT cannot resolve.

### LLVM SDK discovery failure

Source builds require the pinned `mlc-llvm-static` package in the build
interpreter's environment. Normal isolated builds install it automatically.
For builds with `--no-build-isolation`, install it explicitly:

```bash
pip install mlc-llvm-static==23.1.1
```

### Reclaiming unused JIT memory on Linux

Dropping a module returns its regions to the session's slab pool for reuse. To
return fully drained slabs to the operating system, call
`session.clear_free_slabs()`. The call is synchronized with concurrent JIT work.

## License

Apache License 2.0
