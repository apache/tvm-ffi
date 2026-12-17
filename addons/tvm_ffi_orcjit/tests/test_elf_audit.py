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
"""Exercise eager and lazy ELF binding with real shared objects, independently of LLVM."""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_GUEST = os.environ.get("QEMU_LD_PREFIX")
pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or (platform.machine() != "aarch64" and not _GUEST),
    reason="Requires AArch64 glibc or an AArch64 cross compiler and QEMU_LD_PREFIX",
)

# Inspect the caller's live JUMP_SLOTs independently of the auditor. dlsym must
# still return the original entry. An extra client tests reuse across bindings.
_DRIVER = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <link.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static void* check(const char* path, int flags, char** offsets, int count, int mask) {
  void* h = dlopen(path, flags);
  assert(h);
  struct link_map* map;
  assert(!dlinfo(h, RTLD_DI_LINKMAP, &map));
  int (*run)(int) = dlsym(h, "run");
  int* counter = dlsym(h, "counter");
  const char* names[] = {"bump", "twice", "nested"};
  void* volatile* slots[3];
  void* original[3];
  void* first[3];
  for (int i = 0; i < 3; ++i) {
    slots[i] = (void* volatile*)(map->l_addr + strtoull(offsets[i], NULL, 16));
    original[i] = dlsym(h, names[i]);
    assert(original[i]);
    first[i] = *slots[i];
    if (flags == RTLD_NOW) assert((first[i] != original[i]) == !!(mask & (1 << i)));
    else assert(first[i] != original[i]);
  }
  assert(run(0) == count + 1 && *counter == count + 1);
  assert(*slots[1] == first[1]);  // not called yet
  if (flags == RTLD_LAZY && mask == 7 && !count) {
    // A fork inherits existing copies but must not append to the shared mapping.
    pid_t child = fork();
    assert(child >= 0);
    if (!child) _exit(run(1) == 14 && *slots[1] == original[1] ? 0 : 1);
    int status;
    assert(waitpid(child, &status, 0) == child && status == 0);
  }
  assert(run(1) == 14 && run(2) == 15);
  for (int i = 0; i < 3; ++i) {
    assert(dlsym(h, names[i]) == original[i]);
    assert((*slots[i] != first[i]) == (flags == RTLD_LAZY));
    assert((*slots[i] != original[i]) == !!(mask & (1 << i)));
    first[i] = *slots[i];
  }
  assert(run(0) == count + 2 && *counter == count + 2);
  for (int i = 0; i < 3; ++i) assert(first[i] == *slots[i]);
  printf("%p %p\n", first[0], first[1]);
  return h;
}

int main(int argc, char** argv) {
  assert(argc == 6);
  int flags = atoi(argv[1]) ? RTLD_NOW : RTLD_LAZY;
  int mask = atoi(argv[2]);
  void* a = check("./client.so", flags, argv + 3, 0, mask);
  void* b = check("./second.so", flags, argv + 3, 2, mask);
  dlclose(b);
  dlclose(a);
  dlclose(check("./client.so", flags, argv + 3, 0, mask));
}
"""


@pytest.fixture
def audit(tmp_path: Path) -> Path:
    """Build the standalone auditor for the target runtime."""
    libc, version = platform.libc_ver()
    if not _GUEST and (libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 36)):
        pytest.skip("Requires glibc 2.36+")
    cc = shlex.split(os.environ.get("CC", "cc"))
    path = tmp_path / "audit.so"
    subprocess.run(
        [*cc, "-shared", "-fPIC", "-O2", "-Wl,-z,now", _ROOT / "src/ffi/elf_audit.c", "-o", path],
        check=True,
    )
    return path


@pytest.mark.parametrize("frame_index", [True, False])
def test_elf_audit(tmp_path: Path, audit: Path, frame_index: bool) -> None:
    """Keep the non-leaf native if its unwind index is missing."""
    cc = shlex.split(os.environ.get("CC", "cc"))
    flags = ["-fPIC", "-shared", "-O2", "-Wl,-z,lazy", "-Wl,-rpath,$ORIGIN"]

    def library(name: str, source: str, *args: str) -> None:
        subprocess.run(
            [*cc, *flags, "-x", "c", "-", "-x", "none", *args, "-o", name],
            input=source,
            cwd=tmp_path,
            text=True,
            check=True,
        )

    library("one.so", "int counter; int bump(void) { return ++counter; }")
    library(
        "two.so",
        """
        __attribute__((noinline, section(".extra"))) int twice(int x) { return 2*x; }
        int nested(int x) { return twice(x) + 1; }
    """,
        "-fno-optimize-sibling-calls",
        "-Wl,--section-start=.extra=0x400000",
        "-Wl,--eh-frame-hdr" if frame_index else "-Wl,--no-eh-frame-hdr",
    )
    # The second leaf must exercise a distinct, later executable segment.
    headers = subprocess.check_output(["readelf", "-lW", "two.so"], cwd=tmp_path, text=True)
    rx = [line.split() for line in headers.splitlines() if "LOAD" in line and " R E " in line]
    assert len(rx) >= 2 and int(rx[-1][2], 16) == 0x400000
    library(
        "client.so",
        """
        extern int bump(void), twice(int), nested(int);
        int run(int i) { return i == 0 ? bump() : i == 1 ? twice(7) : nested(7); }
    """,
        "one.so",
        "two.so",
    )
    shutil.copyfile(tmp_path / "client.so", tmp_path / "second.so")
    subprocess.run(
        [*cc, "-x", "c", "-", "-ldl", "-o", "driver"],
        input=_DRIVER,
        cwd=tmp_path,
        text=True,
        check=True,
    )
    relocations = subprocess.check_output(["readelf", "-rW", "client.so"], cwd=tmp_path, text=True)
    slots = {
        row.split()[4]: row.split()[0]
        for row in relocations.splitlines()
        if "R_AARCH64_JUMP_SLOT" in row
    }
    for libraries, now, mask in [
        ("", False, 0),
        ("xone.so:two.so.1", False, 0),
        ("one.so", False, 1),
        ("one.so", True, 1),
        ("one.so:two.so", True, 7 if frame_index else 3),
        ("one.so:two.so", False, 7 if frame_index else 3),
    ]:
        env = os.environ.copy()
        for variable in ("LD_BIND_NOW", "LD_BIND_NOT", "LD_AUDIT"):
            env.pop(variable, None)
        env["TVM_FFI_ORCJIT_LAZY_DSOS"] = libraries
        command = [
            "./driver",
            str(int(now)),
            str(mask),
            slots["bump"],
            slots["twice"],
            slots["nested"],
        ]
        if _GUEST:
            command = ["qemu-aarch64-static", "-E", f"LD_AUDIT={audit}", *command]
        else:
            env["LD_AUDIT"] = str(audit)
        rows = subprocess.check_output(
            command, cwd=tmp_path, env=env, text=True, timeout=30
        ).splitlines()
        assert rows[0] == rows[1]
        if mask in (3, 7):
            a, b = (int(word, 16) for word in rows[0].split())
            assert a != b and a >> 21 == b >> 21
            assert rows[0] != rows[2]  # dlclose + reload must not reuse old bindings


def test_direct_callee(tmp_path: Path, audit: Path) -> None:
    """Check both copied PCs, one-hop depth, native fallback and C++ unwinding."""
    if _GUEST:
        pytest.skip("Requires native AArch64 C++ runtime")
    cc = shlex.split(os.environ.get("CC", "cc"))
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    # Keep instruction boundaries and unwind rows deterministic. The callback
    # records return addresses independently of the auditor and can throw.
    provider = r"""
    .text
    .macro body name, target
    .globl \name
    .type \name,%function
    \name:
      .cfi_startproc
      tbnz w0, #2, .Lcold
      cbnz w0, 1f
      ret
    1:
      stp x29, x30, [sp, #-16]!
      .cfi_def_cfa_offset 16
      .cfi_offset 29,-16
      .cfi_offset 30,-8
      mov x29, sp
      bl \target
      ldp x29, x30, [sp], #16
      .cfi_def_cfa_offset 0
      .cfi_restore 29
      .cfi_restore 30
      ret
      .cfi_endproc
    .size \name, .-\name
    .endm
    .hidden helper
    .hidden inner
    body audit_step, helper
    body helper, inner
    body inner, callback
    .Lcold:
      mov w0, #33
      ret
    .globl fallback
    .type fallback,%function
    fallback:
      br x1
    .size fallback, .-fallback
    .section .note.GNU-stack,"",%progbits
    """
    catcher = """
    extern "C" int callback(int);
    extern "C" int audit_catcher(int x) {
      try { return callback(x); }
      catch (int v) { return v + 1; }
    }
    """
    client = """
    extern int audit_step(int), fallback(int, int (*)(int)), audit_catcher(int);
    static int identity(int x) {return x;}
    int run(int x) {
      if (x == 3) return audit_catcher(x);
      return x < 0 ? fallback(-x, identity) : audit_step(x);
    }
    """
    driver = r"""
    #include <cassert>
    #include <cstdint>
    #include <dlfcn.h>
    #include <unwind.h>
    static uintptr_t pc[3], throwing_pc;
    static int n;
    static _Unwind_Reason_Code collect(_Unwind_Context* ctx, void*) {
      if (n >= 1 && n <= 3) pc[n-1] = _Unwind_GetIP(ctx);
      ++n;
      return n > 3 ? _URC_END_OF_STACK : _URC_NO_REASON;
    }
    extern "C" int callback(int x) {
      if (x == 3) {
        throwing_pc = (uintptr_t)__builtin_return_address(0);
        throw 42;
      }
      if (x == 2) throw 42;
      n = 0;
      _Unwind_Backtrace(collect, nullptr);
      return 11;
    }
    int main() {
      void* h = dlopen("./client.so", RTLD_NOW);
      assert(h);
      auto run = (int (*)(int))dlsym(h, "run");
      assert(run && run(-5) == 5 && run(0) == 0 && run(4) == 33 && run(1) == 11);
      // Frames above callback are native inner, copied helper, copied audit_step.
      uintptr_t native = (uintptr_t)dlsym(h,"audit_step");
      assert(n == 4 && pc[0] >= native && pc[0] < native+128);
      assert(pc[1] != pc[2] && pc[1] >> 21 == pc[2] >> 21);
      assert(pc[2] < native || pc[2] >= native+128);
      try { run(2); assert(false); } catch (int x) { assert(x == 42); }
      // The catch handler belongs to the copied C++ function itself.
      assert(run(3) == 43 && throwing_pc >> 21 == pc[2] >> 21);
      assert(run(1) == 11);
    }
    """

    def build(compiler: list[str], source: str, *args: str) -> None:
        subprocess.run([*compiler, *args], input=source, text=True, cwd=tmp_path, check=True)

    build(cc, provider, "-c", "-fPIC", "-x", "assembler", "-", "-o", "provider.o")
    build(cxx, catcher, "-shared", "-fPIC", "provider.o", "-x", "c++", "-", "-o", "provider.so")
    build(
        cc,
        client,
        "-shared",
        "-fPIC",
        "-x",
        "c",
        "-",
        "-x",
        "none",
        "provider.so",
        "-Wl,-rpath,$ORIGIN",
        "-o",
        "client.so",
    )
    build(cxx, driver, "-O0", "-rdynamic", "-x", "c++", "-", "-ldl", "-o", "driver")
    env = dict(os.environ, LD_AUDIT=str(audit), TVM_FFI_ORCJIT_LAZY_DSOS="provider.so")
    subprocess.run(["./driver"], env=env, check=True, cwd=tmp_path, timeout=30)


def test_relocation_guards(tmp_path: Path, audit: Path) -> None:
    """Exercise far branches and reject live IP0 and invalid landing pads."""
    if _GUEST:
        pytest.skip("Requires native AArch64 mappings")
    source = r"""
    #include "elf_audit.c"
    #include <assert.h>
    int main(void) {
      // ADRP x0, .; LDR x0, [x0,#1752]; ADD x23,sp,#208; BLR x0
      uint32_t call[] = {0x90000000, 0xf9436c00, 0x910343f7, 0xd63f0000};
      assert(CallSlot(call+3,call) == ((uintptr_t)call & ~(uintptr_t)4095) + 1752);
      assert(!CallSlot(call+3,call+1));  // missing ADRP
      call[2] = 0x910343e0;  // ADD writes x0
      assert(!CallSlot(call+3,call));
      call[2] = 0x14000001;  // control flow
      assert(!CallSlot(call+3,call));
      call[2] = 0xd63f0020;  // BLR x1 may clobber x0
      assert(!CallSlot(call+3,call));
      // A callee-saved register can carry a GOT target across a call.
      uint32_t saved[] = {0x90000013, 0xf9457e73, 0xaa1803e0, 0xd63f0020,
                          0x38766aa1, 0x2a1603e0, 0xd63f0260};
      assert(CallSlot(saved+6,saved) == ((uintptr_t)saved & ~(uintptr_t)4095) + 2808);

      // Two destinations at a low address, outside the direct branch range.
      uint32_t code[] = {0x11000c00, 0xd65f03c0,   // ADD W0,W0,#3; RET
                         0xaa1003e0, 0xd65f03c0};  // MOV X0,X16; RET
      char* page = mmap((void*)0x10000000, sizeof(code), PROT_READ|PROT_WRITE,
                        MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
      assert(page != MAP_FAILED);
      memcpy(page, code, sizeof(code));
      __builtin___clear_cache(page, page + sizeof(code));
      assert(!mprotect(page, sizeof(code), PROT_READ|PROT_EXEC));
      uintptr_t target = (uintptr_t)page;
      Elf64_Phdr ph = {.p_type=PT_LOAD, .p_flags=PF_R|PF_X, .p_filesz=sizeof(code)};
      struct Provider p = {.bias=target, .phdr=&ph, .count=1};
      assert(InitRegion());
      assert((uintptr_t)rx > target + (1 << 27));
      uint32_t* out = (uint32_t*)rw;
      size_t end = 4;
      assert(!ExitBranch(&p,target+8,(uintptr_t)rx,out,&end,0,0));
      assert(end == 4);
      out[0] = 0xa9bf7bfd;  // STP x29,x30,[sp,#-16]!
      assert(ExitBranch(&p,target,(uintptr_t)rx,out,&end,1,1));
      out[2] = 0xa8c17bfd;  // LDP x29,x30,[sp],#16
      out[3] = 0xd65f03c0;
      size_t tail = end++;
      assert(ExitBranch(&p,target,(uintptr_t)rx,out,&end,tail,0));
      __builtin___clear_cache(rw,rw+4*end);
      __builtin___clear_cache(rx,rx+4*end);
      assert(((int (*)(int))rx)(4) == 7);
      assert(((int (*)(int))(rx+4*tail))(5) == 8);

      // One call site at [0,4), with an implicit landing base.
      unsigned char lsda[] = {0xff,0xff,1,4,0,4,4,0};
      p.bias = (uintptr_t)lsda;
      ph.p_flags = PF_R;
      ph.p_filesz = sizeof(lsda);
      assert(CheckLSDA(&p,p.bias,8));
      assert(!CheckLSDA(&p,p.bias,4));  // landing outside copy
      lsda[6] = 3;
      assert(!CheckLSDA(&p,p.bias,8));  // unaligned landing
      lsda[6] = 4;
      --ph.p_filesz;
      assert(!CheckLSDA(&p,p.bias,8));  // truncated call-site table
    }
    """
    cc = shlex.split(os.environ.get("CC", "cc"))
    subprocess.run(
        [*cc, "-I", _ROOT / "src/ffi", "-x", "c", "-", "-o", "far"],
        cwd=tmp_path,
        input=source,
        text=True,
        check=True,
    )
    subprocess.run(["./far"], cwd=tmp_path, check=True, timeout=30)


def test_non_plt_got(tmp_path: Path, audit: Path) -> None:
    """Exercise a real GLOB_DAT call, shared data, opt-in, RELRO and reload."""
    if _GUEST:
        pytest.skip("Requires native AArch64 glibc")
    cc = shlex.split(os.environ.get("CC", "cc"))

    def build(name: str, source: str, *args: str) -> None:
        subprocess.run(
            [*cc, "-O2", "-fPIC", "-x", "c", "-", "-x", "none", *args, "-o", name],
            input=source,
            cwd=tmp_path,
            check=True,
            text=True,
        )

    build(
        "provider.so",
        "int value; int bump(void) { return ++value; }",
        "-shared",
        "-fasynchronous-unwind-tables",
    )
    driver = r"""
    #define _GNU_SOURCE
    #include <assert.h>
    #include <link.h>
    #include <stdlib.h>
    #include <stdio.h>
    int main(int argc, char** argv) {
      for (int pass=0; pass<2; ++pass) {
        void* h = dlopen("./client.so", pass ? RTLD_LAZY : RTLD_NOW);
        assert(h);
        struct link_map* map;
        assert(!dlinfo(h, RTLD_DI_LINKMAP, &map));
        uintptr_t slot = map->l_addr + strtoull(argv[1],NULL,16);
        int (*run)(void) = dlsym(h,"run");
        void* target = *(void**)slot;
        assert((target != dlsym(h,"bump")) == atoi(argv[2]));
        int* value = dlsym(h,"value");
        *value = 10;
        assert(run() == 11 && *value == 11 && *(void**)slot == target);
        FILE* maps = fopen("/proc/self/maps","r");
        char line[512], perm[5];
        unsigned long lo, hi;
        int found = 0;
        while (fgets(line,sizeof(line),maps)) {
          if (sscanf(line,"%lx-%lx %4s",&lo,&hi,perm)==3 && lo<=slot && slot<hi) {
            assert((perm[1]=='w') == atoi(argv[3]));
            found = 1;
          }
        }
        assert(found);
        fclose(maps);
        dlclose(h);
      }
    }
    """
    build("driver", driver, "-ldl")
    for relro in ("relro", "norelro"):
        build(
            "client.so",
            "extern int bump(void); int run(void) { return bump(); }",
            "-shared",
            "-fno-plt",
            "-fno-optimize-sibling-calls",
            "provider.so",
            "-Wl,-rpath,$ORIGIN",
            f"-Wl,-z,{relro}",
        )
        relocs = subprocess.check_output(["readelf", "-rW", "client.so"], cwd=tmp_path, text=True)
        (slot,) = [
            line.split()[0]
            for line in relocs.splitlines()
            if "R_AARCH64_GLOB_DAT" in line and " bump " in line
        ]
        for enabled, dsos in [
            ("0", "client.so:provider.so"),
            ("1", "client.so"),
            ("1", "client.so:provider.so"),
        ]:
            moved = relro == "relro" and enabled == "1" and "provider.so" in dsos
            env = dict(
                os.environ,
                LD_AUDIT=str(audit),
                TVM_FFI_ORCJIT_LAZY_DSOS=dsos,
                TVM_FFI_ORCJIT_GOT=enabled,
            )
            subprocess.run(
                ["./driver", slot, str(int(moved)), str(int(relro == "norelro"))],
                cwd=tmp_path,
                env=env,
                check=True,
                timeout=30,
            )
