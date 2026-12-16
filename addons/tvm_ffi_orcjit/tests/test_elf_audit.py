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
  if (flags == RTLD_LAZY && mask == 3 && !count) {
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


def test_elf_audit(tmp_path: Path) -> None:
    """Pack selected leaves at dlopen or first call and leave other paths alone."""
    libc, version = platform.libc_ver()
    if not _GUEST and (libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 36)):
        pytest.skip("Requires glibc 2.36+")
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
    audit = tmp_path / "audit.so"
    subprocess.run(
        [*cc, "-shared", "-fPIC", "-O2", "-Wl,-z,now", _ROOT / "src/ffi/elf_audit.c", "-o", audit],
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
        ("one.so:two.so", True, 3),
        ("one.so:two.so", False, 3),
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
        if mask == 3:
            a, b = (int(word, 16) for word in rows[0].split())
            assert a != b and a >> 21 == b >> 21
            assert rows[0] != rows[2]  # dlclose + reload must not reuse old bindings
