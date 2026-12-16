/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

// Optional Linux/AArch64 glibc auditor. Keep the loader path independent of LLVM and Python.
#define _GNU_SOURCE
#include <link.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#if !defined(__aarch64__) || !defined(__GLIBC__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The experimental ELF auditor requires little-endian AArch64 glibc"
#elif !__GLIBC_PREREQ(2, 36)
#error "The experimental ELF auditor requires glibc 2.36 or later"
#endif

enum { kRegion = 2 << 20, kMaxBody = 1024, kMaxProviders = 64, kSlots = 8192 };

struct Provider {
  uintptr_t bias;
  const Elf64_Phdr* phdr;
  int count;
};
struct Entry {
  uintptr_t provider, original, copy;
};

// Each load gets a fresh cookie, even after dlclose and reuse of the same VA.
// Slots and published bodies are never recycled. Overflow leaves the binding native.
static struct Provider providers[kMaxProviders];
static size_t num_providers;
static struct Entry entries[kSlots];
static atomic_flag busy = ATOMIC_FLAG_INIT;
static pid_t owner;
static char* rw;
static char* rx;
static size_t used;

static int Selected(const char* path) {
  const char* base = strrchr(path, '/');
  base = base ? base + 1 : path;
  size_t len = strlen(base);
  const char* list = getenv("TVM_FFI_ORCJIT_LAZY_DSOS");
  while (len && list && *list) {
    size_t n = strcspn(list, ":");
    if (n == len && !memcmp(list, base, n)) return 1;
    list += n;
    if (*list) ++list;
  }
  return 0;
}

// Pack multiple DSOs into one aligned region without changing permissions on
// published code or the original DSOs. No file descriptor survives setup.
static int InitRegion(void) {
  int fd = memfd_create("tvm-ffi-orcjit", MFD_CLOEXEC);
  if (fd < 0) return 0;
  size_t size = 2 * kRegion;
  if (ftruncate(fd, size)) {
    close(fd);
    return 0;
  }
  char* exec = mmap(NULL, size, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
  if (exec == MAP_FAILED) {
    close(fd);
    return 0;
  }
  size_t pad = -(uintptr_t)exec & (kRegion - 1);
  if (pad) munmap(exec, pad);
  munmap(exec + pad + kRegion, kRegion - pad);
  rw = mmap(NULL, kRegion, PROT_READ | PROT_WRITE, MAP_SHARED, fd, pad);
  close(fd);
  if (rw == MAP_FAILED) {
    munmap(exec + pad, kRegion);
    return 0;
  }
  rx = exec + pad;
  owner = getpid();
  return 1;
}

unsigned int la_version(unsigned int version) {
  const char* list = getenv("TVM_FFI_ORCJIT_LAZY_DSOS");
  return version >= LAV_CURRENT && list && *list ? LAV_CURRENT : 0;
}

unsigned int la_objopen(struct link_map* map, Lmid_t ns, uintptr_t* cookie) {
  *cookie = 0;
  if (ns != LM_ID_BASE) return 0;
  if (num_providers == kMaxProviders || !Selected(map->l_name)) return LA_FLG_BINDFROM;
  const Elf64_Phdr* phdr;
  int count = dlinfo(map, RTLD_DI_PHDR, &phdr);
  if (count <= 0 || (!rx && !InitRegion())) return LA_FLG_BINDFROM;
  struct Provider* p = &providers[num_providers++];
  *p = (struct Provider){map->l_addr, phdr, count};
  *cookie = (uintptr_t)p;
  return LA_FLG_BINDFROM | LA_FLG_BINDTO;
}

// The loader owns the headers for the lifetime of this binding. Keep each
// file-backed RX segment separate so a body cannot span a gap or a data page.
static int InCode(const struct Provider* p, uintptr_t src, size_t size) {
  for (int i = 0; i < p->count; ++i) {
    const Elf64_Phdr* h = &p->phdr[i];
    if (h->p_type != PT_LOAD || h->p_flags != (PF_R | PF_X)) continue;
    uintptr_t offset = src - (p->bias + h->p_vaddr);
    if (offset < h->p_filesz && size <= h->p_filesz - offset) return 1;
  }
  return 0;
}

// Accept straight-line leaves only. ADRP uses architectural 4 KiB pages,
// including on 64 KiB Linux. Keep the original data/GOT page as the target.
static int Relocate(uintptr_t src, uintptr_t dst, size_t size) {
  const uint32_t* in = (const uint32_t*)src;
  uint32_t* out = (uint32_t*)(rw + used);
  size_t last = size / 4 - 1;
  if (in[last] != 0xd65f03c0) return 0;  // RET x30
  for (size_t i = 0; i < last; ++i) {
    uint32_t w = in[i];
    if ((w & 0x9f000000) == 0x90000000) {  // ADRP
      uint32_t imm = ((w >> 5) & 0x7ffff) << 2 | ((w >> 29) & 3);
      int64_t delta = (int64_t)(imm ^ 0x100000) - 0x100000;
      delta += (int64_t)((src + i * 4) >> 12) - (int64_t)((dst + i * 4) >> 12);
      if (delta < -0x100000 || delta >= 0x100000) return 0;
      imm = (uint32_t)delta & 0x1fffff;
      w = (w & 0x9f00001f) | ((imm & 3) << 29) | ((imm >> 2) << 5);
    } else if ((w & 0x1f000000) == 0x10000000 ||  // ADR
               (w & 0x3b000000) == 0x18000000 ||  // literal load
               ((w & 0x1c000000) == 0x14000000 && w != 0xd503201f && w != 0xd503245f)) {
      // Exclude branches, calls and system instructions except NOP and BTI c.
      return 0;
    }
    out[i] = w;
  }
  out[last] = in[last];
  return 1;
}

static uintptr_t GetOrCopy(uintptr_t cookie, uintptr_t src, size_t size) {
  // Bound work even for a saturated table. A collision can always go native.
  size_t slot = ((src >> 4) ^ (src >> 16)) % kSlots;
  for (size_t i = 0; i < 16; ++i) {
    struct Entry* entry = &entries[(slot + i) % kSlots];
    if (entry->provider == cookie && entry->original == src) return entry->copy;
    if (entry->provider) continue;
    uintptr_t dst = (uintptr_t)(rx + used);
    if (size > kRegion - used || !Relocate(src, dst, size)) return src;
    __builtin___clear_cache(rw + used, rw + used + size);
    __builtin___clear_cache(rx + used, rx + used + size);
    used += (size + 15) & ~(size_t)15;
    *entry = (struct Entry){cookie, src, dst};
    return dst;
  }
  return src;
}

uintptr_t la_symbind64(Elf64_Sym* sym, unsigned int ndx, uintptr_t* refcook, uintptr_t* defcook,
                       unsigned int* flags, const char* name) {
  (void)ndx;
  (void)refcook;
  (void)name;
  uintptr_t src = sym->st_value;
  size_t size = sym->st_size;
  const struct Provider* p = (const struct Provider*)*defcook;
  // Accept lazy and eager JUMP_SLOT bindings, but never dlsym or a previous
  // auditor's substitution. glibc installs the result in either case.
  if ((*flags && *flags != (LA_SYMB_NOPLTENTER | LA_SYMB_NOPLTEXIT)) || !p ||
      ELF64_ST_TYPE(sym->st_info) != STT_FUNC || !size || size > kMaxBody || ((src | size) & 3) ||
      !InCode(p, src, size) || getpid() != owner) {
    return src;
  }
  // Do not block the loader on another thread (or reentrant binding).
  if (atomic_flag_test_and_set_explicit(&busy, memory_order_acquire)) return src;
  uintptr_t result = GetOrCopy(*defcook, src, size);
  atomic_flag_clear_explicit(&busy, memory_order_release);
  return result;
}
