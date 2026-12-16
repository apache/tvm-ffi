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
  const uint32_t* eh;
  size_t eh_size;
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
  return 1;
}

unsigned int la_version(unsigned int version) {
  const char* list = getenv("TVM_FFI_ORCJIT_LAZY_DSOS");
  owner = getpid();
  return version >= LAV_CURRENT && list && *list ? LAV_CURRENT : 0;
}

static int Contains(const struct Provider* p, uintptr_t addr, size_t size, unsigned flags);

unsigned int la_objopen(struct link_map* map, Lmid_t ns, uintptr_t* cookie) {
  *cookie = 0;
  if (ns != LM_ID_BASE) return 0;
  if (num_providers == kMaxProviders || !Selected(map->l_name)) return LA_FLG_BINDFROM;
  const Elf64_Phdr* phdr;
  int count = dlinfo(map, RTLD_DI_PHDR, &phdr);
  if (count <= 0) return LA_FLG_BINDFROM;
  struct Provider* p = &providers[num_providers++];
  *p = (struct Provider){.bias = map->l_addr, .phdr = phdr, .count = count};
  for (int i = 0; i < count; ++i) {
    if (phdr[i].p_type == PT_GNU_EH_FRAME && phdr[i].p_filesz >= 12) {
      uintptr_t addr = p->bias + phdr[i].p_vaddr;
      if (!(addr & 3) && Contains(p, addr, phdr[i].p_filesz, PF_R)) {
        p->eh = (const uint32_t*)addr;
        p->eh_size = phdr[i].p_filesz;
      }
    }
  }
  *cookie = (uintptr_t)p;
  return LA_FLG_BINDFROM | LA_FLG_BINDTO;
}

// Use the application's unwinder, not a private copy in the audit namespace.
// Pin it for the lifetime of the registered frames. Never load a DSO from
// la_symbind64. Before preinit (or without libgcc), only leaves are eligible.
static void (*register_frame)(void*);

void la_preinit(uintptr_t* cookie) {
  (void)cookie;
  void* handle = dlmopen(LM_ID_BASE, "libgcc_s.so.1", RTLD_NOW | RTLD_LOCAL);
  if (handle) register_frame = dlsym(handle, "__register_frame");
}

// The loader owns the headers for the lifetime of this binding. Do not cross
// file-backed segments, even when adjacent mappings have the same permissions.
static int Contains(const struct Provider* p, uintptr_t addr, size_t size, unsigned flags) {
  for (int i = 0; i < p->count; ++i) {
    const Elf64_Phdr* h = &p->phdr[i];
    if (h->p_type != PT_LOAD || (h->p_flags & (flags | PF_W)) != flags) continue;
    uintptr_t offset = addr - (p->bias + h->p_vaddr);
    if (offset < h->p_filesz && size <= h->p_filesz - offset) return 1;
  }
  return 0;
}

static int InCode(const struct Provider* p, uintptr_t src, size_t size) {
  return Contains(p, src, size, PF_R | PF_X);
}

// Only accept exact starts from the common GNU sorted .eh_frame_hdr table.
// Support DWARF32 zR with PC-relative signed 32-bit PCs. No personalities,
// language-specific exception tables or absolute addresses to rebase.
struct Frame {
  const uint32_t *cie, *fde;
  size_t cie_bytes, fde_bytes;
};

static int FindFrame(const struct Provider* p, uintptr_t src, struct Frame* frame) {
  const uint32_t* hdr = p->eh;
  if (!hdr || hdr[0] != 0x3b031b01 || hdr[2] > (p->eh_size - 12) / 8) return 0;
  const int32_t* table = (const int32_t*)(hdr + 3);
  size_t lo = 0, hi = hdr[2];
  while (lo < hi) {
    size_t i = lo + (hi - lo) / 2;
    uintptr_t start = (uintptr_t)hdr + table[2 * i];
    if (start < src)
      lo = i + 1;
    else if (start > src)
      hi = i;
    else {
      uintptr_t addr = (uintptr_t)hdr + table[2 * i + 1];
      if ((addr & 3) || !Contains(p, addr, 16, PF_R)) return 0;
      const uint32_t* f = (const uint32_t*)addr;
      if (f[0] < 16 || f[0] > 512 || (f[0] & 3) || !Contains(p, addr, 4 + f[0], PF_R) ||
          addr + 8 + (int32_t)f[2] != src || !f[3] || (f[3] & 3) || f[3] > kMaxBody ||
          (f[4] & 255) != 0)
        return 0;
      uintptr_t cie = addr + 4 - f[1];
      if ((cie & 3) || !Contains(p, cie, 20, PF_R)) return 0;
      const uint32_t* c = (const uint32_t*)cie;
      const unsigned char* bytes = (const unsigned char*)c;
      if (c[0] < 16 || c[0] > 64 || (c[0] & 3) || !Contains(p, cie, 4 + c[0], PF_R) || c[1] ||
          c[2] != 0x00527a01 || (bytes[12] & 128) || (bytes[13] & 128) || bytes[14] != 30 ||
          bytes[15] != 1 || bytes[16] != 0x1b)
        return 0;
      *frame = (struct Frame){c, f, 4 + c[0], 4 + f[0]};
      return 1;
    }
  }
  return 0;
}

static int64_t Signed(uint32_t imm, unsigned bits) {
  uint32_t sign = 1u << (bits - 1);
  return (int64_t)((imm & (2 * sign - 1)) ^ sign) - sign;
}

static int Fits(int64_t delta, unsigned bits) {
  int64_t limit = (int64_t)1 << (bits - 1);
  return delta >= -limit && delta < limit;
}

// Emit one body without changing instruction offsets (including CFI locations).
// Out-of-line conditional targets use a nearby B, preserving all registers.
// Failure leaves the unpublished tail available to the next binding.
static uintptr_t Emit(const struct Provider* p, uintptr_t src, size_t size,
                      const struct Frame* known) {
  const uint32_t* in = (const uint32_t*)src;
  uint32_t* out = (uint32_t*)(rw + used);
  uintptr_t dst = (uintptr_t)(rx + used);
  if (size > kRegion - used || !InCode(p, src, size)) return 0;
  size_t n = size / 4, end = n;
  if (in[n - 1] != 0xd65f03c0 && (in[n - 1] >> 26) != 5) return 0;
  int calls = 0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t w = in[i];
    uintptr_t pc = src + 4 * i;
    if ((w & 0x1f000000) == 0x10000000) {  // ADR, ADRP (architectural 4 KiB pages)
      int shift = w >> 31 ? 12 : 0;
      int64_t d = Signed(((w >> 5) & 0x7ffff) << 2 | ((w >> 29) & 3), 21);
      d += (int64_t)(pc >> shift) - (int64_t)((dst + 4 * i) >> shift);
      if (!Fits(d, 21)) return 0;
      uint32_t imm = (uint32_t)d;
      w = (w & 0x9f00001f) | ((imm & 3) << 29) | ((imm & 0x1ffffc) << 3);
    } else if ((w & 0x3b000000) == 0x18000000) {  // literal load
      int64_t d = Signed(w >> 5, 19) + ((int64_t)src - (int64_t)dst) / 4;
      if (!Fits(d, 19)) return 0;
      w = (w & ~0xffffe0u) | (((uint32_t)d & 0x7ffff) << 5);
    } else if ((w & 0x7c000000) == 0x14000000) {  // B, BL
      calls |= w >> 31;
      uintptr_t target = pc + Signed(w, 26) * 4;
      if (target - src >= size) {
        int64_t d = ((int64_t)target - (int64_t)(dst + 4 * i)) / 4;
        if (!Fits(d, 26)) return 0;
        w = (w & 0xfc000000) | ((uint32_t)d & 0x3ffffff);
      }
    } else if ((w & 0xff000010) == 0x54000000 || (w & 0x7c000000) == 0x34000000) {
      // B.cond, CBZ/CBNZ, TBZ/TBNZ.
      unsigned bits = (w & 0x7e000000) == 0x36000000 ? 14 : 19;
      uintptr_t target = pc + Signed(w >> 5, bits) * 4;
      if (target - src >= size) {
        int64_t d = ((int64_t)target - (int64_t)(dst + 4 * end)) / 4;
        if (!Fits(d, 26) || used + 4 * (end + 1) > kRegion) return 0;
        w = (w & ~(((1u << bits) - 1) << 5)) | ((uint32_t)(end - i) << 5);
        out[end++] = 0x14000000 | ((uint32_t)d & 0x3ffffff);
      }
    } else if ((w & 0xfffffc1f) == 0xd63f0000) {  // BLR
      calls = 1;
    } else if ((w & 0x1c000000) == 0x14000000 && w != 0xd65f03c0 && w != 0xd503201f &&
               w != 0xd503245f && (w & 0xffffffe0) != 0xd53bd040) {
      return 0;  // Other control/system instructions, except RET, NOP, BTI c, MRS TPIDR_EL0.
    }
    out[i] = w;
  }
  if (calls) {
    struct Frame frame;
    if (!register_frame || (!known && !FindFrame(p, src, &frame))) return 0;
    if (!known) known = &frame;
    if (known->fde[3] != size) return 0;
    size_t c = 4 * end, f = c + known->cie_bytes;
    size_t bytes = f + known->fde_bytes + 4;
    if (bytes > kRegion - used) return 0;
    memcpy(rw + used + c, known->cie, known->cie_bytes);
    memcpy(rw + used + f, known->fde, known->fde_bytes);
    out[f / 4 + 1] = f + 4 - c;
    out[f / 4 + 2] = -(uint32_t)(f + 8);
    out[bytes / 4 - 1] = 0;
    register_frame((void*)(dst + c));
    end = bytes / 4;
  }
  used += (4 * end + 15) & ~(size_t)15;
  return dst;
}

// Reuse the same table for roots and at most one direct local callee per
// root. A callee may be hidden, but must start at its own verified FDE.
// Never follow a second level, change a published body or patch a native DSO.
static uintptr_t GetOrCopy(const struct Provider* p, uintptr_t src, size_t size,
                           const struct Frame* child) {
  size_t slot = ((src >> 4) ^ (src >> 16)) % kSlots;
  for (size_t i = 0; i < 16; ++i) {
    struct Entry* entry = &entries[(slot + i) % kSlots];
    if (entry->provider == (uintptr_t)p && entry->original == src) return entry->copy;
    if (entry->provider) continue;
    uintptr_t dst = Emit(p, src, size, child);
    if (!dst) return src;
    *entry = (struct Entry){(uintptr_t)p, src, dst};
    if (!child) {
      const uint32_t* in = (const uint32_t*)src;
      uint32_t* out = (uint32_t*)(rw + (dst - (uintptr_t)rx));
      uintptr_t chosen = 0, copy = 0;
      int attempts = 0;
      for (size_t j = 0; j < size / 4; ++j) {
        if ((in[j] >> 26) != 0x25) continue;  // BL
        uintptr_t target = src + 4 * j + Signed(in[j], 26) * 4;
        if (target - src < size) continue;
        if (!chosen && attempts++ < 4) {
          struct Frame frame;
          if (!FindFrame(p, target, &frame)) continue;
          copy = GetOrCopy(p, target, frame.fde[3], &frame);
          if (copy != target) chosen = target;
        }
        if (target == chosen) {
          out[j] = 0x94000000 | (((copy - (dst + 4 * j)) >> 2) & 0x3ffffff);
        }
      }
    }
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
  size_t start = used;
  uintptr_t result = (rx || InitRegion()) ? GetOrCopy(p, src, size, NULL) : src;
  if (used != start) {
    __builtin___clear_cache(rw + start, rw + used);
    __builtin___clear_cache(rx + start, rx + used);
  }
  atomic_flag_clear_explicit(&busy, memory_order_release);
  return result;
}
