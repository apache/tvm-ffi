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

enum {
  kRegion = 2 << 20,
  kMaxBody = 1024,
  kMaxProviders = 64,
  kSlots = 8192,
  kScanBytes = 64 << 10,
  kGOTBudget = 64 << 10
};

struct Provider {
  uintptr_t bias;
  const Elf64_Phdr* phdr;
  int count;
  int guarded;
  const uint32_t* eh;
  size_t eh_size;
  const Elf64_Dyn* dynamic;
  uintptr_t relro, relro_end;
  unsigned char* calls;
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
static size_t page_size;
static void BindGOT(void);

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
// published code. No file descriptor survives setup.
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
  *p = (struct Provider){.bias = map->l_addr, .phdr = phdr, .count = count, .dynamic = map->l_ld};
  for (int i = 0; i < count; ++i) {
    if (phdr[i].p_type == PT_GNU_RELRO) {
      p->relro = p->bias + phdr[i].p_vaddr;
      p->relro_end = p->relro + phdr[i].p_memsz;
    }
    if (phdr[i].p_type == PT_GNU_PROPERTY) p->guarded = 1;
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
  const char* got = getenv("TVM_FFI_ORCJIT_GOT");
  if (got && !strcmp(got, "1") && register_frame) {
    page_size = getpagesize();
    BindGOT();
  }
}

unsigned int la_objclose(uintptr_t* cookie) {
  if (*cookie) ((struct Provider*)*cookie)->dynamic = NULL;
  return 0;
}

// The loader owns the headers for the lifetime of this binding. Do not cross
// file-backed segments, even when adjacent mappings have the same permissions.
static size_t Available(const struct Provider* p, uintptr_t addr, unsigned flags) {
  for (int i = 0; i < p->count; ++i) {
    const Elf64_Phdr* h = &p->phdr[i];
    if (h->p_type != PT_LOAD || (h->p_flags & (flags | PF_W)) != flags) continue;
    uintptr_t offset = addr - (p->bias + h->p_vaddr);
    if (offset < h->p_filesz) return h->p_filesz - offset;
  }
  return 0;
}

static int Contains(const struct Provider* p, uintptr_t addr, size_t size, unsigned flags) {
  return size <= Available(p, addr, flags);
}

static int InCode(const struct Provider* p, uintptr_t src, size_t size) {
  return Contains(p, src, size, PF_R | PF_X);
}

// GNU C++ LSDAs use ULEB128 call-site entries. Keep the table (including
// type data) in the DSO. An implicit landing base moves with the copied
// frame. An explicit base, e.g. for split cold code, stays in the DSO.
static int Uleb(const unsigned char** cursor, const unsigned char* end, unsigned* value) {
  *value = 0;
  for (unsigned shift = 0; shift <= 28 && *cursor < end; shift += 7) {
    unsigned byte = *(*cursor)++;
    if (shift == 28 && byte > 15) return 0;
    *value |= (byte & 127) << shift;
    if (byte < 128) return 1;
  }
  return 0;
}

static int CheckLSDA(const struct Provider* p, uintptr_t addr, size_t size) {
  size_t room = Available(p, addr, PF_R);
  if (room < 4) return 0;
  const unsigned char* cur = (const unsigned char*)addr;
  const unsigned char* end = cur + (room < 4096 ? room : 4096);
  uintptr_t base = 0;
  unsigned lp = *cur++;
  if (lp != 0xff) {
    if (lp != 0x1b || room < 8) return 0;
    int32_t offset;
    memcpy(&offset, cur, 4);
    base = (uintptr_t)cur + offset;
    if (!offset || !base) return 0;
    cur += 4;
  }
  unsigned len;
  if (*cur++ != 0xff && !Uleb(&cur, end, &len)) return 0;
  if (cur == end || *cur++ != 1 || !Uleb(&cur, end, &len) || len > (size_t)(end - cur)) return 0;
  end = cur + len;
  while (cur < end) {
    unsigned start, span, landing, action;
    if (!Uleb(&cur, end, &start) || !Uleb(&cur, end, &span) || !Uleb(&cur, end, &landing) ||
        !Uleb(&cur, end, &action) || start > size || span > size - start)
      return 0;
    if (landing &&
        (((base + landing) & 3) || (base ? !InCode(p, base + landing, 4) : landing >= size)))
      return 0;
  }
  return 1;
}

struct Frame {
  const uint32_t *cie, *fde;
  size_t cie_bytes, fde_bytes;
  unsigned personality, lsda_width;
};

// Accept only the DWARF32 encodings we can rebase without moving CFI rows.
// All offsets include the record length. DW_EH_PE_indirect personalities
// reference the original slot, which the loader may still be relocating.
static int DecodeFrame(const struct Provider* p, uintptr_t src, uintptr_t addr,
                       struct Frame* frame) {
  if ((addr & 3) || !Contains(p, addr, 16, PF_R)) return 0;
  const uint32_t* f = (const uint32_t*)addr;
  if (f[0] < 16 || f[0] > 512 || (f[0] & 3) || !Contains(p, addr, 4 + f[0], PF_R) ||
      addr + 8 + (int32_t)f[2] != src || !f[3] || (f[3] & 3) || f[3] > kMaxBody)
    return 0;
  uintptr_t cie = addr + 4 - f[1];
  if ((cie & 3) || !Contains(p, cie, 20, PF_R)) return 0;
  const uint32_t* c = (const uint32_t*)cie;
  const unsigned char* b = (const unsigned char*)c;
  if (c[0] < 16 || c[0] > 64 || (c[0] & 3) || !Contains(p, cie, 4 + c[0], PF_R) || c[1] ||
      b[8] != 1)
    return 0;
  unsigned pos;
  if (!memcmp(b + 9, "zR", 3))
    pos = 12;
  else if (!memcmp(b + 9, "zPR", 4))
    pos = 13;
  else if (!memcmp(b + 9, "zPLR", 5))
    pos = 14;
  else
    return 0;
  unsigned personality = 0, width = 0;
  if ((b[pos] & 128) || (b[pos + 1] & 128) || b[pos + 2] != 30) return 0;
  unsigned aug = pos == 12 ? 1 : pos == 13 ? 6 : 7;
  if (b[pos + 3] != aug || pos + 4 + aug > 4 + c[0] || b[pos + 3 + aug] != 0x1b) return 0;
  if (pos > 12) {
    if (b[pos + 4] != 0x9b) return 0;
    personality = pos + 5;
  }
  if (pos == 14) {
    unsigned enc = b[pos + 9];
    if (enc != 0x1b && enc != 0x1c) return 0;
    width = enc == 0x1b ? 4 : 8;
  }
  if ((f[4] & 255) != width || 17 + width > 4 + f[0]) return 0;
  *frame = (struct Frame){c, f, 4 + c[0], 4 + f[0], personality, width};
  return 1;
}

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
    else
      return DecodeFrame(p, src, (uintptr_t)hdr + table[2 * i + 1], frame);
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

// Re-encode an unaligned PC-relative field at its new address. A null
// LSDA stays null. The personality pointer names a slot, not its contents.
static int Rebase(const struct Provider* p, uintptr_t from, size_t to, unsigned width,
                  size_t body_size) {
  int64_t delta = 0;
  memcpy(&delta, (const void*)from, width);
  if (width == 4) delta = (int32_t)delta;
  if (!delta) return body_size != 0;
  uintptr_t addr = from + delta;
  if (body_size) {
    if (!CheckLSDA(p, addr, body_size)) return 0;
  } else if ((addr & 7) || (!Contains(p, addr, 8, PF_R | PF_W) && !Contains(p, addr, 8, PF_R))) {
    return 0;
  }
  delta = (int64_t)addr - (int64_t)(uintptr_t)(rx + to);
  if (width == 4 && (!Fits(delta, 32) || !delta)) return 0;
  memcpy(rw + to, &delta, width);
  return 1;
}

// AAPCS64 reserves IP0 for veneers at call boundaries. A cold exit may
// instead carry live values. Accept only a short straight-line path to a
// return or call that cannot read x16. Reject uncertain operand encodings.
static int CanClobberIP0(const struct Provider* p, uintptr_t pc) {
  for (int i = 0; i < 24; ++i, pc += 4) {
    if (!InCode(p, pc, 4)) return 0;
    uint32_t w = *(const uint32_t*)pc;
    if (w == 0xd65f03c0 || w >> 26 == 0x25) return 1;                  // RET, BL
    if ((w & 0xfffffc1f) == 0xd63f0000) return ((w >> 5) & 31) != 16;  // BLR
    if ((w & 0x9f00001f) == 0x90000010) return 1;                      // ADRP X16 overwrites IP0.
    // Integer data processing, ordinary loads/stores and register pairs.
    unsigned group = (w >> 25) & 15;
    if (group != 8 && group != 9 && group != 5 && group != 13 && (w & 0x3a000000) != 0x28000000 &&
        (w & 0x3b000000) != 0x39000000)
      return 0;
    if ((w & 31) == 16 || ((w >> 5) & 31) == 16 || ((w >> 10) & 31) == 16 || ((w >> 16) & 31) == 16)
      return 0;
  }
  return 0;
}

// Try a direct B first. Otherwise use a local literal veneer. BL sets LR
// at the original call site in the copy, so the veneer must end in BR.
static int ExitBranch(const struct Provider* p, uintptr_t target, uintptr_t dst, uint32_t* out,
                      size_t* end, size_t site, int call) {
  int64_t d = ((int64_t)target - (int64_t)(dst + 4 * site)) / 4;
  if (Fits(d, 26)) {
    if (site == *end) {
      if (used + 4 * (*end + 1) > kRegion) return 0;
      ++*end;
    }
    out[site] = (call ? 0x94000000u : 0x14000000u) | ((uint32_t)d & 0x3ffffff);
    return 1;
  }
  if (used + 4 * (*end + 4) > kRegion || !InCode(p, target, 4)) return 0;
  // Be conservative about guarded pages, including non-entry cold blocks.
  if (p->guarded && *(const uint32_t*)target != 0xd503245f) return 0;
  if (!call && !CanClobberIP0(p, target)) return 0;
  if (site != *end) out[site] = (call ? 0x94000000u : 0x14000000u) | (uint32_t)(*end - site);
  out[*end] = 0x58000050;      // LDR X16, .+8
  out[*end + 1] = 0xd61f0200;  // BR X16
  memcpy(out + *end + 2, &target, sizeof(target));
  *end += 4;
  return 1;
}

// Emit one body without changing instruction offsets (including CFI locations).
// Conditional exits branch to a local stub. Keep all stubs after the body.
// Failure leaves the unpublished tail available to the next binding.
static uintptr_t Emit(const struct Provider* p, uintptr_t src, size_t size,
                      const struct Frame* known) {
  const uint32_t* in = (const uint32_t*)src;
  uint32_t* out = (uint32_t*)(rw + used);
  uintptr_t dst = (uintptr_t)(rx + used);
  if (size > kRegion - used || !InCode(p, src, size)) return 0;
  size_t n = size / 4, end = n;
  uint32_t last = in[n - 1];
  int final_call = (last >> 26) == 0x25 || (last & 0xfffffc1f) == 0xd63f0000;
  if (!final_call && last != 0xd65f03c0 && (last >> 26) != 5) return 0;
  int calls = final_call;
  for (size_t i = 0; i < n; ++i) {
    uint32_t w = in[i];
    uintptr_t pc = src + 4 * i;
    if (final_call && i + 1 == n) {
      // Resume at the original last call (often _Unwind_Resume). Never
      // return into the appended stubs or change the indirect target register.
      int64_t d = ((int64_t)src - (int64_t)dst) / 4;
      if (!Fits(d, 26)) return 0;
      w = 0x14000000 | ((uint32_t)d & 0x3ffffff);
    } else if ((w & 0x1f000000) == 0x10000000) {  // ADR, ADRP (architectural 4 KiB pages)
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
        if (!ExitBranch(p, target, dst, out, &end, i, w >> 31)) return 0;
        continue;
      }
    } else if ((w & 0xff000010) == 0x54000000 || (w & 0x7c000000) == 0x34000000) {
      // B.cond, CBZ/CBNZ, TBZ/TBNZ.
      unsigned bits = (w & 0x7e000000) == 0x36000000 ? 14 : 19;
      uintptr_t target = pc + Signed(w >> 5, bits) * 4;
      if (target - src >= size) {
        w = (w & ~(((1u << bits) - 1) << 5)) | ((uint32_t)(end - i) << 5);
        if (!ExitBranch(p, target, dst, out, &end, end, 0)) return 0;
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
    unsigned off = known->personality;
    if (off && !Rebase(p, (uintptr_t)known->cie + off, used + c + off, 4, 0)) return 0;
    if (known->lsda_width &&
        !Rebase(p, (uintptr_t)known->fde + 17, used + f + 17, known->lsda_width, size))
      return 0;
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
// Never follow a second level or change published code.
static uintptr_t GetOrCopy(const struct Provider* p, uintptr_t src, size_t size,
                           const struct Frame* child) {
  size_t slot = ((src >> 4) ^ (src >> 16)) % kSlots;
  for (size_t i = 0; i < 16; ++i) {
    struct Entry* entry = &entries[(slot + i) % kSlots];
    if (entry->provider == (uintptr_t)p && entry->original == src) return entry->copy;
    if (entry->provider) continue;
    if (!size) return src;  // Lookup only when the allocation budget is exhausted.
    uintptr_t dst = Emit(p, src, size, child);
    if (!dst) return src;
    *entry = (struct Entry){(uintptr_t)p, src, dst};
    if (!child) {
      const uint32_t* in = (const uint32_t*)src;
      uint32_t* out = (uint32_t*)(rw + (dst - (uintptr_t)rx));
      uintptr_t chosen = 0, copy = 0;
      int attempts = 0;
      for (size_t j = 0; j + 1 < size / 4; ++j) {
        if ((in[j] >> 26) != 0x25) continue;  // BL
        uintptr_t target = src + 4 * j + Signed(in[j], 26) * 4;
        if (target - src < size) continue;
        if (!chosen && attempts++ < 4) {
          struct Frame frame;
          if (!FindFrame(p, target, &frame)) continue;
          copy = GetOrCopy(p, target, frame.fde[3], &frame);
          if (copy != target) chosen = target;
        }
        if (chosen && target == chosen) {
          out[j] = 0x94000000 | (((copy - (dst + 4 * j)) >> 2) & 0x3ffffff);
        }
      }
    }
    return dst;
  }
  return src;
}

static uintptr_t Publish(const struct Provider* p, uintptr_t src, size_t size) {
  size_t start = used;
  uintptr_t result = (rx || InitRegion()) ? GetOrCopy(p, src, size, NULL) : src;
  if (used != start) {
    __builtin___clear_cache(rw + start, rw + used);
    __builtin___clear_cache(rx + start, rx + used);
  }
  return result;
}

uintptr_t la_symbind64(Elf64_Sym* sym, unsigned int ndx, uintptr_t* refcook, uintptr_t* defcook,
                       unsigned int* flags, const char* name) {
  (void)ndx;
  (void)refcook;
  (void)name;
  uintptr_t src = sym->st_value;
  size_t size = sym->st_size;
  const struct Provider* p = (const struct Provider*)*defcook;
  // Some glibc versions signal LA_ACT_CONSISTENT before relocation. Defer
  // dlopen groups to the next symbol lookup (e.g. Python's PyInit lookup).
  // Leave the queried address itself unchanged.
  if ((*flags & LA_SYMB_DLSYM) && page_size) BindGOT();
  // Accept lazy and eager JUMP_SLOT bindings, but never dlsym or a previous
  // auditor's substitution. glibc installs the result in either case.
  if ((*flags && *flags != (LA_SYMB_NOPLTENTER | LA_SYMB_NOPLTEXIT)) || !p ||
      ELF64_ST_TYPE(sym->st_info) != STT_FUNC || !size || size > kMaxBody || ((src | size) & 3) ||
      !InCode(p, src, size) || getpid() != owner) {
    return src;
  }
  // Do not block the loader on another thread (or reentrant binding).
  if (atomic_flag_test_and_set_explicit(&busy, memory_order_acquire)) return src;
  uintptr_t result = Publish(p, src, size);
  atomic_flag_clear_explicit(&busy, memory_order_release);
  return result;
}

// Resolve ADRP; LDR Xt, [Xn, #off]; ...; BLR Xt. Skip at most four known
// instructions that leave Xt intact. This is a placement hint, never a reason to
// rewrite an indirect call or trust a slot without its relocation.
static uintptr_t CallSlot(const uint32_t* call, const uint32_t* begin) {
  unsigned reg = (*call >> 5) & 31;
  if (reg == 31) return 0;
  for (int i = 1; i <= 5 && call - begin > i; ++i) {
    uint32_t w = call[-i];
    if ((w & 0xffc0001f) == (0xf9400000 | reg)) {
      uint32_t adrp = call[-i - 1];
      if ((adrp & 0x9f00001f) != (0x90000000 | ((w >> 5) & 31)) || (adrp & 31) == 31) return 0;
      int64_t pages = Signed(((adrp >> 5) & 0x7ffff) << 2 | ((adrp >> 29) & 3), 21);
      return ((uintptr_t)(call - i - 1) & ~(uintptr_t)4095) + pages * 4096 + ((w >> 10) & 4095) * 8;
    }
    if ((w & 0x3fc00000) == 0x29000000) continue;  // STP without writeback.
    if (reg >= 19 && reg <= 28 && (w >> 26 == 0x25 || (w & 0xfffffc1f) == 0xd63f0000))
      continue;  // AAPCS64 callee-saved across BL/BLR.
    // ADD immediate, MOV register, MOVZ, or register-offset load.
    if ((w & 31) == reg || ((w & 0x7f000000) != 0x11000000 && (w & 0x7fe0ffe0) != 0x2a0003e0 &&
                            (w & 0x7f800000) != 0x52800000 && (w & 0x3fe00c00) != 0x38600800))
      break;
  }
  return 0;
}

// One temporary bit per RELRO slot. Bound instruction reads to a small
// window around the first copied code region in each executable segment.
static void MarkCalls(struct Provider* p) {
  for (int i = 0; i < p->count; ++i) {
    const Elf64_Phdr* h = p->phdr + i;
    if (h->p_type != PT_LOAD || h->p_flags != (PF_R | PF_X)) continue;
    uintptr_t lo = p->bias + h->p_vaddr, hi = lo + h->p_filesz, first = hi;
    for (size_t j = 0; j < kSlots; ++j) {
      const struct Entry* e = entries + j;
      if (e->provider == (uintptr_t)p && e->original >= lo && e->original < first)
        first = e->original;
    }
    uintptr_t start = first == hi ? lo : p->bias + ((first - p->bias) & ~(uintptr_t)(kRegion - 1));
    if (start < lo) start = lo;
    start = (start + 3) & ~(uintptr_t)3;
    if (hi > start + kScanBytes) hi = start + kScanBytes;
    for (uintptr_t pc = start; pc + 4 <= hi; pc += 4) {
      const uint32_t* inst = (const uint32_t*)pc;
      if ((*inst & 0xfffffc1f) != 0xd63f0000) continue;
      uintptr_t slot = CallSlot(inst, (const uint32_t*)start);
      if (slot >= p->relro && slot < p->relro_end) {
        size_t bit = (slot - p->relro) / 8;
        p->calls[bit / 8] |= 1u << (bit % 8);
      }
    }
  }
}

static void Seal(uintptr_t page) {
  // A successful write must never leave the application's RELRO writable.
  if (page && mprotect((void*)page, page_size, PROT_READ)) abort();
}

static void BindSlots(const struct Provider* p, int preferred) {
  const Elf64_Rela* rela = NULL;
  const Elf64_Sym* syms = NULL;
  size_t bytes = 0, skip = 0;
  // glibc has relocated the dynamic pointers and installed the resolved
  // values. Never resolve by name or guess based on an address in .text.
  for (const Elf64_Dyn* d = p->dynamic; d->d_tag != DT_NULL; ++d) {
    if (d->d_tag == DT_RELA) rela = (const Elf64_Rela*)d->d_un.d_ptr;
    if (d->d_tag == DT_RELASZ) bytes = d->d_un.d_val;
    if (d->d_tag == DT_RELACOUNT) skip = d->d_un.d_val;
    if (d->d_tag == DT_SYMTAB) syms = (const Elf64_Sym*)d->d_un.d_ptr;
  }
  if (!rela || !syms || !bytes || !Contains(p, (uintptr_t)rela, bytes, PF_R)) return;
  const size_t start = used;
  uintptr_t page = 0;
  for (size_t i = skip; i < bytes / sizeof(*rela); ++i) {
    if (ELF64_R_TYPE(rela[i].r_info) != R_AARCH64_GLOB_DAT || rela[i].r_addend) continue;
    uintptr_t slot = p->bias + rela[i].r_offset;
    if (slot < p->relro || slot >= p->relro_end || (slot & 7)) continue;
    size_t bit = (slot - p->relro) / 8;
    if (((p->calls[bit / 8] >> (bit % 8)) & 1) != preferred) continue;
    const Elf64_Sym* sym = syms + ELF64_R_SYM(rela[i].r_info);
    if (!Contains(p, (uintptr_t)sym, sizeof(*sym), PF_R) || ELF64_ST_TYPE(sym->st_info) != STT_FUNC)
      continue;
    uintptr_t addr = __atomic_load_n((uintptr_t*)slot, __ATOMIC_RELAXED);
    if (!addr || (addr & 3)) continue;
    for (size_t j = 0; j < num_providers; ++j) {
      const struct Provider* target = providers + j;
      if (!target->dynamic || !InCode(target, addr, 4)) continue;
      // Leave room for other DSOs. Even after the budget is spent, reuse
      // existing copies for further references to the same function.
      size_t size = 0;
      if ((preferred || used - start < kGOTBudget) && used < kRegion) {
        struct Frame frame;
        if (!FindFrame(target, addr, &frame)) break;
        size = frame.fde[3];
        if (p == target && p->bias + sym->st_value == addr && sym->st_size != size) break;
      }
      uintptr_t copy = Publish(target, addr, size);
      if (copy == addr) break;
      uintptr_t next = slot & -page_size;
      if (page != next) {
        Seal(page);
        page = 0;
        if (mprotect((void*)next, page_size, PROT_READ | PROT_WRITE)) break;
        page = next;
      }
      __atomic_store_n((uintptr_t*)slot, copy, __ATOMIC_RELEASE);
      break;
    }
  }
  Seal(page);
}

// Process each selected object at most once. Handle the slots
// seen in indirect calls first, then spend a bounded budget on other imports.
static void BindGOT(void) {
  static size_t done;
  if (done == num_providers || getpid() != owner ||
      atomic_flag_test_and_set_explicit(&busy, memory_order_acquire))
    return;
  size_t end = num_providers;
  for (size_t i = done; i < end; ++i) {
    struct Provider* p = providers + i;
    p->relro_end &= -page_size;
    if (!p->dynamic || !p->relro || p->relro_end <= p->relro || (p->relro & 7) ||
        Available(p, p->relro, PF_R | PF_W | PF_X) ||
        !Contains(p, p->relro, p->relro_end - p->relro, PF_R | PF_W))
      continue;
    size_t bytes = (p->relro_end - p->relro + 63) / 64;
    unsigned char* bits =
        mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (bits == MAP_FAILED) continue;
    p->calls = bits;
    MarkCalls(p);
    BindSlots(p, 1);
  }
  for (; done < end; ++done) {
    struct Provider* p = providers + done;
    if (!p->calls) continue;
    BindSlots(p, 0);
    munmap(p->calls, (p->relro_end - p->relro + 63) / 64);
    p->calls = NULL;
  }
  atomic_flag_clear_explicit(&busy, memory_order_release);
}
