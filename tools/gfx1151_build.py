#!/usr/bin/env python3
"""
jaikooo native gfx1151 (RDNA 3.5) kernel compiler & AMDHSA ELF (.hsaco) linker.

Compiles .s (hand-written AMDGCN gfx1151 assembly) or .ll (AMDGCN LLVM IR)
directly into loadable ET_DYN .hsaco code objects using system libLLVM.so,
with ZERO clang/hipcc/ROCm-compiler/Docker dependencies.
"""
import ctypes
import os
import struct
import sys

# ELF64 constants
ET_REL = 1
ET_DYN = 3
EM_AMDGPU = 224
PT_LOAD = 1
PT_DYNAMIC = 2
PT_NOTE = 4
PF_X, PF_W, PF_R = 1, 2, 4
SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_RELA = 4
SHT_HASH = 5
SHT_DYNAMIC = 6
SHT_NOTE = 7
SHT_DYNSYM = 11
SHF_WRITE = 1
SHF_ALLOC = 2
SHF_EXECINSTR = 4
R_AMDGPU_REL64 = 5
DT_NULL = 0
DT_HASH = 4
DT_STRTAB = 5
DT_SYMTAB = 6
DT_STRSZ = 10
DT_SYMENT = 11


def align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return (val + align - 1) & ~(align - 1)


def compile_to_rel_obj(src_path: str, mcpu: str = "gfx1151", emit_asm_path: str | None = None) -> bytes:
    llvm = ctypes.CDLL("/usr/lib/libLLVM.so")
    llvm.LLVMInitializeAMDGPUTargetInfo()
    llvm.LLVMInitializeAMDGPUTarget()
    llvm.LLVMInitializeAMDGPUTargetMC()
    llvm.LLVMInitializeAMDGPUAsmPrinter()
    llvm.LLVMInitializeAMDGPUAsmParser()

    llvm.LLVMGetTargetFromTriple.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_char_p)]
    llvm.LLVMGetTargetFromTriple.restype = ctypes.c_int
    llvm.LLVMCreateTargetMachine.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    llvm.LLVMCreateTargetMachine.restype = ctypes.c_void_p
    llvm.LLVMContextCreate.restype = ctypes.c_void_p
    llvm.LLVMCreateMemoryBufferWithMemoryRangeCopy.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    llvm.LLVMCreateMemoryBufferWithMemoryRangeCopy.restype = ctypes.c_void_p
    llvm.LLVMParseIRInContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_char_p)]
    llvm.LLVMParseIRInContext.restype = ctypes.c_int
    llvm.LLVMVerifyModule.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    llvm.LLVMVerifyModule.restype = ctypes.c_int
    llvm.LLVMTargetMachineEmitToMemoryBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_void_p)]
    llvm.LLVMTargetMachineEmitToMemoryBuffer.restype = ctypes.c_int
    llvm.LLVMGetBufferStart.argtypes = [ctypes.c_void_p]
    llvm.LLVMGetBufferStart.restype = ctypes.c_void_p
    llvm.LLVMGetBufferSize.argtypes = [ctypes.c_void_p]
    llvm.LLVMGetBufferSize.restype = ctypes.c_size_t

    triple = b"amdgcn-amd-amdhsa"
    target = ctypes.c_void_p()
    err = ctypes.c_char_p()
    if llvm.LLVMGetTargetFromTriple(triple, ctypes.byref(target), ctypes.byref(err)) != 0:
        raise RuntimeError(f"LLVMGetTargetFromTriple failed: {err.value}")

    tm = llvm.LLVMCreateTargetMachine(target, triple, mcpu.encode(), b"", 3, 2, 0)
    if not tm:
        raise RuntimeError("LLVMCreateTargetMachine failed")

    if "," in src_path:
        seen_hdr = set()
        merged_lines = []
        for p in src_path.split(","):
            with open(p.strip(), "r", encoding="utf-8") as f:
                for ln in f:
                    s = ln.strip()
                    if s.startswith("target ") or s.startswith("declare "):
                        if s in seen_hdr:
                            continue
                        seen_hdr.add(s)
                    merged_lines.append(ln)
        text = "".join(merged_lines)
    else:
        with open(src_path, "r", encoding="utf-8") as f:
            text = f.read()

    if src_path.endswith(".s"):
        # Wrap pure AMDGCN .s assembly into a minimal LLVM IR module_asm wrapper
        lines = []
        for line in text.splitlines():
            esc = line.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'module asm "{esc}"')
        ir_bytes = ('target triple = "amdgcn-amd-amdhsa"\n' + "\n".join(lines) + "\n").encode("utf-8")
    else:
        ir_bytes = text.encode("utf-8")

    ctx = llvm.LLVMContextCreate()

    def parse_mod():
        mb = llvm.LLVMCreateMemoryBufferWithMemoryRangeCopy(ir_bytes, len(ir_bytes), src_path.encode())
        m = ctypes.c_void_p()
        if llvm.LLVMParseIRInContext(ctx, mb, ctypes.byref(m), ctypes.byref(err)) != 0:
            raise RuntimeError(f"LLVMParseIRInContext failed:\n{err.value.decode(errors='replace')}")
        ver_err = ctypes.c_char_p()
        if llvm.LLVMVerifyModule(m, 2, ctypes.byref(ver_err)) != 0:
            msg = ver_err.value.decode(errors="replace") if ver_err.value else "unknown"
            # Allow only pre-inline alwaysinline ds.swizzle wrapper immarg parameter
            non_swiz = [ln for ln in msg.splitlines() if ln.strip()
                        and "immarg operand has non-immediate parameter" not in ln
                        and "@llvm.amdgcn.ds.swizzle" not in ln
                        and not ln.strip().startswith("i32 %")]
            if non_swiz:
                raise RuntimeError(f"LLVMVerifyModule failed for {src_path}:\n{msg}")
        return m

    if emit_asm_path:
        mod_asm = parse_mod()
        out_asm = ctypes.c_void_p()
        if llvm.LLVMTargetMachineEmitToMemoryBuffer(tm, mod_asm, 0, ctypes.byref(err), ctypes.byref(out_asm)) != 0:
            raise RuntimeError(f"Emit asm failed: {err.value}")
        asm_bytes = ctypes.string_at(llvm.LLVMGetBufferStart(out_asm), llvm.LLVMGetBufferSize(out_asm))
        with open(emit_asm_path, "wb") as f:
            f.write(asm_bytes)

    mod_obj = parse_mod()
    out_obj = ctypes.c_void_p()
    if llvm.LLVMTargetMachineEmitToMemoryBuffer(tm, mod_obj, 1, ctypes.byref(err), ctypes.byref(out_obj)) != 0:
        raise RuntimeError(f"Emit obj failed: {err.value}")
    return ctypes.string_at(llvm.LLVMGetBufferStart(out_obj), llvm.LLVMGetBufferSize(out_obj))


def elf_hash(name: bytes) -> int:
    h = 0
    for b in name:
        h = (h << 4) + b
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g
    return h


def link_rel_to_hsaco(obj: bytes) -> bytes:
    """Link an AMDGCN ET_REL object file into a self-contained ET_DYN .hsaco."""
    e_ident = bytearray(obj[:16])
    e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
        "<HHIQQQIHHHHHH", obj, 16
    )
    assert e_type == ET_REL and e_machine == EM_AMDGPU

    # Parse sections
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh = struct.unpack_from("<IIQQQQIIQQ", obj, off)
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = sh
        data = bytearray(obj[sh_offset : sh_offset + sh_size]) if sh_type != 8 else bytearray(sh_size)
        secs.append(
            {
                "idx": i,
                "name_off": sh_name,
                "type": sh_type,
                "flags": sh_flags,
                "offset": sh_offset,
                "size": sh_size,
                "link": sh_link,
                "info": sh_info,
                "align": max(1, sh_addralign),
                "entsize": sh_entsize,
                "data": data,
            }
        )

    shstr = secs[e_shstrndx]["data"]
    for s in secs:
        end = shstr.index(0, s["name_off"])
        s["name"] = shstr[s["name_off"] : end].decode("utf-8", errors="replace")

    # Parse symbol table
    symtab_sec = next(s for s in secs if s["type"] == SHT_SYMTAB)
    strtab_sec = secs[symtab_sec["link"]]["data"]
    syms = []
    for i in range(0, len(symtab_sec["data"]), 24):
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", symtab_sec["data"], i)
        end = strtab_sec.index(0, st_name)
        name = strtab_sec[st_name:end].decode("utf-8", errors="replace")
        syms.append(
            {
                "name": name,
                "bind": st_info >> 4,
                "type": st_info & 0xF,
                "info": st_info,
                "other": st_other,
                "shndx": st_shndx,
                "value": st_value,
                "size": st_size,
            }
        )

    # Identify sections to place in segments
    ro_secs = [s for s in secs if (s["flags"] & SHF_ALLOC) and not (s["flags"] & SHF_EXECINSTR) and not (s["flags"] & SHF_WRITE) and s["type"] != SHT_NOTE]
    rx_secs = [s for s in secs if (s["flags"] & SHF_ALLOC) and (s["flags"] & SHF_EXECINSTR)]
    rw_secs = [s for s in secs if (s["flags"] & SHF_ALLOC) and (s["flags"] & SHF_WRITE)]
    note_secs = [s for s in secs if s["type"] == SHT_NOTE]

    # Build .dynstr, .dynsym, .hash, .dynamic for global symbols
    dyn_syms = [syms[0]]  # null symbol
    for sym in syms[1:]:
        if sym["bind"] in (1, 2) and sym["shndx"] != 0 and sym["shndx"] < 0xFF00:
            dyn_syms.append(sym)

    dynstr = bytearray(b"\x00")
    dyn_name_offs = [0]
    for sym in dyn_syms[1:]:
        dyn_name_offs.append(len(dynstr))
        dynstr.extend(sym["name"].encode("utf-8") + b"\x00")

    # SysV hash table
    nbucket = max(1, len(dyn_syms))
    nchain = len(dyn_syms)
    buckets = [0] * nbucket
    chains = [0] * nchain
    for idx in range(1, len(dyn_syms)):
        h = elf_hash(dyn_syms[idx]["name"].encode("utf-8")) % nbucket
        chains[idx] = buckets[h]
        buckets[h] = idx
    hash_data = struct.pack("<II", nbucket, nchain) + struct.pack(f"<{nbucket}I", *buckets) + struct.pack(f"<{nchain}I", *chains)

    # Layout in virtual memory / file:
    # Page 0 (0x0000): ELF header + Program Headers (5 PHDRs: LOAD R, LOAD RX, LOAD RW(dynamic), DYNAMIC, NOTE)
    num_phdrs = 4 + (1 if note_secs else 0)
    ehdr_size = 64
    phdr_size = 56
    cur = ehdr_size + num_phdrs * phdr_size

    sec_vaddr = {}

    # Place .note inside Segment 0 (also pointed to by PT_NOTE)
    note_off = 0
    note_size = 0
    if note_secs:
        cur = align_up(cur, 4)
        note_off = cur
        for s in note_secs:
            cur = align_up(cur, max(4, s["align"]))
            sec_vaddr[s["idx"]] = cur
            cur += len(s["data"])
        note_size = cur - note_off

    # Place .hash, .dynsym, .dynstr in Segment 0 (RO)
    cur = align_up(cur, 8)
    hash_off = cur
    cur += len(hash_data)

    cur = align_up(cur, 8)
    dynsym_off = cur
    dynsym_size = len(dyn_syms) * 24
    cur += dynsym_size

    dynstr_off = cur
    cur += len(dynstr)

    # Place .rodata (kernel descriptors!) in Segment 0 (RO)
    for s in ro_secs:
        cur = align_up(cur, max(64, s["align"]))
        sec_vaddr[s["idx"]] = cur
        cur += len(s["data"])
    seg0_end = cur

    # Segment 1 (RX): .text aligned to 0x1000
    seg1_start = align_up(seg0_end, 0x1000)
    cur = seg1_start
    for s in rx_secs:
        cur = align_up(cur, max(256, s["align"]))
        sec_vaddr[s["idx"]] = cur
        cur += len(s["data"])
    seg1_end = cur

    # Segment 2 (RW): .dynamic + RW sections aligned to 0x1000
    seg2_start = align_up(seg1_end, 0x1000)
    cur = seg2_start
    dynamic_off = cur
    dyn_entries = [
        (DT_HASH, hash_off),
        (DT_STRTAB, dynstr_off),
        (DT_SYMTAB, dynsym_off),
        (DT_STRSZ, len(dynstr)),
        (DT_SYMENT, 24),
        (DT_NULL, 0),
    ]
    dynamic_data = b"".join(struct.pack("<QQ", tag, val) for tag, val in dyn_entries)
    cur += len(dynamic_data)
    for s in rw_secs:
        cur = align_up(cur, s["align"])
        sec_vaddr[s["idx"]] = cur
        cur += len(s["data"])
    seg2_end = cur

    # Apply RELA relocations!
    for s in secs:
        if s["type"] != SHT_RELA:
            continue
        target_sec = secs[s["info"]]
        if target_sec["idx"] not in sec_vaddr:
            continue
        target_vaddr = sec_vaddr[target_sec["idx"]]
        for i in range(0, len(s["data"]), 24):
            r_offset, r_info, r_addend = struct.unpack_from("<QQq", s["data"], i)
            r_sym = r_info >> 32
            r_type = r_info & 0xFFFFFFFF
            sym = syms[r_sym]
            sym_addr = sec_vaddr[sym["shndx"]] + sym["value"]
            place_addr = target_vaddr + r_offset
            if r_type == R_AMDGPU_REL64:
                val = sym_addr + r_addend - place_addr
                struct.pack_into("<q", target_sec["data"], r_offset, val)
            else:
                raise RuntimeError(f"Unsupported relocation type {r_type} on {sym['name']}")

    # Assemble .dynsym with final virtual addresses
    # Map original section indices to output section indices:
    # 0: NULL, 1: .note, 2: .hash, 3: .dynsym, 4: .dynstr, 5: .rodata, 6: .text, 7: .dynamic, 8: .shstrtab
    ro_idxs = {s["idx"] for s in ro_secs}
    rx_idxs = {s["idx"] for s in rx_secs}
    dynsym_data = bytearray()
    dynsym_data.extend(b"\x00" * 24)
    for i, sym in enumerate(dyn_syms[1:], start=1):
        vaddr = sec_vaddr[sym["shndx"]] + sym["value"]
        out_shndx = 5 if sym["shndx"] in ro_idxs else (6 if sym["shndx"] in rx_idxs else 7)
        dynsym_data.extend(struct.pack("<IBBHQQ", dyn_name_offs[i], sym["info"], sym["other"], out_shndx, vaddr, sym["size"]))

    # Compute combined section spans for .rodata and .text
    ro_start = min(sec_vaddr[s["idx"]] for s in ro_secs) if ro_secs else seg0_end
    ro_size  = seg0_end - ro_start
    rx_start = seg1_start
    rx_size  = seg1_end - seg1_start

    # Build .shstrtab
    sh_names = ["", ".note", ".hash", ".dynsym", ".dynstr", ".rodata", ".text", ".dynamic", ".shstrtab"]
    shstrtab = bytearray()
    sh_name_offs = []
    for nm in sh_names:
        sh_name_offs.append(len(shstrtab))
        shstrtab.extend(nm.encode("utf-8") + b"\x00")

    shstrtab_off = seg2_end
    shoff = align_up(shstrtab_off + len(shstrtab), 8)
    shentsize = 64
    shnum = len(sh_names)
    total_size = shoff + shnum * shentsize

    # Emit final binary buffer
    out = bytearray(total_size)

    # ELF Header (ET_DYN with full Program Headers + Section Headers for ROCr loader)
    struct.pack_into(
        "<16sHHIQQQIHHHHHH",
        out,
        0,
        bytes(e_ident),
        ET_DYN,
        EM_AMDGPU,
        e_version,
        0,
        ehdr_size,  # e_phoff
        shoff,      # e_shoff
        e_flags,
        ehdr_size,
        phdr_size,
        num_phdrs,
        shentsize,
        shnum,
        shnum - 1,  # e_shstrndx -> .shstrtab
    )

    # Program Headers
    phdrs = [
        (PT_LOAD, PF_R, 0, 0, 0, seg0_end, seg0_end, 0x1000),
        (PT_LOAD, PF_R | PF_X, seg1_start, seg1_start, seg1_start, seg1_end - seg1_start, seg1_end - seg1_start, 0x1000),
        (PT_LOAD, PF_R | PF_W, seg2_start, seg2_start, seg2_start, seg2_end - seg2_start, seg2_end - seg2_start, 0x1000),
        (PT_DYNAMIC, PF_R | PF_W, dynamic_off, dynamic_off, dynamic_off, len(dynamic_data), len(dynamic_data), 8),
    ]
    if note_secs:
        phdrs.append((PT_NOTE, PF_R, note_off, note_off, note_off, note_size, note_size, 4))

    for i, ph in enumerate(phdrs):
        struct.pack_into("<IIQQQQQQ", out, ehdr_size + i * phdr_size, *ph)

    # Copy sections into output buffer
    for s in note_secs + ro_secs + rx_secs + rw_secs:
        va = sec_vaddr[s["idx"]]
        out[va : va + len(s["data"])] = s["data"]

    out[hash_off : hash_off + len(hash_data)] = hash_data
    out[dynsym_off : dynsym_off + len(dynsym_data)] = dynsym_data
    out[dynstr_off : dynstr_off + len(dynstr)] = dynstr
    out[dynamic_off : dynamic_off + len(dynamic_data)] = dynamic_data
    out[shstrtab_off : shstrtab_off + len(shstrtab)] = shstrtab

    # Section Headers: (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize)
    shdrs = [
        (sh_name_offs[0], SHT_NULL,     0,                        0,           0,            0,                 0, 0, 0,  0),
        (sh_name_offs[1], SHT_NOTE,     SHF_ALLOC,                note_off,    note_off,     note_size,         0, 0, 4,  0),
        (sh_name_offs[2], SHT_HASH,     SHF_ALLOC,                hash_off,    hash_off,     len(hash_data),    3, 0, 4,  4),
        (sh_name_offs[3], SHT_DYNSYM,   SHF_ALLOC,                dynsym_off,  dynsym_off,   len(dynsym_data),  4, 1, 8,  24),
        (sh_name_offs[4], SHT_STRTAB,   SHF_ALLOC,                dynstr_off,  dynstr_off,   len(dynstr),       0, 0, 1,  0),
        (sh_name_offs[5], SHT_PROGBITS, SHF_ALLOC,                ro_start,    ro_start,     ro_size,           0, 0, 64, 0),
        (sh_name_offs[6], SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, rx_start,   rx_start,     rx_size,           0, 0, 256, 0),
        (sh_name_offs[7], SHT_DYNAMIC,  SHF_ALLOC | SHF_WRITE,    dynamic_off, dynamic_off,  len(dynamic_data), 4, 0, 8,  16),
        (sh_name_offs[8], SHT_STRTAB,   0,                        0,           shstrtab_off, len(shstrtab),     0, 0, 1,  0),
    ]
    for i, sh in enumerate(shdrs):
        struct.pack_into("<IIQQQQIIQQ", out, shoff + i * shentsize, *sh)

    return bytes(out)


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <input.s|input.ll> <output.hsaco> [emit_asm.s]", file=sys.stderr)
        sys.exit(1)
    src = sys.argv[1]
    dst = sys.argv[2]
    emit_asm = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    obj = compile_to_rel_obj(src, mcpu="gfx1151", emit_asm_path=emit_asm)
    hsaco = link_rel_to_hsaco(obj)
    with open(dst, "wb") as f:
        f.write(hsaco)
    print(f"[gfx1151_build] {src} -> {dst} ({len(hsaco)} bytes, ET_DYN gfx1151)")


if __name__ == "__main__":
    main()
