use std::collections::HashMap;
use std::ptr;

use object::{
    Architecture, Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget,
    SectionKind,
};

use crate::cpu::CpuState;
use crate::os_mem;
use crate::{CodegenError, Result};

pub type CompiledFn = extern "C" fn(*mut CpuState);

/// Strip a single leading `_` emitted by Mach-O compilers/linkers.
#[inline]
pub(crate) fn normalize_sym_name(name: &str) -> &str {
    name.strip_prefix('_').unwrap_or(name)
}

/// Pure-Rust ELF / COFF / Mach-O relocatable object loader that maps Cranelift `.o` shards
/// directly into executable memory via W^X OS primitives (zero external linker needed).
pub struct LoadedModule {
    code_ptr: *mut u8,
    code_len: usize,
    /// Map from guest ARM11 entry address (`0x0010_0000`, etc.) to native host function pointer.
    pub functions: HashMap<u32, CompiledFn>,
}

unsafe impl Send for LoadedModule {}
unsafe impl Sync for LoadedModule {}

struct SectionPlacement {
    offset: usize,
    #[allow(dead_code)]
    len: usize,
}

/// Trampoline stub size in bytes (16-byte aligned for both x86-64 and ARM64).
const STUB_SIZE: usize = 16;

/// Write an absolute-jump trampoline stub targeting `target_addr` at `stub_ptr`.
///
/// # Safety
/// `stub_ptr` must be writable and hold at least [`STUB_SIZE`] bytes.
unsafe fn write_trampoline_stub(stub_ptr: *mut u8, target_addr: usize, arch: Architecture) {
    match arch {
        Architecture::X86_64 => {
            // jmp qword ptr [rip + 0] ; .quad target_addr
            let prefix: [u8; 6] = [0xFF, 0x25, 0x00, 0x00, 0x00, 0x00];
            ptr::copy_nonoverlapping(prefix.as_ptr(), stub_ptr, prefix.len());
            ptr::write_unaligned(stub_ptr.add(6) as *mut u64, target_addr as u64);
        }
        Architecture::Aarch64 => {
            // ldr x16, #8  (0x58000050)
            // br  x16      (0xD61F0200)
            // .quad target_addr
            let insn0: u32 = 0x5800_0050;
            let insn1: u32 = 0xD61F_0200;
            ptr::write_unaligned(stub_ptr as *mut u32, insn0);
            ptr::write_unaligned(stub_ptr.add(4) as *mut u32, insn1);
            ptr::write_unaligned(stub_ptr.add(8) as *mut u64, target_addr as u64);
        }
        _ => {}
    }
}

/// Patch an ARM64 `B` / `BL` (`BRANCH26`) instruction with the signed 26-bit word delta.
#[inline]
pub(crate) fn encode_arm64_branch26(insn: u32, place: usize, target: i64) -> Result<u32> {
    let diff = target.wrapping_sub(place as i64);
    let disp = diff >> 2;
    if !(diff & 3 == 0 && (-(1i64 << 25)..(1i64 << 25)).contains(&disp)) {
        return Err(CodegenError::Loader(format!(
            "ARM64 BRANCH26 reloc out of range: 0x{diff:x}"
        )));
    }
    Ok((insn & 0xFC00_0000) | ((disp as u32) & 0x03FF_FFFF))
}

/// Patch an ARM64 `ADRP` (`PAGE21`) instruction with the 21-bit 4 KiB page delta.
#[inline]
pub(crate) fn encode_arm64_page21(insn: u32, place: usize, target: i64) -> Result<u32> {
    let target_page = target & !0xFFF;
    let place_page = (place as i64) & !0xFFF;
    let page_delta = target_page.wrapping_sub(place_page) >> 12;
    if !(-(1i64 << 20)..(1i64 << 20)).contains(&page_delta) {
        return Err(CodegenError::Loader(format!(
            "ARM64 PAGE21 reloc out of range: 0x{page_delta:x} pages"
        )));
    }
    let pd = page_delta as u32;
    let immlo = (pd & 0x3) << 29;
    let immhi = ((pd >> 2) & 0x7_FFFF) << 5;
    let mask = (0x3 << 29) | (0x7_FFFF << 5);
    Ok((insn & !mask) | immlo | immhi)
}

/// Patch an ARM64 `ADD` / `LDR` / `STR` (`PAGEOFF12`) instruction with the scaled low 12 bits.
#[inline]
pub(crate) fn encode_arm64_pageoff12(insn: u32, target: i64) -> u32 {
    let page_off = (target as u32) & 0xFFF;
    let shift = if (insn & 0x3B00_0000) == 0x3900_0000 {
        // Unsigned-offset load/store (scalar or SIMD/FP).
        let size = (insn >> 30) & 3;
        let is_vec = ((insn >> 26) & 1) != 0;
        let opc_hi = ((insn >> 23) & 1) != 0;
        if is_vec && opc_hi && size == 0 {
            4 // 128-bit Q-register load/store
        } else {
            size
        }
    } else {
        0 // ADD/SUB immediate (shift 0)
    };
    let imm12 = (page_off >> shift) & 0xFFF;
    (insn & !(0xFFF << 10)) | (imm12 << 10)
}

/// Encode a 32-bit PC-relative displacement after validating it fits in `i32`.
#[inline]
pub(crate) fn encode_pc32_delta(place: usize, target: i64) -> Option<i32> {
    let diff = target.wrapping_sub(place as i64);
    i32::try_from(diff).ok()
}

struct JitGuard {
    ptr: *mut u8,
    len: usize,
    armed: bool,
}

impl Drop for JitGuard {
    fn drop(&mut self) {
        if self.armed {
            unsafe { os_mem::free_jit(self.ptr, self.len) };
        }
    }
}

impl LoadedModule {
    /// Load one or more ELF / COFF / Mach-O `.o` blobs produced by `cranelift-object`
    /// into executable memory.
    pub fn load_objects(
        objects: &[Vec<u8>],
        host_symbols: &HashMap<&'static str, usize>,
    ) -> Result<Self> {
        let parsed: Vec<object::File<'_>> = objects
            .iter()
            .map(|b| {
                object::File::parse(b.as_slice()).map_err(|e| CodegenError::Loader(e.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;

        let arch = parsed
            .first()
            .map(|o| o.architecture())
            .unwrap_or(Architecture::X86_64);

        // First pass: lay out all allocatable sections across all shards with 16-byte alignment.
        let mut placements: Vec<HashMap<object::SectionIndex, SectionPlacement>> =
            Vec::with_capacity(parsed.len());
        let mut total_size = 0usize;

        for obj in &parsed {
            let mut map = HashMap::new();
            for sec in obj.sections() {
                if !matches!(
                    sec.kind(),
                    SectionKind::Text
                        | SectionKind::ReadOnlyData
                        | SectionKind::Data
                        | SectionKind::UninitializedData
                ) {
                    continue;
                }
                let align = sec.align().max(16) as usize;
                total_size = (total_size + align - 1) & !(align - 1);
                let sz = sec.size() as usize;
                map.insert(
                    sec.index(),
                    SectionPlacement {
                        offset: total_size,
                        len: sz,
                    },
                );
                total_size += sz;
            }
            placements.push(map);
        }

        // Reserve space at the tail for absolute-jump trampolines (handles >2 GiB on Windows
        // x86-64 and >128 MiB on Apple Silicon ARM64 seamlessly).
        total_size = (total_size + 15) & !15;
        let stub_pool_base_off = total_size;
        let max_stubs = host_symbols.len() + 64;
        total_size += max_stubs * STUB_SIZE;

        let alloc_len = os_mem::align_up_page(total_size.max(os_mem::page_size()));
        let code_ptr = os_mem::alloc_jit_rw(alloc_len)
            .map_err(|e| CodegenError::Loader(e.to_string()))?;
        let mut guard = JitGuard {
            ptr: code_ptr,
            len: alloc_len,
            armed: true,
        };

        // Helper to resolve host symbols regardless of Mach-O leading underscore.
        let lookup_host = |raw_name: &str| -> Option<usize> {
            host_symbols
                .get(raw_name)
                .or_else(|| host_symbols.get(normalize_sym_name(raw_name)))
                .copied()
        };

        // Second pass: copy section bytes & build global symbol table (defined symbols).
        let mut sym_addrs: HashMap<String, usize> = HashMap::new();
        let mut functions: HashMap<u32, CompiledFn> = HashMap::new();

        for (oi, obj) in parsed.iter().enumerate() {
            for sec in obj.sections() {
                if let Some(p) = placements[oi].get(&sec.index()) {
                    if sec.kind() != SectionKind::UninitializedData {
                        if let Ok(bytes) = sec.data() {
                            if !bytes.is_empty() {
                                unsafe {
                                    ptr::copy_nonoverlapping(
                                        bytes.as_ptr(),
                                        code_ptr.add(p.offset),
                                        bytes.len(),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            for sym in obj.symbols() {
                if !sym.is_definition() {
                    continue;
                }
                if let Some(sec_idx) = sym.section_index() {
                    if let Some(p) = placements[oi].get(&sec_idx) {
                        let addr = code_ptr as usize + p.offset + sym.address() as usize;
                        if let Ok(name) = sym.name() {
                            let clean = normalize_sym_name(name);
                            let resolved = lookup_host(name).unwrap_or(addr);
                            sym_addrs.insert(name.to_string(), resolved);
                            if clean != name {
                                sym_addrs.insert(clean.to_string(), resolved);
                            }
                            if let Some(hex_addr) = clean.strip_prefix("fn_") {
                                if let Ok(guest_addr) = u32::from_str_radix(hex_addr, 16) {
                                    let fp: CompiledFn = unsafe { std::mem::transmute(resolved) };
                                    functions.insert(guest_addr, fp);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Lazy trampoline stub allocator (maps original target address -> stub address).
        let mut stubs: HashMap<usize, usize> = HashMap::new();
        let mut next_stub = 0usize;
        let mut get_or_create_stub = |target: usize| -> Result<usize> {
            if let Some(&s) = stubs.get(&target) {
                return Ok(s);
            }
            if next_stub >= max_stubs {
                return Err(CodegenError::Loader(
                    "trampoline stub pool exhausted".into(),
                ));
            }
            let off = stub_pool_base_off + next_stub * STUB_SIZE;
            next_stub += 1;
            let stub_ptr = unsafe { code_ptr.add(off) };
            unsafe { write_trampoline_stub(stub_ptr, target, arch) };
            let stub_addr = stub_ptr as usize;
            stubs.insert(target, stub_addr);
            Ok(stub_addr)
        };

        // Third pass: apply ELF / COFF / Mach-O relocations.
        for (oi, obj) in parsed.iter().enumerate() {
            for sec in obj.sections() {
                let Some(p) = placements[oi].get(&sec.index()) else {
                    continue;
                };
                for (rel_off, rel) in sec.relocations() {
                    let place = code_ptr as usize + p.offset + rel_off as usize;
                    let target_addr = match rel.target() {
                        RelocationTarget::Symbol(sym_idx) => {
                            let sym = obj
                                .symbol_by_index(sym_idx)
                                .map_err(|e| CodegenError::Loader(e.to_string()))?;
                            if sym.is_definition() {
                                if let Some(ov) = sym.name().ok().and_then(lookup_host) {
                                    ov
                                } else {
                                    let sec_idx = sym.section_index().ok_or_else(|| {
                                        CodegenError::Loader("symbol missing section".into())
                                    })?;
                                    let sp = placements[oi].get(&sec_idx).ok_or_else(|| {
                                        CodegenError::Loader("unmapped symbol section".into())
                                    })?;
                                    code_ptr as usize + sp.offset + sym.address() as usize
                                }
                            } else {
                                let name = sym
                                    .name()
                                    .map_err(|e| CodegenError::Loader(e.to_string()))?;
                                let clean = normalize_sym_name(name);
                                if let Some(&a) =
                                    sym_addrs.get(name).or_else(|| sym_addrs.get(clean))
                                {
                                    a
                                } else if let Some(a) = lookup_host(name) {
                                    a
                                } else {
                                    return Err(CodegenError::Loader(format!(
                                        "unresolved symbol: {name}"
                                    )));
                                }
                            }
                        }
                        RelocationTarget::Section(sec_idx) => {
                            let sp = placements[oi].get(&sec_idx).ok_or_else(|| {
                                CodegenError::Loader("unmapped reloc section".into())
                            })?;
                            code_ptr as usize + sp.offset
                        }
                        other => {
                            return Err(CodegenError::Loader(format!(
                                "unsupported relocation target: {other:?}"
                            )));
                        }
                    };

                    // `object` crate normalizes `addend` for COFF (-4..-9) and Mach-O x86-64 (-4).
                    let addend = rel.addend();
                    let val = (target_addr as i64).wrapping_add(addend);

                    match rel.flags() {
                        RelocationFlags::Elf { r_type } => match r_type {
                            // R_X86_64_64
                            1 => unsafe {
                                ptr::write_unaligned(place as *mut u64, val as u64);
                            },
                            // R_X86_64_PC32 | R_X86_64_PLT32
                            2 | 4 => {
                                let diff = match encode_pc32_delta(place, val) {
                                    Some(d) => d,
                                    None => {
                                        let stub = get_or_create_stub(target_addr)?;
                                        let stub_val = (stub as i64).wrapping_add(addend);
                                        encode_pc32_delta(place, stub_val).ok_or_else(|| {
                                            CodegenError::Loader(format!(
                                                "PC32 reloc out of range even with stub: target=0x{target_addr:x}"
                                            ))
                                        })?
                                    }
                                };
                                unsafe {
                                    ptr::write_unaligned(place as *mut i32, diff);
                                }
                            }
                            // R_X86_64_32
                            10 => unsafe {
                                ptr::write_unaligned(place as *mut u32, val as u32);
                            },
                            // R_X86_64_32S
                            11 => unsafe {
                                ptr::write_unaligned(place as *mut i32, val as i32);
                            },
                            other => {
                                return Err(CodegenError::Loader(format!(
                                    "unsupported ELF x86-64 relocation type {other}"
                                )));
                            }
                        },
                        RelocationFlags::Coff { typ } => match typ {
                            // IMAGE_REL_AMD64_ADDR64
                            1 => {
                                let implicit =
                                    unsafe { ptr::read_unaligned(place as *const i64) };
                                unsafe {
                                    ptr::write_unaligned(
                                        place as *mut u64,
                                        val.wrapping_add(implicit) as u64,
                                    );
                                }
                            }
                            // IMAGE_REL_AMD64_ADDR32
                            2 => {
                                let implicit =
                                    unsafe { ptr::read_unaligned(place as *const i32) } as i64;
                                unsafe {
                                    ptr::write_unaligned(
                                        place as *mut u32,
                                        val.wrapping_add(implicit) as u32,
                                    );
                                }
                            }
                            // IMAGE_REL_AMD64_REL32 ..= IMAGE_REL_AMD64_REL32_5
                            // (`object` already encodes -4..-9 into `rel.addend()`.)
                            4..=9 => {
                                let implicit =
                                    unsafe { ptr::read_unaligned(place as *const i32) } as i64;
                                let full_val = val.wrapping_add(implicit);
                                let diff = match encode_pc32_delta(place, full_val) {
                                    Some(d) => d,
                                    None if implicit == 0 => {
                                        let stub = get_or_create_stub(target_addr)?;
                                        let stub_val = (stub as i64).wrapping_add(addend);
                                        encode_pc32_delta(place, stub_val).ok_or_else(|| {
                                            CodegenError::Loader(format!(
                                                "COFF REL32 out of range even with stub: target=0x{target_addr:x}"
                                            ))
                                        })?
                                    }
                                    None => {
                                        return Err(CodegenError::Loader(format!(
                                            "COFF REL32 reloc out of range with implicit addend {implicit}: target=0x{target_addr:x}"
                                        )));
                                    }
                                };
                                unsafe {
                                    ptr::write_unaligned(place as *mut i32, diff);
                                }
                            }
                            other => {
                                return Err(CodegenError::Loader(format!(
                                    "unsupported COFF relocation type {other}"
                                )));
                            }
                        },
                        RelocationFlags::MachO {
                            r_type,
                            r_pcrel,
                            r_length,
                        } => match arch {
                            Architecture::Aarch64 => match r_type {
                                // ARM64_RELOC_UNSIGNED (0)
                                0 => {
                                    if r_length == 3 {
                                        let implicit =
                                            unsafe { ptr::read_unaligned(place as *const i64) };
                                        unsafe {
                                            ptr::write_unaligned(
                                                place as *mut u64,
                                                val.wrapping_add(implicit) as u64,
                                            );
                                        }
                                    } else {
                                        let implicit =
                                            unsafe { ptr::read_unaligned(place as *const i32) }
                                                as i64;
                                        unsafe {
                                            ptr::write_unaligned(
                                                place as *mut u32,
                                                val.wrapping_add(implicit) as u32,
                                            );
                                        }
                                    }
                                }
                                // ARM64_RELOC_BRANCH26 (2)
                                2 => {
                                    let insn =
                                        unsafe { ptr::read_unaligned(place as *const u32) };
                                    let patched = match encode_arm64_branch26(insn, place, val) {
                                        Ok(p) => p,
                                        Err(_) => {
                                            let stub = get_or_create_stub(target_addr)?;
                                            let stub_val = (stub as i64).wrapping_add(addend);
                                            encode_arm64_branch26(insn, place, stub_val)?
                                        }
                                    };
                                    unsafe {
                                        ptr::write_unaligned(place as *mut u32, patched);
                                    }
                                }
                                // ARM64_RELOC_PAGE21 (3)
                                3 => {
                                    let insn =
                                        unsafe { ptr::read_unaligned(place as *const u32) };
                                    let patched = encode_arm64_page21(insn, place, val)?;
                                    unsafe {
                                        ptr::write_unaligned(place as *mut u32, patched);
                                    }
                                }
                                // ARM64_RELOC_PAGEOFF12 (4)
                                4 => {
                                    let insn =
                                        unsafe { ptr::read_unaligned(place as *const u32) };
                                    let patched = encode_arm64_pageoff12(insn, val);
                                    unsafe {
                                        ptr::write_unaligned(place as *mut u32, patched);
                                    }
                                }
                                other => {
                                    return Err(CodegenError::Loader(format!(
                                        "unsupported Mach-O ARM64 relocation type {other} (pcrel={r_pcrel}, len={r_length})"
                                    )));
                                }
                            },
                            Architecture::X86_64 => match r_type {
                                // X86_64_RELOC_UNSIGNED (0)
                                0 => {
                                    if r_length == 3 {
                                        let implicit =
                                            unsafe { ptr::read_unaligned(place as *const i64) };
                                        unsafe {
                                            ptr::write_unaligned(
                                                place as *mut u64,
                                                val.wrapping_add(implicit) as u64,
                                            );
                                        }
                                    } else {
                                        let implicit =
                                            unsafe { ptr::read_unaligned(place as *const i32) }
                                                as i64;
                                        unsafe {
                                            ptr::write_unaligned(
                                                place as *mut u32,
                                                val.wrapping_add(implicit) as u32,
                                            );
                                        }
                                    }
                                }
                                // X86_64_RELOC_SIGNED (1) | X86_64_RELOC_BRANCH (2)
                                // (`object` already subtracts `1 << r_length` into `rel.addend()`.)
                                1 | 2 | 4 | 5 | 6 => {
                                    let implicit =
                                        unsafe { ptr::read_unaligned(place as *const i32) } as i64;
                                    let full_val = val.wrapping_add(implicit);
                                    let diff = match encode_pc32_delta(place, full_val) {
                                        Some(d) => d,
                                        None if implicit == 0 => {
                                            let stub = get_or_create_stub(target_addr)?;
                                            let stub_val = (stub as i64).wrapping_add(addend);
                                            encode_pc32_delta(place, stub_val).ok_or_else(|| {
                                                CodegenError::Loader(format!(
                                                    "Mach-O x86-64 reloc out of range even with stub: target=0x{target_addr:x}"
                                                ))
                                            })?
                                        }
                                        None => {
                                            return Err(CodegenError::Loader(format!(
                                                "Mach-O x86-64 reloc out of range: target=0x{target_addr:x}"
                                            )));
                                        }
                                    };
                                    unsafe {
                                        ptr::write_unaligned(place as *mut i32, diff);
                                    }
                                }
                                other => {
                                    return Err(CodegenError::Loader(format!(
                                        "unsupported Mach-O x86-64 relocation type {other} (pcrel={r_pcrel}, len={r_length})"
                                    )));
                                }
                            },
                            other_arch => {
                                return Err(CodegenError::Loader(format!(
                                    "unsupported Mach-O architecture: {other_arch:?}"
                                )));
                            }
                        },
                        other => {
                            return Err(CodegenError::Loader(format!(
                                "unsupported relocation flags: {other:?}"
                            )));
                        }
                    }
                }
            }
        }

        // Flip to RX (W^X!) and flush instruction caches where required.
        unsafe { os_mem::finalize_jit_rx(code_ptr, alloc_len) }
            .map_err(|e| CodegenError::Loader(e.to_string()))?;
        guard.armed = false;

        Ok(Self {
            code_ptr,
            code_len: alloc_len,
            functions,
        })
    }

    pub fn entry(&self, guest_addr: u32) -> Option<CompiledFn> {
        self.functions.get(&guest_addr).copied()
    }
}

impl Drop for LoadedModule {
    fn drop(&mut self) {
        unsafe {
            os_mem::free_jit(self.code_ptr, self.code_len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_macho_underscore_prefix() {
        assert_eq!(normalize_sym_name("_fn_00100000"), "fn_00100000");
        assert_eq!(normalize_sym_name("fn_00100000"), "fn_00100000");
        assert_eq!(normalize_sym_name("_rt_svc"), "rt_svc");
        assert_eq!(normalize_sym_name("rt_svc"), "rt_svc");
    }

    #[test]
    fn arm64_branch26_encoding() {
        // BL #0 = 0x9400_0000
        let insn = encode_arm64_branch26(0x9400_0000, 0x1000, 0x1010).unwrap();
        assert_eq!(insn, 0x9400_0004);
        // Negative offset (-8 bytes = -2 words)
        let back = encode_arm64_branch26(0x9400_0000, 0x1008, 0x1000).unwrap();
        assert_eq!(back, 0x97FF_FFFE);
        // Out of ±128 MiB range must fail cleanly (so trampoline stub triggers).
        assert!(encode_arm64_branch26(0x9400_0000, 0x1000, 0x1000 + 0x1000_0000).is_err());
    }

    #[test]
    fn arm64_page21_and_pageoff12_encoding() {
        // ADRP x0, +2 pages -> immlo=2 (bits 30:29), immhi=0
        let adrp = encode_arm64_page21(0x9000_0000, 0x1000, 0x3123).unwrap();
        assert_eq!((adrp >> 29) & 3, 2);
        assert_eq!((adrp >> 5) & 0x7_FFFF, 0);

        // ADD x0, x0, #0 (unscaled)
        let add = encode_arm64_pageoff12(0x9100_0000, 0x3123);
        assert_eq!((add >> 10) & 0xFFF, 0x123);

        // LDR x0, [x0, #0] (64-bit, size=3 -> shift 3)
        let ldr64 = encode_arm64_pageoff12(0xF940_0000, 0x3020);
        assert_eq!((ldr64 >> 10) & 0xFFF, 0x20 >> 3);

        // LDR q0, [x0, #0] (128-bit vector, size=0, is_vec=1, opc_hi=1 -> shift 4)
        let ldrq = encode_arm64_pageoff12(0x3DC0_0000, 0x3040);
        assert_eq!((ldrq >> 10) & 0xFFF, 0x40 >> 4);
    }

    #[test]
    fn pc32_delta_range_check() {
        assert_eq!(encode_pc32_delta(0x1000, 0x1000 - 4 + 0x20), Some(0x1C));
        assert_eq!(encode_pc32_delta(0x1000, 0x1_0000_0000), None);
    }
}
