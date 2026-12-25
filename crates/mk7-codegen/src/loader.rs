use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;

use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget, SectionKind};

use crate::cpu::CpuState;
use crate::{CodegenError, Result};

pub type CompiledFn = extern "C" fn(*mut CpuState);

/// Pure-Rust ELF relocatable object loader that maps Cranelift `.o` shards directly into
/// executable memory via `mmap` + `mprotect(PROT_READ|PROT_EXEC)` (zero external linker needed).
pub struct LoadedModule {
    code_ptr: *mut u8,
    code_len: usize,
    /// Map from guest ARM11 entry address (`0x0010_0000`, etc.) to native x86-64 function pointer.
    pub functions: HashMap<u32, CompiledFn>,
}

unsafe impl Send for LoadedModule {}
unsafe impl Sync for LoadedModule {}

struct SectionPlacement {
    offset: usize,
    #[allow(dead_code)]
    len: usize,
}

impl LoadedModule {
    /// Load one or more ELF `.o` blobs produced by `cranelift-object` into executable memory.
    pub fn load_objects(
        objects: &[Vec<u8>],
        host_symbols: &HashMap<&'static str, usize>,
    ) -> Result<Self> {
        let parsed: Vec<object::File<'_>> = objects
            .iter()
            .map(|b| object::File::parse(b.as_slice()).map_err(|e| CodegenError::Loader(e.to_string())))
            .collect::<Result<Vec<_>>>()?;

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
                map.insert(sec.index(), SectionPlacement { offset: total_size, len: sz });
                total_size += sz;
            }
            placements.push(map);
        }

        let page_size = 4096usize;
        let alloc_len = ((total_size.max(page_size)) + page_size - 1) & !(page_size - 1);
        let code_ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                alloc_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if code_ptr == libc::MAP_FAILED {
            return Err(CodegenError::Loader(std::io::Error::last_os_error().to_string()));
        }
        let code_ptr = code_ptr as *mut u8;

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
                            let resolved = host_symbols.get(name).copied().unwrap_or(addr);
                            sym_addrs.insert(name.to_string(), resolved);
                            if let Some(hex_addr) = name.strip_prefix("fn_") {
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

        // Third pass: apply x86-64 relocations (resolving cross-shard & host symbols).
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
                                if let Some(&ov) = sym.name().ok().and_then(|n| host_symbols.get(n)) {
                                    ov
                                } else {
                                    let sec_idx = sym
                                        .section_index()
                                        .ok_or_else(|| CodegenError::Loader("symbol missing section".into()))?;
                                    let sp = placements[oi]
                                        .get(&sec_idx)
                                        .ok_or_else(|| CodegenError::Loader("unmapped symbol section".into()))?;
                                    code_ptr as usize + sp.offset + sym.address() as usize
                                }
                            } else {
                                let name = sym
                                    .name()
                                    .map_err(|e| CodegenError::Loader(e.to_string()))?;
                                if let Some(&a) = sym_addrs.get(name) {
                                    a
                                } else if let Some(&a) = host_symbols.get(name) {
                                    a
                                } else {
                                    unsafe {
                                        libc::munmap(code_ptr as *mut c_void, alloc_len);
                                    }
                                    return Err(CodegenError::Loader(format!(
                                        "unresolved symbol: {name}"
                                    )));
                                }
                            }
                        }
                        RelocationTarget::Section(sec_idx) => {
                            let sp = placements[oi]
                                .get(&sec_idx)
                                .ok_or_else(|| CodegenError::Loader("unmapped reloc section".into()))?;
                            code_ptr as usize + sp.offset
                        }
                        other => {
                            unsafe {
                                libc::munmap(code_ptr as *mut c_void, alloc_len);
                            }
                            return Err(CodegenError::Loader(format!(
                                "unsupported relocation target: {other:?}"
                            )));
                        }
                    };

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
                                let diff = val.wrapping_sub(place as i64);
                                if diff < i32::MIN as i64 || diff > i32::MAX as i64 {
                                    unsafe {
                                        libc::munmap(code_ptr as *mut c_void, alloc_len);
                                    }
                                    return Err(CodegenError::Loader(format!(
                                        "PC32 reloc out of range: 0x{diff:x}"
                                    )));
                                }
                                unsafe {
                                    ptr::write_unaligned(place as *mut i32, diff as i32);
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
                                unsafe {
                                    libc::munmap(code_ptr as *mut c_void, alloc_len);
                                }
                                return Err(CodegenError::Loader(format!(
                                    "unsupported x86-64 relocation type {other}"
                                )));
                            }
                        },
                        other => {
                            unsafe {
                                libc::munmap(code_ptr as *mut c_void, alloc_len);
                            }
                            return Err(CodegenError::Loader(format!(
                                "unsupported relocation flags: {other:?}"
                            )));
                        }
                    }
                }
            }
        }

        // Flip to RX (read + execute, no write — W^X!).
        let rc = unsafe { libc::mprotect(code_ptr as *mut c_void, alloc_len, libc::PROT_READ | libc::PROT_EXEC) };
        if rc != 0 {
            unsafe {
                libc::munmap(code_ptr as *mut c_void, alloc_len);
            }
            return Err(CodegenError::Loader(std::io::Error::last_os_error().to_string()));
        }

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
            libc::munmap(self.code_ptr as *mut c_void, self.code_len);
        }
    }
}
