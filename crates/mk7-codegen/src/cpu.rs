use std::ffi::c_void;
use std::io;
use std::ptr;

pub type DispatchFn = extern "C" fn(*mut CpuState, u32);
pub type SvcFn = extern "C" fn(*mut CpuState, u32);
pub type FallbackFn = extern "C" fn(*mut CpuState, u32);

/// Guest ARM11 + VFPv2 CPU state shared between Cranelift-compiled code and the Rust host runtime.
#[repr(C)]
pub struct CpuState {
    pub r: [u32; 16],         // 0..64
    pub n: u32,               // 64
    pub z: u32,               // 68
    pub c: u32,               // 72
    pub v: u32,               // 76
    pub s: [u32; 32],         // 80..208 (VFP s0..s31; d[i] aliases s[2i..2i+2])
    pub fpscr: u32,           // 208
    pub tls_ptr: u32,         // 212
    pub excl_addr: u32,       // 216
    pub excl_valid: u32,      // 220
    pub mem_base: *mut u8,    // 224
    pub exit_flag: u32,       // 232
    pub last_pc: u32,         // 236
    pub dispatch_fn: DispatchFn, // 240
    pub svc_fn: SvcFn,           // 248
    pub fallback_fn: FallbackFn, // 256
    pub ctx: *mut c_void,        // 264
    pub excl_val: u64,           // 272 (saved value from LDREX for atomic CAS in STREX)
}

pub const OFF_R: i32 = 0;
pub const OFF_N: i32 = 64;
pub const OFF_Z: i32 = 68;
pub const OFF_C: i32 = 72;
pub const OFF_V: i32 = 76;
pub const OFF_S: i32 = 80;
pub const OFF_FPSCR: i32 = 208;
pub const OFF_TLS: i32 = 212;
pub const OFF_EXCL_ADDR: i32 = 216;
pub const OFF_EXCL_VALID: i32 = 220;
pub const OFF_MEM_BASE: i32 = 224;
pub const OFF_EXIT_FLAG: i32 = 232;
pub const OFF_LAST_PC: i32 = 236;
pub const OFF_DISPATCH_FN: i32 = 240;
pub const OFF_SVC_FN: i32 = 248;
pub const OFF_FALLBACK_FN: i32 = 256;
pub const OFF_EXCL_VAL: i32 = 272;

impl CpuState {
    pub fn new(
        mem_base: *mut u8,
        dispatch_fn: DispatchFn,
        svc_fn: SvcFn,
        fallback_fn: FallbackFn,
        ctx: *mut c_void,
    ) -> Self {
        Self {
            r: [0; 16],
            n: 0,
            z: 0,
            c: 0,
            v: 0,
            s: [0; 32],
            fpscr: 0,
            tls_ptr: 0x1FF8_2000,
            excl_addr: 0,
            excl_valid: 0,
            mem_base,
            exit_flag: 0,
            last_pc: 0,
            dispatch_fn,
            svc_fn,
            fallback_fn,
            ctx,
            excl_val: 0,
        }
    }

    pub fn cpsr_nzcv(&self) -> u32 {
        ((self.n & 1) << 31)
            | ((self.z & 1) << 30)
            | ((self.c & 1) << 29)
            | ((self.v & 1) << 28)
    }

    pub fn set_cpsr_nzcv(&mut self, val: u32) {
        self.n = (val >> 31) & 1;
        self.z = (val >> 30) & 1;
        self.c = (val >> 29) & 1;
        self.v = (val >> 28) & 1;
    }

    pub fn f64_at(&self, d: u8) -> f64 {
        let i = (d as usize & 15) * 2;
        let bits = (self.s[i] as u64) | ((self.s[i + 1] as u64) << 32);
        f64::from_bits(bits)
    }

    pub fn set_f64_at(&mut self, d: u8, val: f64) {
        let i = (d as usize & 15) * 2;
        let bits = val.to_bits();
        self.s[i] = bits as u32;
        self.s[i + 1] = (bits >> 32) as u32;
    }
}

/// 4 GiB guest virtual address space reserved via `mmap(PROT_NONE)`.
/// Physical memory is only committed for 3DS regions actually enabled via `map_region`.
pub struct GuestMemory {
    base: *mut u8,
    size: usize,
}

unsafe impl Send for GuestMemory {}
unsafe impl Sync for GuestMemory {}

impl GuestMemory {
    pub const TOTAL_SIZE: usize = 0x1_0000_0000; // 4 GiB

    pub fn new() -> io::Result<Self> {
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                Self::TOTAL_SIZE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            base: ptr as *mut u8,
            size: Self::TOTAL_SIZE,
        })
    }

    pub fn base(&self) -> *mut u8 {
        self.base
    }

    /// Enable read+write access on a page-aligned guest address range.
    pub fn map_rw(&self, guest_addr: u32, len: usize) -> io::Result<()> {
        let start = (guest_addr as usize) & !0xFFF;
        let end = (guest_addr as usize + len + 0xFFF) & !0xFFF;
        let rc = unsafe {
            libc::mprotect(
                self.base.add(start) as *mut c_void,
                end - start,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Write bytes into an already-mapped guest address range.
    ///
    /// # Safety
    /// Caller must ensure `[guest_addr, guest_addr + data.len())` was mapped via `map_rw`.
    pub unsafe fn write_bytes(&self, guest_addr: u32, data: &[u8]) {
        ptr::copy_nonoverlapping(data.as_ptr(), self.base.add(guest_addr as usize), data.len());
    }

    /// Read bytes from an already-mapped guest address range.
    ///
    /// # Safety
    /// Caller must ensure `[guest_addr, guest_addr + len)` is mapped.
    pub unsafe fn read_bytes(&self, guest_addr: u32, len: usize) -> &[u8] {
        std::slice::from_raw_parts(self.base.add(guest_addr as usize), len)
    }

    /// Read a little-endian `u32` from an already-mapped guest address.
    ///
    /// # Safety
    /// Caller must ensure `[guest_addr, guest_addr + 4)` is mapped.
    pub unsafe fn read_u32(&self, guest_addr: u32) -> u32 {
        let p = self.base.add(guest_addr as usize) as *const u32;
        ptr::read_unaligned(p)
    }

    /// Write a little-endian `u32` to an already-mapped guest address.
    ///
    /// # Safety
    /// Caller must ensure `[guest_addr, guest_addr + 4)` is mapped.
    pub unsafe fn write_u32(&self, guest_addr: u32, val: u32) {
        let p = self.base.add(guest_addr as usize) as *mut u32;
        ptr::write_unaligned(p, val);
    }
}

impl Drop for GuestMemory {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.base as *mut c_void, self.size);
        }
    }
}
