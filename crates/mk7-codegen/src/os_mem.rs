//! Cross-platform virtual memory reservation, RW commit, and W^X JIT allocation helpers.
//!
//! - **Linux / Intel macOS**: `mmap` / `mprotect` / `munmap`
//! - **Apple Silicon macOS**: `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate`
//! - **Windows**: `VirtualAlloc` / `VirtualProtect` / `VirtualFree` + `FlushInstructionCache`

use std::io;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut std::ffi::c_void, len: usize);
}

/// Host OS page size in bytes (16 KiB on Apple Silicon, typically 4 KiB elsewhere).
pub fn page_size() -> usize {
    #[cfg(unix)]
    {
        let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if sz > 0 {
            sz as usize
        } else {
            4096
        }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
        let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
        unsafe { GetSystemInfo(&mut info) };
        if info.dwPageSize > 0 {
            info.dwPageSize as usize
        } else {
            4096
        }
    }
}

/// Round `len` up to the next host page boundary.
#[inline]
pub fn align_up_page(len: usize) -> usize {
    let ps = page_size();
    (len + ps - 1) & !(ps - 1)
}

/// Reserve a 4 GiB inaccessible guest virtual address space (zero physical RAM committed).
pub fn reserve_guest_4gb() -> io::Result<*mut u8> {
    const SIZE: usize = 0x1_0000_0000;
    #[cfg(unix)]
    {
        #[cfg(target_os = "linux")]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        #[cfg(not(target_os = "linux"))]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;

        let ptr = unsafe { libc::mmap(std::ptr::null_mut(), SIZE, libc::PROT_NONE, flags, -1, 0) };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(ptr as *mut u8)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_NOACCESS};
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) };
        if ptr.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(ptr as *mut u8)
    }
}

/// Commit/enable read+write access on a guest address range `[base + offset, base + offset + len)`.
///
/// # Safety
/// `base` must point to a reservation created by [`reserve_guest_4gb`] covering the aligned range.
pub unsafe fn commit_rw(base: *mut u8, offset: usize, len: usize) -> io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    let ps = page_size();
    let mask = ps - 1;
    let start = offset & !mask;
    let end = (offset + len + mask) & !mask;
    let aligned_len = end - start;

    #[cfg(unix)]
    {
        let rc = libc::mprotect(
            base.add(start) as *mut std::ffi::c_void,
            aligned_len,
            libc::PROT_READ | libc::PROT_WRITE,
        );
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
        let ptr = VirtualAlloc(
            base.add(start) as *const std::ffi::c_void,
            aligned_len,
            MEM_COMMIT,
            PAGE_READWRITE,
        );
        if ptr.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

/// Release a guest virtual address reservation created by [`reserve_guest_4gb`].
///
/// # Safety
/// `base` must be a valid pointer returned by [`reserve_guest_4gb`] and not used after this call.
pub unsafe fn release_guest(base: *mut u8, size: usize) {
    #[cfg(unix)]
    {
        libc::munmap(base as *mut std::ffi::c_void, size);
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
        let _ = size;
        VirtualFree(base as *mut std::ffi::c_void, 0, MEM_RELEASE);
    }
}

/// Allocate page-aligned writable memory intended to be finalized as executable code via [`finalize_jit_rx`].
///
/// On Apple Silicon (`aarch64-apple-darwin`), this allocates with `MAP_JIT` and switches the calling
/// thread into JIT-write mode (`pthread_jit_write_protect_np(0)`). Always pair with [`finalize_jit_rx`]
/// on the same thread before executing or returning.
pub fn alloc_jit_rw(len: usize) -> io::Result<*mut u8> {
    let aligned = align_up_page(len.max(1));
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                aligned,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_JIT,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        unsafe { pthread_jit_write_protect_np(0) };
        Ok(ptr as *mut u8)
    }
    #[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
    {
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                aligned,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(ptr as *mut u8)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE,
        };
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                aligned,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if ptr.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(ptr as *mut u8)
    }
}

/// Enable writing to a previously finalized `MAP_JIT` region on Apple Silicon (no-op on RWX-free OSes
/// where `alloc_jit_rw` is still writable before `finalize_jit_rx`).
///
/// # Safety
/// Must be paired with [`finalize_jit_rx`] on the same thread before executing code in the region.
pub unsafe fn begin_jit_write() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        pthread_jit_write_protect_np(0);
    }
}

/// Transition a region allocated by [`alloc_jit_rw`] to Read+Execute and flush instruction caches.
///
/// # Safety
/// `ptr` must point to an allocation of at least `align_up_page(len)` bytes returned by [`alloc_jit_rw`].
pub unsafe fn finalize_jit_rx(ptr: *mut u8, len: usize) -> io::Result<()> {
    let aligned = align_up_page(len.max(1));
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(ptr as *mut std::ffi::c_void, aligned);
        Ok(())
    }
    #[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
    {
        let rc = libc::mprotect(
            ptr as *mut std::ffi::c_void,
            aligned,
            libc::PROT_READ | libc::PROT_EXEC,
        );
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READ};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut old_protect = 0u32;
        let ok = VirtualProtect(
            ptr as *const std::ffi::c_void,
            aligned,
            PAGE_EXECUTE_READ,
            &mut old_protect,
        );
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        FlushInstructionCache(GetCurrentProcess(), ptr as *const std::ffi::c_void, aligned);
        Ok(())
    }
}

/// Transition a region to Read-Only (used for `.rodata` / `.data.rel.ro` sections).
///
/// # Safety
/// `ptr` must point to an allocation of at least `align_up_page(len)` bytes returned by [`alloc_jit_rw`].
#[allow(dead_code)]
pub unsafe fn finalize_ro(ptr: *mut u8, len: usize) -> io::Result<()> {
    let aligned = align_up_page(len.max(1));
    #[cfg(unix)]
    {
        let rc = libc::mprotect(ptr as *mut std::ffi::c_void, aligned, libc::PROT_READ);
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_READONLY};
        let mut old_protect = 0u32;
        let ok = VirtualProtect(
            ptr as *const std::ffi::c_void,
            aligned,
            PAGE_READONLY,
            &mut old_protect,
        );
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

/// Free a region allocated by [`alloc_jit_rw`].
///
/// # Safety
/// `ptr` must be a valid pointer returned by [`alloc_jit_rw`] and not executed or accessed afterwards.
pub unsafe fn free_jit(ptr: *mut u8, len: usize) {
    let aligned = align_up_page(len.max(1));
    #[cfg(unix)]
    {
        libc::munmap(ptr as *mut std::ffi::c_void, aligned);
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
        let _ = aligned;
        VirtualFree(ptr as *mut std::ffi::c_void, 0, MEM_RELEASE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_size_is_power_of_two() {
        let ps = page_size();
        assert!(ps >= 4096);
        assert!(ps.is_power_of_two());
        assert_eq!(align_up_page(1), ps);
        assert_eq!(align_up_page(ps), ps);
        assert_eq!(align_up_page(ps + 1), ps * 2);
    }
}
