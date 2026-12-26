use std::time::Instant;

use crate::dsp::{DspHleMixer, DspState};
use crate::fs::FsBackend;
use crate::handles::{
    HandleTable, KObject, ResetType, ServiceKind, HANDLE_CURRENT_PROCESS, HANDLE_CURRENT_THREAD,
    RESULT_INVALID_HANDLE, RESULT_OK, RESULT_TIMEOUT,
};
use crate::hid::HidInputState;
use crate::ipc::CmdBuf;
use crate::services::{dispatch_ipc, GpuBackend, NullGpuBackend, ServiceContext};
use crate::y2r::Y2rState;

pub const LINEAR_HEAP_BASE: u32 = 0x1400_0000;
pub const APP_HEAP_BASE: u32 = 0x0800_0000;
pub const VRAM_BASE: u32 = 0x1F00_0000;
pub const VRAM_SIZE: usize = 0x0060_0000;
pub const DSP_RAM_BASE: u32 = 0x1FF0_0000;
pub const DSP_RAM_SIZE: usize = 0x0008_0000;
pub const SHARED_PAGE_BASE: u32 = 0x1FF8_0000;
pub const TLS_BASE: u32 = 0x1FF8_2000;
pub const GSP_SHARED_MEM: u32 = 0x1FF9_0000;
pub const HID_SHARED_MEM: u32 = 0x1FF9_2000;
pub const MAIN_STACK_TOP: u32 = 0x1000_0000;

/// Cross-platform page-aligned RW commit helper for guest memory inside `mk7-kernel`.
unsafe fn commit_rw(mem_base: *mut u8, guest_addr: u32, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    #[cfg(unix)]
    {
        let raw_ps = libc::sysconf(libc::_SC_PAGESIZE);
        let ps = if raw_ps > 0 { raw_ps as usize } else { 4096 };
        let mask = ps - 1;
        let start = (guest_addr as usize) & !mask;
        let end = (guest_addr as usize + len + mask) & !mask;
        libc::mprotect(
            mem_base.add(start) as *mut libc::c_void,
            end - start,
            libc::PROT_READ | libc::PROT_WRITE,
        ) == 0
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
        use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
        let mut info: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut info);
        let ps = if info.dwPageSize > 0 {
            info.dwPageSize as usize
        } else {
            4096
        };
        let mask = ps - 1;
        let start = (guest_addr as usize) & !mask;
        let end = (guest_addr as usize + len + mask) & !mask;
        !VirtualAlloc(
            mem_base.add(start) as *const std::ffi::c_void,
            end - start,
            MEM_COMMIT,
            PAGE_READWRITE,
        )
        .is_null()
    }
}

/// Minimal register snapshot passed into SVC handlers so `mk7-kernel` stays decoupled from Cranelift.
pub struct SvcArgs<'a> {
    pub r: &'a mut [u32; 16],
    pub tls_ptr: u32,
    pub mem_base: *mut u8,
    pub exit_flag: &'a mut u32,
}

#[derive(Debug, Clone, Copy)]
pub struct PendingThread {
    pub tid: u32,
    pub entry: u32,
    pub arg: u32,
    pub sp: u32,
    pub tls: u32,
}

pub struct Kernel {
    pub handles: HandleTable,
    pub dsp: DspState,
    pub dsp_mixer: DspHleMixer,
    pub fs: FsBackend,
    pub hid: HidInputState,
    pub y2r: Y2rState,
    pub gpu: Box<dyn GpuBackend>,
    pub start_time: Instant,
    pub next_tid: u32,
    pub app_heap_end: u32,
    pub linear_heap_end: u32,
    pub gsp_event: u32,
    pub gsp_client_event: u32,
    pub gsp_mapped_va: u32,
    pub hid_mapped_va: u32,
    pub hid_events: [u32; 5],
    pub apt_lock_mutex: u32,
    pub apt_notify_event: u32,
    pub apt_param_event: u32,
    pub svc_log: Vec<u32>,
    pub service_log: Vec<String>,
    pub pending_threads: Vec<PendingThread>,
    pub process_id: u32,
    pub main_thread_priority: i32,
    pub current_tid: u32,
}

unsafe impl Send for Kernel {}

impl Default for Kernel {
    fn default() -> Self {
        Self::new()
    }
}

impl Kernel {
    pub fn new() -> Self {
        let mut handles = HandleTable::new();
        let gsp_event = handles.insert(KObject::Event {
            signaled: false,
            reset_type: ResetType::OneShot,
            name: "gsp_event",
        });
        let hid_events = [
            handles.insert(KObject::Event { signaled: false, reset_type: ResetType::OneShot, name: "hid0" }),
            handles.insert(KObject::Event { signaled: false, reset_type: ResetType::OneShot, name: "hid1" }),
            handles.insert(KObject::Event { signaled: false, reset_type: ResetType::OneShot, name: "hid2" }),
            handles.insert(KObject::Event { signaled: false, reset_type: ResetType::OneShot, name: "hid3" }),
            handles.insert(KObject::Event { signaled: false, reset_type: ResetType::OneShot, name: "hid4" }),
        ];
        let apt_lock_mutex = handles.insert(KObject::Mutex {
            locked: false,
            owner_tid: 0,
            lock_count: 0,
        });
        let apt_notify_event = handles.insert(KObject::Event {
            signaled: false,
            reset_type: ResetType::OneShot,
            name: "apt_notify",
        });
        let apt_param_event = handles.insert(KObject::Event {
            signaled: false,
            reset_type: ResetType::OneShot,
            name: "apt_param",
        });

        Self {
            handles,
            dsp: DspState::default(),
            dsp_mixer: DspHleMixer::new(),
            fs: FsBackend::new_stub(std::path::PathBuf::from("save/mk7.sav"), 0x80000),
            hid: HidInputState::default(),
            y2r: Y2rState {
                alpha: 0xFF,
                ..Default::default()
            },
            gpu: Box::new(NullGpuBackend),
            start_time: Instant::now(),
            next_tid: 2,
            app_heap_end: APP_HEAP_BASE,
            linear_heap_end: LINEAR_HEAP_BASE,
            gsp_event,
            gsp_client_event: 0,
            gsp_mapped_va: GSP_SHARED_MEM,
            hid_mapped_va: HID_SHARED_MEM,
            hid_events,
            apt_lock_mutex,
            apt_notify_event,
            apt_param_event,
            svc_log: Vec::new(),
            service_log: Vec::new(),
            pending_threads: Vec::new(),
            process_id: 0x20,
            main_thread_priority: 0x30,
            current_tid: 1,
        }
    }

    /// Push a 3DS VBlank (`PDC0 = 2`, `PDC1 = 3`) interrupt into GSP shared memory and wake
    /// the guest GSP thread.
    ///
    /// # Safety
    /// `mem_base + self.gsp_mapped_va` must be mapped RW for at least `0x1000` bytes.
    pub unsafe fn trigger_vblank(&mut self, mem_base: *mut u8) {
        if self.gsp_client_event == 0 {
            return;
        }
        let gsp = mem_base.add(self.gsp_mapped_va as usize);
        for irq in [2u8, 3u8] {
            let cur_cnt = *gsp.add(0x01) as usize;
            let cur_idx = *gsp.add(0x00) as usize;
            if cur_cnt < 0x34 {
                let slot = (cur_idx + cur_cnt) % 0x34;
                *gsp.add(0x0C + slot) = irq;
                *gsp.add(0x01) = (cur_cnt + 1) as u8;
            }
        }
        if let Some(KObject::Event { signaled, .. }) = self.handles.get_mut(self.gsp_client_event) {
            *signaled = true;
        }
        // Signal HID Pad (0) and Touch (1) update events every frame so waiters never stall.
        for &ev in &self.hid_events[..2] {
            if let Some(KObject::Event { signaled, .. }) = self.handles.get_mut(ev) {
                *signaled = true;
            }
        }
    }

    /// Advance one 3DS DSP audio frame (`160` stereo PCM16 samples @ `32,728 Hz`, ~`4.89 ms`):
    /// select the ARM11-written bank (higher `frame_counter` with u16 wraparound), mix into
    /// `out_stereo`, write `SourceStatus` / `DspStatus` / `FinalMixSamples` to the opposite bank,
    /// and signal registered DSP interrupt events so `nw::snd` keeps streaming smoothly.
    ///
    /// # Safety
    /// Guest DSP shared memory and audio sample buffers must be mapped RW in `mem_base`.
    pub unsafe fn tick_dsp_audio(
        &mut self,
        mem_base: *mut u8,
        master_gain: f32,
        out_stereo: &mut [i16],
    ) -> usize {
        if !self.dsp.component_loaded {
            return 0;
        }
        let bank0 = DSP_RAM_BASE;
        let bank1 = DSP_RAM_BASE + 0x2_0000;
        let fc0 = std::ptr::read_unaligned(mem_base.add(bank0 as usize) as *const u16);
        let fc1 = std::ptr::read_unaligned(mem_base.add(bank1 as usize) as *const u16);
        let read_idx = if fc0 == 0xFFFF && fc1 != 0xFFFE {
            1
        } else if fc1 == 0xFFFF && fc0 != 0xFFFE {
            0
        } else if fc0 > fc1 {
            0
        } else {
            1
        };
        let (read_bank, write_bank) = if read_idx == 0 {
            (bank0, bank1)
        } else {
            (bank1, bank0)
        };
        let n = self
            .dsp_mixer
            .tick_frame(mem_base, read_bank, write_bank, master_gain, out_stereo);
        // Never overwrite guest `frame_counter` — ARM11 owns it to choose the double-buffer bank.
        for &ev in &self.dsp.interrupt_events {
            if let Some(KObject::Event { signaled, .. }) = self.handles.get_mut(ev) {
                *signaled = true;
            }
        }
        n
    }

    pub fn set_gpu_backend(&mut self, backend: Box<dyn GpuBackend>) {
        self.gpu = backend;
    }

    /// Populate the 3DS kernel config memory page (`0x1FF8_0000`) and shared page (`0x1FF8_1000`).
    ///
    /// # Safety
    /// `mem_base + SHARED_PAGE_BASE` must be mapped RW for at least `0x2000` bytes.
    pub unsafe fn init_config_mem(&self, mem_base: *mut u8) {
        let cfg = mem_base.add(SHARED_PAGE_BASE as usize);
        let write_u32 = |off: usize, val: u32| {
            std::ptr::write_unaligned(cfg.add(off) as *mut u32, val);
        };
        write_u32(0x00, 0x0222_0000); // Kernel version 2.34
        write_u32(0x04, 0x0222_0000); // Update version
        write_u32(0x14, 0x0000_0001); // NS Title ID/mode
        write_u32(0x30, 0x0000_0000); // APPMEMTYPE = 0 (Old 3DS 64 MiB)
        write_u32(0x40, 0x0400_0000); // APPMEMALLOC = 64 MiB
        write_u32(0x44, 0x0400_0000); // App max mem
        write_u32(0x80, 0x0000_0001); // Unit info (retail)
    }

    /// 3DS ARM11 tick frequency (~268.111856 MHz).
    pub fn system_tick(&self) -> u64 {
        let nanos = self.start_time.elapsed().as_nanos();
        ((nanos * 268_111_856u128) / 1_000_000_000u128) as u64
    }

    /// Dispatch a 3DS Supervisor Call (SVC).
    pub fn handle_svc(&mut self, imm: u32, args: &mut SvcArgs<'_>) {
        if self.svc_log.len() < 2048 {
            self.svc_log.push(imm);
        }

        match imm {
            // ControlMemory(out_addr, addr0, addr1, size, op, perm)
            0x01 => {
                let op = args.r[0] & 0xFFFF;
                let addr0 = args.r[1];
                let size = (args.r[3] + 0xFFF) & !0xFFF;
                let is_linear = (args.r[0] & 0x0001_0000) != 0;
                let out_addr = if op == 1 /* MEMOP_FREE */ || addr0 != 0 {
                    addr0
                } else if is_linear {
                    let a = self.linear_heap_end;
                    self.linear_heap_end = self.linear_heap_end.wrapping_add(size);
                    a
                } else {
                    let a = self.app_heap_end;
                    self.app_heap_end = self.app_heap_end.wrapping_add(size);
                    a
                };
                if op != 1 && size > 0 {
                    let ok = unsafe { commit_rw(args.mem_base, out_addr, size as usize) };
                    if !ok {
                        eprintln!(
                            "mk7-kernel: ControlMemory commit_rw failed @0x{out_addr:08x} size=0x{size:x}"
                        );
                    }
                }
                args.r[0] = RESULT_OK;
                args.r[1] = out_addr;
            }
            // ExitProcess / Break
            0x03 | 0x3C => {
                if imm == 0x03 {
                    eprintln!("[svc EXIT] r0=0x{:08x} lr=0x{:08x}", args.r[0], args.r[14]);
                }
                *args.exit_flag = 1;
                args.r[0] = RESULT_OK;
            }
            // CreateThread(r0=prio, r1=entry, r2=arg, r3=stack_top, r4=proc_id)
            0x08 => {
                let tid = self.next_tid;
                self.next_tid += 1;
                let prio = args.r[0] as i32;
                let entry = args.r[1];
                let arg = args.r[2];
                // Give each spawned thread a clean 64 KiB private stack when r3 aliases arg (nn::os).
                let sp = if args.r[3] == arg || args.r[3] < 0x0100_0000 {
                    let s_base = MAIN_STACK_TOP - (tid + 1) * 0x20000;
                    let _ = unsafe { commit_rw(args.mem_base, s_base, 0x20000) };
                    s_base + 0x1F000
                } else {
                    args.r[3]
                };
                let tls = TLS_BASE.wrapping_add(tid * 0x200);
                // Ensure the thread's TLS page is mapped RW.
                let _ = unsafe { commit_rw(args.mem_base, tls & !0xFFF, 0x1000) };
                let h = self.handles.insert(KObject::Thread {
                    tid,
                    entry,
                    arg,
                    sp,
                    priority: prio,
                    tls,
                });
                self.pending_threads.push(PendingThread {
                    tid,
                    entry,
                    arg,
                    sp,
                    tls,
                });
                args.r[0] = RESULT_OK;
                args.r[1] = h;
            }
            // ExitThread
            0x09 => {
                *args.exit_flag = 1;
                args.r[0] = RESULT_OK;
            }
            // SleepThread(nanoseconds: r0 lo, r1 hi) -> handled outside mutex in rt_svc
            0x0A => {
                args.r[0] = RESULT_OK;
            }
            // GetThreadPriority
            0x0B => {
                args.r[0] = RESULT_OK;
                args.r[1] = self.main_thread_priority as u32;
            }
            // SetThreadPriority
            0x0C => {
                self.main_thread_priority = args.r[1] as i32;
                args.r[0] = RESULT_OK;
            }
            // CreateMutex
            0x13 => {
                let locked = args.r[1] != 0;
                let h = self.handles.insert(KObject::Mutex {
                    locked,
                    owner_tid: if locked { 1 } else { 0 },
                    lock_count: if locked { 1 } else { 0 },
                });
                args.r[0] = RESULT_OK;
                args.r[1] = h;
            }
            // ReleaseMutex
            0x14 => {
                if let Some(KObject::Mutex {
                    locked,
                    owner_tid,
                    lock_count,
                }) = self.handles.get_mut(args.r[0])
                {
                    *lock_count = lock_count.saturating_sub(1);
                    if *lock_count == 0 {
                        *locked = false;
                        *owner_tid = 0;
                    }
                    args.r[0] = RESULT_OK;
                } else {
                    args.r[0] = RESULT_INVALID_HANDLE;
                }
            }
            // CreateEvent
            0x17 => {
                let reset_type = match args.r[1] {
                    1 => ResetType::Sticky,
                    2 => ResetType::Pulse,
                    _ => ResetType::OneShot,
                };
                let h = self.handles.insert(KObject::Event {
                    signaled: false,
                    reset_type,
                    name: "user_event",
                });
                args.r[0] = RESULT_OK;
                args.r[1] = h;
            }
            // SignalEvent
            0x18 => {
                if let Some(KObject::Event { signaled, .. }) = self.handles.get_mut(args.r[0]) {
                    *signaled = true;
                    args.r[0] = RESULT_OK;
                } else {
                    args.r[0] = RESULT_INVALID_HANDLE;
                }
            }
            // ClearEvent
            0x19 => {
                if let Some(KObject::Event { signaled, .. }) = self.handles.get_mut(args.r[0]) {
                    *signaled = false;
                    args.r[0] = RESULT_OK;
                } else {
                    args.r[0] = RESULT_INVALID_HANDLE;
                }
            }
            // CreateMemoryBlock
            0x1E => {
                let addr = args.r[1];
                let size = args.r[2];
                let h = self.handles.insert(KObject::MemoryBlock {
                    addr,
                    size,
                    mapped_addr: None,
                });
                args.r[0] = RESULT_OK;
                args.r[1] = h;
            }
            // MapMemoryBlock(handle, addr, my_perm, other_perm)
            0x1F => {
                let h = args.r[0];
                let addr = args.r[1];
                let size = if let Some(KObject::MemoryBlock { size, .. }) = self.handles.get(h) {
                    *size
                } else {
                    0x2000
                };
                if addr != 0 && size > 0 {
                    let _ = unsafe {
                        commit_rw(args.mem_base, addr, ((size as usize) + 0xFFF) & !0xFFF)
                    };
                    if let Some(KObject::MemoryBlock { addr: src_addr, mapped_addr, .. }) = self.handles.get_mut(h) {
                        *mapped_addr = Some(addr);
                        // Keep GSP/HID base synced to whatever VA MK7 mapped.
                        if *src_addr == GSP_SHARED_MEM {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    args.mem_base.add(GSP_SHARED_MEM as usize),
                                    args.mem_base.add(addr as usize),
                                    0x1000,
                                );
                            }
                            self.gsp_mapped_va = addr;
                        } else if *src_addr == HID_SHARED_MEM {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    args.mem_base.add(HID_SHARED_MEM as usize),
                                    args.mem_base.add(addr as usize),
                                    0x2000,
                                );
                            }
                            self.hid_mapped_va = addr;
                        }
                    }
                }
                args.r[0] = RESULT_OK;
            }
            // UnmapMemoryBlock
            0x20 => {
                args.r[0] = RESULT_OK;
            }
            // CreateAddressArbiter
            0x21 => {
                let h = self.handles.insert(KObject::AddressArbiter);
                args.r[0] = RESULT_OK;
                args.r[1] = h;
            }
            // ArbitrateAddress(arbiter, addr, type, value, ns_lo, ns_hi)
            0x22 => {
                args.r[0] = RESULT_OK;
            }
            // CloseHandle
            0x23 => {
                let h = args.r[0];
                // IPC copy-handles share the server's raw handle ID without refcounting;
                // don't let a client CloseHandle destroy a persistent service-owned object.
                let service_owned = h == self.y2r.transfer_end_event
                    || h == self.gsp_event
                    || h == self.gsp_client_event
                    || h == self.apt_lock_mutex
                    || h == self.apt_notify_event
                    || h == self.apt_param_event
                    || self.hid_events.contains(&h)
                    || self.dsp.interrupt_events.contains(&h);
                if h != 0 && !service_owned {
                    self.handles.close(h);
                }
                args.r[0] = RESULT_OK;
            }
            // WaitSynchronization1
            0x24 => {
                let h = args.r[0];
                if self.handles.is_signaled(h) {
                    self.handles.consume_signal(h, self.current_tid.max(1));
                    args.r[0] = RESULT_OK;
                } else {
                    args.r[0] = RESULT_TIMEOUT;
                }
            }
            // WaitSynchronizationN
            0x25 => {
                let handles_ptr = args.r[1];
                let count = args.r[2] as usize;
                let mut found = None;
                for i in 0..count.min(64) {
                    let h = unsafe {
                        std::ptr::read_unaligned(
                            args.mem_base.add(handles_ptr as usize + i * 4) as *const u32
                        )
                    };
                    if self.handles.is_signaled(h) {
                        self.handles.consume_signal(h, self.current_tid.max(1));
                        found = Some(i as i32);
                        break;
                    }
                }
                if let Some(idx) = found {
                    args.r[0] = RESULT_OK;
                    args.r[1] = idx as u32;
                } else {
                    args.r[0] = RESULT_TIMEOUT;
                    args.r[1] = u32::MAX;
                }
            }
            // DuplicateHandle
            0x27 => {
                if let Some(nh) = self.handles.duplicate(args.r[1]) {
                    args.r[0] = RESULT_OK;
                    args.r[1] = nh;
                } else {
                    args.r[0] = RESULT_INVALID_HANDLE;
                }
            }
            // GetSystemTick
            0x28 => {
                let tick = self.system_tick();
                args.r[0] = tick as u32;
                args.r[1] = (tick >> 32) as u32;
            }
            // GetHandleInfo
            0x29 => {
                args.r[0] = RESULT_OK;
                args.r[1] = 0;
                args.r[2] = 0;
            }
            // ConnectToPort(out_handle, port_name_ptr)
            0x2D => {
                let name_ptr = args.r[1];
                let mut name_bytes = Vec::new();
                for i in 0..16u32 {
                    let b = unsafe { *args.mem_base.add((name_ptr + i) as usize) };
                    if b == 0 {
                        break;
                    }
                    name_bytes.push(b);
                }
                let name = String::from_utf8_lossy(&name_bytes).into_owned();
                let h = if name == "srv:" {
                    self.handles.insert(KObject::Session {
                        service: ServiceKind::Srv,
                    })
                } else {
                    self.handles.insert(KObject::Port { name })
                };
                args.r[0] = RESULT_OK;
                args.r[1] = h;
            }
            // SendSyncRequest
            0x32 => {
                let handle = args.r[0];
                let service = match self.handles.get(handle) {
                    Some(KObject::Session { service }) => Some(service.clone()),
                    _ => None,
                };
                if let Some(svc_kind) = service {
                    let mut cmd = unsafe { CmdBuf::read_from(args.mem_base, args.tls_ptr) };
                    let mut sctx = ServiceContext {
                        handles: &mut self.handles,
                        dsp: &mut self.dsp,
                        fs: &mut self.fs,
                        y2r: &mut self.y2r,
                        gpu: self.gpu.as_mut(),
                        gsp_event: self.gsp_event,
                        gsp_client_event: &mut self.gsp_client_event,
                        gsp_shared_mem: self.gsp_mapped_va,
                        hid_shared_mem: self.hid_mapped_va,
                        hid_events: self.hid_events,
                        apt_lock_mutex: self.apt_lock_mutex,
                        apt_notify_event: self.apt_notify_event,
                        apt_param_event: self.apt_param_event,
                        service_log: &mut self.service_log,
                    };
                    let words =
                        unsafe { dispatch_ipc(&svc_kind, &mut cmd, args.mem_base, &mut sctx) };
                    unsafe { cmd.write_to(args.mem_base, args.tls_ptr, words) };
                    args.r[0] = RESULT_OK;
                } else {
                    args.r[0] = RESULT_INVALID_HANDLE;
                }
            }
            // GetProcessId
            0x35 => {
                let _ = HANDLE_CURRENT_PROCESS;
                args.r[0] = RESULT_OK;
                args.r[1] = self.process_id;
            }
            // GetThreadId
            0x37 => {
                let _ = HANDLE_CURRENT_THREAD;
                args.r[0] = RESULT_OK;
                args.r[1] = self.current_tid.max(1);
            }
            // GetResourceLimit
            0x38 => {
                let h = self.handles.insert(KObject::ResourceLimit);
                args.r[0] = RESULT_OK;
                args.r[1] = h;
            }
            // GetResourceLimitLimitValues(out_values, handle, names, count)
            0x39 => {
                let out_ptr = args.r[0];
                let count = (args.r[3] as usize).min(16);
                for i in 0..count {
                    unsafe {
                        std::ptr::write_unaligned(
                            args.mem_base.add(out_ptr as usize + i * 8) as *mut u64,
                            0x0400_0000u64, // 64 MiB limit
                        );
                    }
                }
                args.r[0] = RESULT_OK;
            }
            // GetResourceLimitCurrentValues(out_values, handle, names, count)
            0x3A => {
                let out_ptr = args.r[0];
                let count = (args.r[3] as usize).min(16);
                for i in 0..count {
                    unsafe {
                        std::ptr::write_unaligned(
                            args.mem_base.add(out_ptr as usize + i * 8) as *mut u64,
                            0u64,
                        );
                    }
                }
                args.r[0] = RESULT_OK;
            }
            // OutputDebugString
            0x3D => {
                args.r[0] = RESULT_OK;
            }
            _ => {
                eprintln!("mk7-kernel: unhandled SVC 0x{imm:02x}");
                args.r[0] = RESULT_OK;
            }
        }
    }
}
