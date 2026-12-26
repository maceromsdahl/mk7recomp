//! HLE implementations for all 30 ACI services declared by Mario Kart 7.

use crate::dsp::DspState;
use crate::fs::FsBackend;
use crate::handles::{
    HandleTable, KObject, ResetType, ServiceKind, RESULT_NOT_FOUND, RESULT_OK,
};
use crate::ipc::{ipc_cmd_id, ipc_desc_copy_handles, ipc_desc_move_handles, CmdBuf};
use crate::y2r::Y2rState;

/// Optional GPU backend hook implemented by `mk7-pica` (or a headless stub in tests).
pub trait GpuBackend {
    fn write_hw_regs(&mut self, _offset: u32, _data: &[u32]) {}
    fn write_hw_regs_with_mask(&mut self, _offset: u32, _values: &[u32], _masks: &[u32]) {}
    fn read_hw_regs(&mut self, _offset: u32, out: &mut [u32]) {
        out.fill(0);
    }
    fn set_buffer_swap(&mut self, _screen_id: u32, _addr_left: u32, _addr_right: u32, _stride: u32, _format: u32) {}
    fn trigger_cmd_req_queue(&mut self, _queue_mem: &[u8]) {}
    fn process_command_list(&mut self, _mem_base: *mut u8, list: &[u8]) {
        self.trigger_cmd_req_queue(list);
    }
    fn display_transfer(&mut self, _mem_base: *mut u8, _src: u32, _dst: u32, _in_dim: u32, _out_dim: u32, _flags: u32) {}
    #[allow(clippy::too_many_arguments)]
    fn texture_copy(&mut self, _mem_base: *mut u8, _src: u32, _dst: u32, _size: u32, _in_dim: u32, _out_dim: u32, _flags: u32) {}
    #[allow(clippy::too_many_arguments)]
    fn memory_fill(
        &mut self,
        _start1: u32,
        _val1: u32,
        _end1: u32,
        _start2: u32,
        _val2: u32,
        _end2: u32,
        _ctrl: u32,
    ) {}
}

pub struct NullGpuBackend;
impl GpuBackend for NullGpuBackend {}

pub struct ServiceContext<'a> {
    pub handles: &'a mut HandleTable,
    pub dsp: &'a mut DspState,
    pub fs: &'a mut FsBackend,
    pub y2r: &'a mut Y2rState,
    pub gpu: &'a mut dyn GpuBackend,
    pub gsp_event: u32,
    pub gsp_client_event: &'a mut u32,
    pub gsp_shared_mem: u32,
    pub hid_shared_mem: u32,
    pub hid_events: [u32; 5],
    pub apt_lock_mutex: u32,
    pub apt_notify_event: u32,
    pub apt_param_event: u32,
    pub service_log: &'a mut Vec<String>,
}

pub fn service_kind_for_name(name: &str) -> ServiceKind {
    match name {
        "srv:" => ServiceKind::Srv,
        "APT:U" | "APT:A" | "APT:S" => ServiceKind::Apt,
        "fs:USER" => ServiceKind::FsUser,
        "gsp::Gpu" => ServiceKind::GspGpu,
        "dsp::DSP" => ServiceKind::Dsp,
        "hid:USER" | "hid:SPVR" => ServiceKind::HidUser,
        "cfg:u" | "cfg:s" | "cfg:i" => ServiceKind::CfgU,
        "ptm:u" | "ptm:sysm" => ServiceKind::PtmU,
        "ndm:u" => ServiceKind::NdmU,
        "y2r:u" => ServiceKind::Y2rU,
        other => {
            let static_name = match other {
                "ac:u" => "ac:u",
                "boss:U" => "boss:U",
                "cam:u" => "cam:u",
                "cecd:u" => "cecd:u",
                "dlp:FKCL" => "dlp:FKCL",
                "dlp:SRVR" => "dlp:SRVR",
                "frd:u" => "frd:u",
                "http:C" => "http:C",
                "mic:u" => "mic:u",
                "news:u" => "news:u",
                "nwm::UDS" => "nwm::UDS",
                "pxi:dev" => "pxi:dev",
                "soc:U" => "soc:U",
                "ssl:C" => "ssl:C",
                "ldr:ro" => "ldr:ro",
                "ir:USER" => "ir:USER",
                "nim:aoc" => "nim:aoc",
                "am:app" => "am:app",
                "$hioFIO" => "$hioFIO",
                "$hostio0" => "$hostio0",
                "$hostio1" => "$hostio1",
                _ => "unknown",
            };
            ServiceKind::Stub(static_name)
        }
    }
}

/// Dispatch one IPC command sent via `svcSendSyncRequest` (`0x32`).
/// Returns `(result_code, response_word_count)`.
///
/// # Safety
/// `mem_base` must point to the base of a valid 4 GiB guest virtual address space
/// where referenced guest IPC buffers and shared-memory pages are mapped.
pub unsafe fn dispatch_ipc(
    kind: &ServiceKind,
    cmd: &mut CmdBuf,
    mem_base: *mut u8,
    ctx: &mut ServiceContext<'_>,
) -> usize {
    let cid = ipc_cmd_id(cmd.header());
    let msg = format!("{kind:?}::0x{cid:04x}");
    if ctx.service_log.len() < 1024 && !ctx.service_log.contains(&msg) {
        if ctx.service_log.len() >= 120 {
            eprintln!("[ipc new] {msg}");
        }
        ctx.service_log.push(msg);
    }

    match kind {
        ServiceKind::Srv => match cid {
            0x0001 => {
                // RegisterClient
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0002 => {
                // EnableNotification -> returns notification semaphore handle
                let h = ctx.handles.insert(KObject::Semaphore {
                    count: 0,
                    max_count: 16,
                });
                cmd.set_response_with_translate(cid, RESULT_OK, &[], &[ipc_desc_copy_handles(1), h])
            }
            0x0005 => {
                // GetServiceHandle
                let name = cmd.read_service_name();
                if ctx.service_log.len() < 128 {
                    let msg = format!("  -> GetServiceHandle(\"{name}\")");
                    ctx.service_log.push(msg);
                }
                let target_kind = service_kind_for_name(&name);
                if matches!(target_kind, ServiceKind::Stub("unknown")) && name.is_empty() {
                    cmd.set_response(cid, RESULT_NOT_FOUND, &[])
                } else {
                    let h = ctx.handles.insert(KObject::Session {
                        service: target_kind,
                    });
                    cmd.set_response_with_translate(
                        cid,
                        RESULT_OK,
                        &[],
                        &[ipc_desc_move_handles(1), h],
                    )
                }
            }
            0x000B => {
                // ReceiveNotification
                cmd.set_response(cid, RESULT_OK, &[0])
            }
            _ => cmd.set_response(cid, RESULT_OK, &[]),
        },
        ServiceKind::Apt => match cid {
            0x0001 => {
                // GetLockHandle
                let h = ctx.apt_lock_mutex;
                cmd.set_response_with_translate(
                    cid,
                    RESULT_OK,
                    &[0, 0, 0],
                    &[ipc_desc_copy_handles(1), h],
                )
            }
            0x0002 => {
                // Initialize -> returns notification & parameter event handles
                cmd.set_response_with_translate(
                    cid,
                    RESULT_OK,
                    &[],
                    &[
                        ipc_desc_copy_handles(2),
                        ctx.apt_notify_event,
                        ctx.apt_param_event,
                    ],
                )
            }
            0x0003 | 0x000B => {
                // Enable / NotifyToWait
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x000D | 0x000E => {
                // ReceiveParameter / GlanceParameter: report Wakeup (cmd=1) from Home Menu (0x101)
                // so the app exits its APT boot-wait loop cleanly.
                cmd.set_response_with_translate(
                    cid,
                    RESULT_OK,
                    &[0x101, 1, 0],
                    &[ipc_desc_move_handles(1), 0, 0x0002, 0],
                )
            }
            0x0043 => {
                // ReplySleepQuery / NotifyToWait
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0009 => {
                // IsRegistered -> registered = 1
                cmd.set_response(cid, RESULT_OK, &[1])
            }
            0x004B => {
                // AppletUtility
                cmd.set_response(cid, RESULT_OK, &[0])
            }
            0x004F => {
                // SetAppCpuTimeLimit
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0050 => {
                // GetAppCpuTimeLimit
                cmd.set_response(cid, RESULT_OK, &[30])
            }
            _ => cmd.set_response(cid, RESULT_OK, &[]),
        },
        ServiceKind::GspGpu => match cid {
            0x0001 => {
                // WriteHWRegs(offset, size, static_buf)
                let offset = cmd.words[1];
                let size_bytes = (cmd.words[2] as usize).min(0x200);
                let ptr = cmd.words[4];
                if ptr != 0 && size_bytes >= 4 {
                    let count = size_bytes / 4;
                    let mut regs = vec![0u32; count];
                    unsafe {
                        let src = mem_base.add(ptr as usize) as *const u32;
                        for (i, r) in regs.iter_mut().enumerate() {
                            *r = std::ptr::read_unaligned(src.add(i));
                        }
                    }
                    ctx.gpu.write_hw_regs(offset, &regs);
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0002 => {
                // WriteHWRegsWithMask
                let offset = cmd.words[1];
                let size_bytes = (cmd.words[2] as usize).min(0x200);
                let ptr_v = cmd.words[4];
                let ptr_m = cmd.words[6];
                if ptr_v != 0 && ptr_m != 0 && size_bytes >= 4 {
                    let count = size_bytes / 4;
                    let mut vals = vec![0u32; count];
                    let mut masks = vec![0u32; count];
                    unsafe {
                        let sv = mem_base.add(ptr_v as usize) as *const u32;
                        let sm = mem_base.add(ptr_m as usize) as *const u32;
                        for i in 0..count {
                            vals[i] = std::ptr::read_unaligned(sv.add(i));
                            masks[i] = std::ptr::read_unaligned(sm.add(i));
                        }
                    }
                    ctx.gpu.write_hw_regs_with_mask(offset, &vals, &masks);
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0004 => {
                // ReadHWRegs
                let offset = cmd.words[1];
                let size_bytes = (cmd.words[2] as usize).min(0x200);
                let ptr = {
                    let s = cmd.static_buf_ptr(0);
                    if s != 0 { s } else { cmd.words[4] }
                };
                if ptr != 0 && size_bytes >= 4 {
                    let count = size_bytes / 4;
                    let mut out = vec![0u32; count];
                    ctx.gpu.read_hw_regs(offset, &mut out);
                    unsafe {
                        let dst = mem_base.add(ptr as usize) as *mut u32;
                        for (i, &v) in out.iter().enumerate() {
                            std::ptr::write_unaligned(dst.add(i), v);
                        }
                    }
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0005 => {
                // SetBufferSwap(screen_id, FramebufferInfo)
                let screen_id = cmd.words[1];
                let addr_l = cmd.words[3];
                let addr_r = cmd.words[4];
                let stride = cmd.words[5];
                let format = cmd.words[6];
                ctx.gpu.set_buffer_swap(screen_id, addr_l, addr_r, stride, format);
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x000B => {
                // SetLcdForceBlack(flags)
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0008 => {
                // FlushDataCache (no-op on coherent x86-64)
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0009 => {
                // InvalidateDataCache (no-op on coherent x86-64)
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x000C => {
                // TriggerCmdReqQueue: execute GX command packets from GSP shared mem + 0x800.
                let queue_mem = unsafe {
                    std::slice::from_raw_parts(mem_base.add(ctx.gsp_shared_mem as usize), 0x1000)
                };
                // GX CmdBufHeader is at offset 0x800 (u8 index, u8 count, u16 unused)
                let gx_idx = queue_mem[0x800] as usize;
                let gx_cnt = queue_mem[0x801] as usize;
                let mut irqs_to_push: Vec<u8> = Vec::with_capacity(gx_cnt.min(15));
                for c in 0..gx_cnt.min(15) {
                    let slot = (gx_idx + c) % 15;
                    let off = 0x820 + slot * 0x20;
                    if off + 0x20 <= queue_mem.len() {
                        let cmd_id = queue_mem[off];
                        let w1 = u32::from_le_bytes(queue_mem[off + 4..off + 8].try_into().unwrap());
                        let w2 = u32::from_le_bytes(queue_mem[off + 8..off + 12].try_into().unwrap());
                        let w3 = u32::from_le_bytes(queue_mem[off + 12..off + 16].try_into().unwrap());
                        let w4 = u32::from_le_bytes(queue_mem[off + 16..off + 20].try_into().unwrap());
                        let w5 = u32::from_le_bytes(queue_mem[off + 20..off + 24].try_into().unwrap());
                        let w6 = u32::from_le_bytes(queue_mem[off + 24..off + 28].try_into().unwrap());
                        let w7 = u32::from_le_bytes(queue_mem[off + 28..off + 32].try_into().unwrap());
                        match cmd_id {
                            0x00 if w1 != 0 && w2 != 0 && w3 > 0 => {
                                // REQUEST_DMA(src=w1, dst=w2, size=w3)
                                unsafe {
                                    std::ptr::copy(
                                        mem_base.add(w1 as usize),
                                        mem_base.add(w2 as usize),
                                        w3 as usize,
                                    );
                                }
                                irqs_to_push.push(6); // DMA
                            }
                            0x01 if w1 != 0 && w2 > 0 => {
                                // PROCESS_COMMAND_LIST(cmd_addr=w1, size=w2)
                                let list = unsafe {
                                    std::slice::from_raw_parts(mem_base.add(w1 as usize), w2 as usize)
                                };
                                ctx.gpu.process_command_list(mem_base, list);
                                irqs_to_push.push(5); // P3D
                            }
                            0x02 => {
                                // MEMORY_FILL(start1=w1, val1=w2, end1=w3, start2=w4, val2=w5, end2=w6, ctrl=w7)
                                let fill_region = |start: u32, val: u32, end: u32, width: u32| {
                                    if start != 0 && end > start {
                                        let len = (end - start) as usize;
                                        unsafe {
                                            let p = mem_base.add(start as usize);
                                            match width {
                                                0 => {
                                                    let v16 = val as u16;
                                                    for i in (0..len).step_by(2) {
                                                        if i + 2 <= len {
                                                            std::ptr::write_unaligned(p.add(i) as *mut u16, v16);
                                                        }
                                                    }
                                                }
                                                1 => {
                                                    let b0 = val as u8;
                                                    let b1 = (val >> 8) as u8;
                                                    let b2 = (val >> 16) as u8;
                                                    for i in (0..len).step_by(3) {
                                                        if i + 3 <= len {
                                                            *p.add(i) = b0;
                                                            *p.add(i + 1) = b1;
                                                            *p.add(i + 2) = b2;
                                                        }
                                                    }
                                                }
                                                _ => {
                                                    for i in (0..len).step_by(4) {
                                                        if i + 4 <= len {
                                                            std::ptr::write_unaligned(p.add(i) as *mut u32, val);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                };
                                fill_region(w1, w2, w3, (w7 >> 8) & 3);
                                fill_region(w4, w5, w6, (w7 >> 24) & 3);
                                ctx.gpu.memory_fill(w1, w2, w3, w4, w5, w6, w7);
                                if w1 != 0 {
                                    irqs_to_push.push(0); // PSC0
                                }
                                if w4 != 0 {
                                    irqs_to_push.push(1); // PSC1
                                }
                            }
                            0x03 => {
                                // DISPLAY_TRANSFER(in_addr=w1, out_addr=w2, in_dim=w3, out_dim=w4, flags=w5)
                                ctx.gpu.display_transfer(mem_base, w1, w2, w3, w4, w5);
                                irqs_to_push.push(4); // PPF
                            }
                            0x04 => {
                                // TEXTURE_COPY(in_addr=w1, out_addr=w2, size=w3, in_dim=w4, out_dim=w5, flags=w6)
                                ctx.gpu.texture_copy(mem_base, w1, w2, w3, w4, w5, w6);
                                irqs_to_push.push(4); // PPF
                            }
                            _ => {}
                        }
                    }
                }
                // Reset queue count to 0 and push completion IRQs (0=PSC0,1=PSC1,2=PDC0,3=PDC1,4=PPF,5=P3D,6=DMA).
                unsafe {
                    let gsp = mem_base.add(ctx.gsp_shared_mem as usize);
                    *gsp.add(0x801) = 0;
                    if irqs_to_push.is_empty() {
                        irqs_to_push.push(5);
                    }
                    for irq in irqs_to_push {
                        let cur_cnt = *gsp.add(0x01) as usize;
                        let cur_idx = *gsp.add(0x00) as usize;
                        if cur_cnt < 0x34 {
                            let slot = (cur_idx + cur_cnt) % 0x34;
                            *gsp.add(0x0C + slot) = irq;
                            *gsp.add(0x01) = (cur_cnt + 1) as u8;
                        }
                    }
                }
                if let Some(KObject::Event { signaled, .. }) = ctx.handles.get_mut(ctx.gsp_event) {
                    *signaled = true;
                }
                if *ctx.gsp_client_event != 0 {
                    if let Some(KObject::Event { signaled, .. }) =
                        ctx.handles.get_mut(*ctx.gsp_client_event)
                    {
                        *signaled = true;
                    }
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0013 => {
                // RegisterInterruptRelayQueue(flags, [desc_copy_handle, client_event_handle])
                // Store client event so VBlank/P3D/PSC0 interrupts wake MK7, and return shm handle.
                let client_ev = cmd.words[3];
                *ctx.gsp_client_event = client_ev;
                if client_ev != 0 {
                    if let Some(KObject::Event { signaled, .. }) = ctx.handles.get_mut(client_ev) {
                        *signaled = true;
                    }
                    // Also seed GSP shared-memory interrupt queue with VBlank ready
                    unsafe {
                        let gsp = mem_base.add(ctx.gsp_shared_mem as usize);
                        // Header: index=0, count=1, error=0, entry[0] @ 0x0C = VBlank (2)
                        std::ptr::write_unaligned(gsp.add(0x00), 0);
                        std::ptr::write_unaligned(gsp.add(0x01), 1);
                        std::ptr::write_unaligned(gsp.add(0x02), 0);
                        std::ptr::write_unaligned(gsp.add(0x0C), 2);
                    }
                }
                let shm = ctx.handles.insert(KObject::MemoryBlock {
                    addr: ctx.gsp_shared_mem,
                    size: 0x1000,
                    mapped_addr: Some(ctx.gsp_shared_mem),
                });
                cmd.set_response_with_translate(
                    cid,
                    RESULT_OK,
                    &[0],
                    &[ipc_desc_move_handles(1), shm],
                )
            }
            0x0016 => {
                // AcquireRight
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0017 => {
                // ReleaseRight
                cmd.set_response(cid, RESULT_OK, &[])
            }
            _ => cmd.set_response(cid, RESULT_OK, &[]),
        },
        ServiceKind::Dsp => match cid {
            0x0001 => {
                // RecvData
                cmd.set_response(cid, RESULT_OK, &[0])
            }
            0x0002 => {
                // RecvDataIsReady -> ready = 1
                cmd.set_response(cid, RESULT_OK, &[1])
            }
            0x0007 => {
                // SetSemaphore: signal registered DSP interrupt events so audio init completes.
                ctx.dsp.semaphore_value = cmd.words[1] as u16;
                for &ev in &ctx.dsp.interrupt_events {
                    if let Some(KObject::Event { signaled, .. }) = ctx.handles.get_mut(ev) {
                        *signaled = true;
                    }
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x000C => {
                // ConvertProcessAddressFromDspDram
                let dsp_addr = cmd.words[1];
                let proc_addr = 0x1FF0_0000u32.wrapping_add((dsp_addr & 0x3_FFFF).wrapping_mul(2));
                cmd.set_response(cid, RESULT_OK, &[proc_addr])
            }
            0x000D => {
                // WriteProcessPipe: queue standard 3DS audio DSP init response on ch=2.
                let channel = (cmd.words[1] as usize) & 7;
                let size = (cmd.words[2] as usize).min(0x400);
                let ptr = cmd.words[4];
                if ptr != 0 && size > 0 {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(mem_base.add(ptr as usize), size)
                    };
                    if channel == 2 && size >= 1 && bytes[0] == 0 {
                        // Clean, non-overlapping 15-region DSP shared-memory word-offset table
                        // (u16 count=15 + 15 u16 DSP word offsets inside each 0x8000-byte bank).
                        ctx.dsp.pipe_data[2].clear();
                        ctx.dsp.pipe_data[2].extend_from_slice(&15u16.to_le_bytes());
                        for r in crate::dsp::DSP_REGION_WORD_OFFSETS {
                            ctx.dsp.pipe_data[2].extend_from_slice(&r.to_le_bytes());
                        }
                    } else {
                        ctx.dsp.pipe_data[channel].extend_from_slice(bytes);
                    }
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x000E | 0x0010 => {
                // ReadPipe / ReadPipeIfPossible(channel, peer, size) -> writes into static buffer 0 (`tls + 0x180`).
                let channel = (cmd.words[1] as usize) & 7;
                let size = (cmd.words[3] as usize & 0xFFFF).min(0x400);
                let sptr = cmd.static_buf_ptr(0);
                let ptr = if sptr != 0 { sptr } else { cmd.words[5] };
                let avail = ctx.dsp.pipe_data[channel].len().min(size);
                if ptr != 0 && avail > 0 {
                    let chunk: Vec<u8> = ctx.dsp.pipe_data[channel].drain(..avail).collect();
                    unsafe {
                        std::ptr::copy_nonoverlapping(chunk.as_ptr(), mem_base.add(ptr as usize), avail);
                    }
                }
                cmd.set_response(cid, RESULT_OK, &[avail as u32])
            }
            0x000F => {
                // GetPipeReadableSize
                let channel = (cmd.words[1] as usize) & 7;
                cmd.set_response(cid, RESULT_OK, &[ctx.dsp.pipe_data[channel].len() as u32])
            }
            0x0011 => {
                // LoadComponent
                ctx.dsp.component_loaded = true;
                cmd.set_response(cid, RESULT_OK, &[1])
            }
            0x0012 => {
                // UnloadComponent
                ctx.dsp.component_loaded = false;
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0013 | 0x0015 => {
                // RegisterInterruptEvents(interrupt, channel, desc, event_handle)
                let ev = cmd.words[4];
                if ev != 0 {
                    if let Some(KObject::Event { signaled, .. }) = ctx.handles.get_mut(ev) {
                        *signaled = true;
                        if !ctx.dsp.interrupt_events.contains(&ev) {
                            ctx.dsp.interrupt_events.push(ev);
                        }
                    }
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0014 | 0x0016 => {
                // GetSemaphoreHandle / GetSemaphoreEventHandle
                let ev = ctx.handles.insert(KObject::Event {
                    signaled: true,
                    reset_type: ResetType::OneShot,
                    name: "dsp_sem",
                });
                cmd.set_response_with_translate(
                    cid,
                    RESULT_OK,
                    &[],
                    &[ipc_desc_copy_handles(1), ev],
                )
            }
            0x0017 => {
                // SetSemaphoreMask
                ctx.dsp.semaphore_mask = cmd.words[1] as u16;
                cmd.set_response(cid, RESULT_OK, &[])
            }
            _ => cmd.set_response(cid, RESULT_OK, &[]),
        },
        ServiceKind::HidUser => match cid {
            0x000A => {
                // GetIPCHandles -> shared mem + 5 events
                let shm = ctx.handles.insert(KObject::MemoryBlock {
                    addr: ctx.hid_shared_mem,
                    size: 0x2000,
                    mapped_addr: Some(ctx.hid_shared_mem),
                });
                cmd.set_response_with_translate(
                    cid,
                    RESULT_OK,
                    &[],
                    &[
                        ipc_desc_copy_handles(6),
                        shm,
                        ctx.hid_events[0],
                        ctx.hid_events[1],
                        ctx.hid_events[2],
                        ctx.hid_events[3],
                        ctx.hid_events[4],
                    ],
                )
            }
            _ => cmd.set_response(cid, RESULT_OK, &[]),
        },
        ServiceKind::CfgU => match cid {
            0x0001 => {
                // GetConfigInfoBlk2: fill output buffer with safe defaults (EN=1, USA=1).
                let size = cmd.words[1] as usize;
                let blk_id = cmd.words[2];
                let ptr = {
                    let s = cmd.static_buf_ptr(0);
                    if s != 0 { s } else { cmd.words[4] }
                };
                if ptr != 0 && size > 0 {
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut(mem_base.add(ptr as usize), size);
                        dst.fill(0);
                        match blk_id {
                            0x0005_0005 if size >= 0x20 => {
                                // StereoCameraSettings (3DS physical LCD geometry, 8x f32 in mm):
                                // IPD, eye-to-screen, top width/height, etc. Without this, MK7's
                                // stereo projection builder (`0x00230244`) divides by 0 -> NaN!
                                const STEREO_CFG: [f32; 8] = [
                                    62.0, 289.0, 76.8, 46.08, 10.0, 5.0, 55.58, 41.58,
                                ];
                                for (i, &val) in STEREO_CFG.iter().enumerate() {
                                    dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
                                }
                            }
                            0x000A_0002 if size >= 1 => dst[0] = 1, // Language: English
                            0x000B_0000 if size >= 1 => dst[0] = 1, // Country/Region: USA
                            0x000F_0004 if size >= 1 => dst[0] = 0, // Original 3DS model
                            _ => {}
                        }
                    }
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0002 => {
                // SecureInfoGetRegion -> 1 (USA)
                cmd.set_response(cid, RESULT_OK, &[1])
            }
            _ => cmd.set_response(cid, RESULT_OK, &[]),
        },
        ServiceKind::FsUser => match cid {
            0x0801 => {
                // InitializeWithSdkVersion
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0802 | 0x0803 => {
                // OpenFile (0x0802) / OpenFileDirectly (0x0803)
                let (path_ty, path_sz, path_ptr) = if cid == 0x0803 {
                    (cmd.words[5], cmd.words[6] as usize, cmd.words[10])
                } else {
                    (cmd.words[4], cmd.words[5] as usize, cmd.words[9])
                };
                let path_str = if path_ptr != 0 && path_sz > 0 && path_sz < 512 {
                    let bytes = unsafe { std::slice::from_raw_parts(mem_base.add(path_ptr as usize), path_sz) };
                    match path_ty {
                        3 => String::from_utf8_lossy(bytes).trim_end_matches('\0').to_string(),
                        4 => {
                            let u16s: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                            String::from_utf16_lossy(&u16s).trim_end_matches('\0').to_string()
                        }
                        _ => format!("<bin:{path_sz}B>"),
                    }
                } else {
                    String::new()
                };
                // Archive ID is w2 for OpenFileDirectly; for OpenFile, check w2..w3 handle.
                if cid == 0x0803 && cmd.words[2] == 0x2345_678A {
                    // Shared font / system archive (not present on clean bring-your-own-CIA Linux host).
                    return cmd.set_response(cid, RESULT_NOT_FOUND, &[]);
                }
                let is_romfs = if cid == 0x0803 {
                    cmd.words[2] == 0x0000_0003
                } else {
                    cmd.words[2] == 1
                };
                let fid = if is_romfs {
                    ctx.fs.open_raw_romfs()
                } else {
                    let flags = if cid == 0x0803 { cmd.words[7] } else { cmd.words[6] };
                    let arch = if cid == 0x0803 {
                        ctx.fs.open_archive_by_id(cmd.words[2])
                    } else {
                        cmd.words[2] as u64
                    };
                    match ctx.fs.open_archive_file(arch, &path_str, flags) {
                        Some(id) => id,
                        None => return cmd.set_response(cid, RESULT_NOT_FOUND, &[]),
                    }
                };
                let h = ctx.handles.insert(KObject::Session {
                    service: ServiceKind::FsFile(fid),
                });
                cmd.set_response_with_translate(
                    cid,
                    RESULT_OK,
                    &[],
                    &[ipc_desc_move_handles(1), h],
                )
            }
            0x084C => {
                // FormatSaveData
                ctx.fs.format_savedata();
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0861 => {
                // SetPriority
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0862 => {
                // InitializeWithSdkVersion / GetPriority
                cmd.set_response(cid, RESULT_OK, &[0])
            }
            0x080C => {
                // OpenArchive(archive_id, path_ty, path_sz, desc, path_ptr)
                let archive_id = cmd.words[1];
                let ah = ctx.fs.open_archive_by_id(archive_id);
                if archive_id == 0x0000_0007 {
                    ctx.fs.ensure_default_mii_db();
                }
                cmd.set_response(cid, RESULT_OK, &[ah as u32, (ah >> 32) as u32])
            }
            0x080E => {
                // CloseArchive
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x080B => {
                // OpenDirectory(archive_lo, archive_hi, path_ty, path_sz, desc, path_ptr)
                let arch = cmd.words[1] as u64;
                let path_ty = cmd.words[3];
                let path_sz = cmd.words[4] as usize;
                let path_ptr = cmd.words[6];
                let path_str = if path_ptr != 0 && path_sz > 0 && path_sz < 512 {
                    let bytes = unsafe { std::slice::from_raw_parts(mem_base.add(path_ptr as usize), path_sz) };
                    match path_ty {
                        3 => String::from_utf8_lossy(bytes).trim_end_matches('\0').to_string(),
                        4 => {
                            let u16s: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                            String::from_utf16_lossy(&u16s).trim_end_matches('\0').to_string()
                        }
                        _ => String::new(),
                    }
                } else {
                    String::new()
                };
                match ctx.fs.open_dir(arch, &path_str) {
                    Some(did) => {
                        let h = ctx.handles.insert(KObject::Session {
                            service: ServiceKind::FsDir(did),
                        });
                        cmd.set_response_with_translate(
                            cid,
                            RESULT_OK,
                            &[],
                            &[ipc_desc_move_handles(1), h],
                        )
                    }
                    None => cmd.set_response(cid, RESULT_NOT_FOUND, &[]),
                }
            }
            0x0808 => {
                // CreateFile(tx, archive_lo, archive_hi, path_ty, path_sz, attr, size_lo, size_hi, desc, path_ptr)
                let arch = cmd.words[2] as u64;
                let path_ty = cmd.words[4];
                let path_sz = cmd.words[5] as usize;
                let size = cmd.words[7] as usize;
                let path_ptr = cmd.words[10];
                let path_str = if path_ptr != 0 && path_sz > 0 && path_sz < 512 {
                    let bytes = unsafe { std::slice::from_raw_parts(mem_base.add(path_ptr as usize), path_sz) };
                    match path_ty {
                        3 => String::from_utf8_lossy(bytes).trim_end_matches('\0').to_string(),
                        4 => {
                            let u16s: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                            String::from_utf16_lossy(&u16s).trim_end_matches('\0').to_string()
                        }
                        _ => String::new(),
                    }
                } else {
                    String::new()
                };
                if !path_str.is_empty() {
                    ctx.fs.create_archive_file(arch, &path_str, size);
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0809 => {
                // CreateDirectory(tx, archive_lo, archive_hi, path_ty, path_sz, attr, desc, path_ptr)
                let arch = cmd.words[2] as u64;
                let path_ty = cmd.words[4];
                let path_sz = cmd.words[5] as usize;
                let path_ptr = cmd.words[8];
                let path_str = if path_ptr != 0 && path_sz > 0 && path_sz < 512 {
                    let bytes = unsafe { std::slice::from_raw_parts(mem_base.add(path_ptr as usize), path_sz) };
                    match path_ty {
                        3 => String::from_utf8_lossy(bytes).trim_end_matches('\0').to_string(),
                        4 => {
                            let u16s: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
                            String::from_utf16_lossy(&u16s).trim_end_matches('\0').to_string()
                        }
                        _ => String::new(),
                    }
                } else {
                    String::new()
                };
                ctx.fs.create_archive_dir(arch, &path_str);
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0804 | 0x0805 | 0x080A => {
                cmd.set_response(cid, RESULT_OK, &[])
            }
            _ => cmd.set_response(cid, RESULT_OK, &[]),
        },
        ServiceKind::FsDir(did) => {
            let did = *did;
            match cid {
                0x0801 => {
                    // Read(entry_count, desc, out_buf_ptr) -> writes 0x228-byte FS_DirectoryEntry structs.
                    let max_entries = (cmd.words[1] as usize).min(64);
                    let ptr = cmd.words[3];
                    let ents = ctx.fs.read_dir(did, max_entries);
                    if ptr != 0 && !ents.is_empty() {
                        const ENT_SIZE: usize = 0x228;
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(mem_base.add(ptr as usize), ents.len() * ENT_SIZE)
                        };
                        dst.fill(0);
                        for (i, e) in ents.iter().enumerate() {
                            let base = i * ENT_SIZE;
                            // name: UTF-16LE[0x106] (0x20C bytes)
                            let mut name_off = 0;
                            for code in e.name.encode_utf16().take(0x105) {
                                dst[base + name_off..base + name_off + 2].copy_from_slice(&code.to_le_bytes());
                                name_off += 2;
                            }
                            // attributes @ 0x21C: bit 0 = is_directory
                            let attr: u32 = if e.is_dir { 1 } else { 0 };
                            dst[base + 0x21C..base + 0x220].copy_from_slice(&attr.to_le_bytes());
                            // file_size @ 0x220: u64
                            dst[base + 0x220..base + 0x228].copy_from_slice(&e.size.to_le_bytes());
                        }
                    }
                    cmd.set_response(cid, RESULT_OK, &[ents.len() as u32])
                }
                0x0802 => {
                    ctx.fs.close_dir(did);
                    cmd.set_response(cid, RESULT_OK, &[])
                }
                _ => cmd.set_response(cid, RESULT_OK, &[]),
            }
        }
        ServiceKind::FsFile(fid) => {
            let fid = *fid;
            match cid {
                0x0802 => {
                    // Read(offset_lo, offset_hi, size, mapped_buf_desc, ptr)
                    let off = (cmd.words[1] as u64) | ((cmd.words[2] as u64) << 32);
                    let size = cmd.words[3] as usize;
                    let ptr = cmd.words[5];
                    let bytes_read = if ptr != 0 && size > 0 {
                        let dst =
                            unsafe { std::slice::from_raw_parts_mut(mem_base.add(ptr as usize), size) };
                        ctx.fs.read_file_into(fid, off, dst) as u32
                    } else {
                        0
                    };
                    cmd.set_response(cid, RESULT_OK, &[bytes_read])
                }
                0x0803 => {
                    // Write(offset_lo, offset_hi, size, flush_flags, mapped_buf_desc, ptr)
                    let off = (cmd.words[1] as u64) | ((cmd.words[2] as u64) << 32);
                    let size = cmd.words[3] as usize;
                    let ptr = cmd.words[6];
                    let written = if ptr != 0 && size > 0 {
                        let slice =
                            unsafe { std::slice::from_raw_parts(mem_base.add(ptr as usize), size) };
                        ctx.fs.write_file(fid, off, slice).unwrap_or(0) as u32
                    } else {
                        0
                    };
                    cmd.set_response(cid, RESULT_OK, &[written])
                }
                0x0804 => {
                    // GetSize -> u64
                    let sz = ctx.fs.file_size(fid).unwrap_or(0);
                    cmd.set_response(cid, RESULT_OK, &[sz as u32, (sz >> 32) as u32])
                }
                0x0808 => {
                    // Close
                    ctx.fs.close_file(fid);
                    cmd.set_response(cid, RESULT_OK, &[])
                }
                0x0809 => {
                    // Flush
                    let _ = ctx.fs.flush_save();
                    cmd.set_response(cid, RESULT_OK, &[])
                }
                _ => cmd.set_response(cid, RESULT_OK, &[]),
            }
        }
        ServiceKind::Y2rU => match cid {
            0x0001 => { ctx.y2r.input_format = cmd.words[1]; cmd.set_response(cid, RESULT_OK, &[]) }
            0x0003 => { ctx.y2r.output_format = cmd.words[1]; cmd.set_response(cid, RESULT_OK, &[]) }
            0x0005 => { ctx.y2r.rotation = cmd.words[1]; cmd.set_response(cid, RESULT_OK, &[]) }
            0x0007 => { ctx.y2r.block_alignment = cmd.words[1]; cmd.set_response(cid, RESULT_OK, &[]) }
            0x000F => {
                // GetTransferEndEvent -> return a real kernel Event handle.
                if ctx.y2r.transfer_end_event == 0 {
                    ctx.y2r.transfer_end_event = ctx.handles.insert(KObject::Event {
                        signaled: false,
                        reset_type: ResetType::OneShot,
                        name: "y2r_end",
                    });
                }
                cmd.set_response_with_translate(
                    cid,
                    RESULT_OK,
                    &[],
                    &[ipc_desc_copy_handles(1), ctx.y2r.transfer_end_event],
                )
            }
            0x0010 => {
                // SetSendingY(addr, size, transfer_unit, transfer_gap)
                ctx.y2r.src_y_addr = cmd.words[1];
                ctx.y2r.src_y_size = cmd.words[2];
                ctx.y2r.src_y_gap = cmd.words[4];
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0011 => {
                // SetSendingU(addr, size, transfer_unit, transfer_gap)
                ctx.y2r.src_u_addr = cmd.words[1];
                ctx.y2r.src_u_size = cmd.words[2];
                ctx.y2r.src_u_gap = cmd.words[4];
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0012 => {
                // SetSendingV(addr, size, transfer_unit, transfer_gap)
                ctx.y2r.src_v_addr = cmd.words[1];
                ctx.y2r.src_v_size = cmd.words[2];
                ctx.y2r.src_v_gap = cmd.words[4];
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0018 => {
                // SetReceiving(addr, size, transfer_unit, transfer_gap)
                ctx.y2r.dst_addr = cmd.words[1];
                ctx.y2r.dst_size = cmd.words[2];
                ctx.y2r.dst_unit = cmd.words[3];
                ctx.y2r.dst_gap = cmd.words[4];
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x001A => {
                // SetInputLineWidth(width)
                ctx.y2r.input_line_width = cmd.words[1];
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x001C => {
                // SetInputLines(lines)
                ctx.y2r.input_lines = cmd.words[1];
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0022 => {
                ctx.y2r.alpha = cmd.words[1] as u8;
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0026 => {
                // StartConversion: perform planar YUV420 -> RGBA8/RGB565 conversion if buffers are valid.
                let w = (ctx.y2r.input_line_width as usize).min(512);
                let h = (ctx.y2r.input_lines as usize).min(512);
                if w > 0
                    && h > 0
                    && ctx.y2r.src_y_addr != 0
                    && ctx.y2r.src_u_addr != 0
                    && ctx.y2r.src_v_addr != 0
                    && ctx.y2r.dst_addr != 0
                {
                    unsafe {
                        let y_stride = w + ctx.y2r.src_y_gap as usize;
                        let u_stride = w / 2 + ctx.y2r.src_u_gap as usize;
                        let v_stride = w / 2 + ctx.y2r.src_v_gap as usize;
                        let y_spanned = h * y_stride;
                        let u_spanned = (h / 2) * u_stride;
                        let v_spanned = (h / 2) * v_stride;
                        let yp = std::slice::from_raw_parts(
                            mem_base.add(ctx.y2r.src_y_addr as usize),
                            y_spanned.max(ctx.y2r.src_y_size as usize),
                        );
                        let up = std::slice::from_raw_parts(
                            mem_base.add(ctx.y2r.src_u_addr as usize),
                            u_spanned.max(ctx.y2r.src_u_size as usize),
                        );
                        let vp = std::slice::from_raw_parts(
                            mem_base.add(ctx.y2r.src_v_addr as usize),
                            v_spanned.max(ctx.y2r.src_v_size as usize),
                        );
                        let dunit = ctx.y2r.dst_unit as usize;
                        let dgap = ctx.y2r.dst_gap as usize;
                        let dsize = ctx.y2r.dst_size as usize;
                        let spanned = if dunit > 0 && dgap > 0 {
                            let chunks = dsize.div_ceil(dunit);
                            chunks.saturating_mul(dunit + dgap).saturating_sub(dgap)
                        } else if dgap > 0 && ctx.y2r.block_alignment != 0 && h >= 8 {
                            dsize + (h / 8).saturating_sub(1) * dgap
                        } else {
                            dsize
                        };
                        let dst = std::slice::from_raw_parts_mut(
                            mem_base.add(ctx.y2r.dst_addr as usize),
                            spanned,
                        );
                        match ctx.y2r.output_format {
                            3 => crate::y2r::yuv420_to_rgb565_ex(
                                yp,
                                up,
                                vp,
                                w,
                                h,
                                y_stride,
                                u_stride,
                                v_stride,
                                ctx.y2r.block_alignment,
                                dunit,
                                dgap,
                                dst,
                            ),
                            _ => crate::y2r::yuv420_to_rgba8(yp, up, vp, w, h, ctx.y2r.alpha, dst),
                        }
                    }
                }
                ctx.y2r.busy = false;
                if ctx.y2r.transfer_end_event != 0 {
                    if let Some(KObject::Event { signaled, .. }) =
                        ctx.handles.get_mut(ctx.y2r.transfer_end_event)
                    {
                        *signaled = true;
                    }
                }
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0027 => {
                // StopConversion
                ctx.y2r.busy = false;
                cmd.set_response(cid, RESULT_OK, &[])
            }
            0x0028 => {
                // IsBusy -> false
                cmd.set_response(cid, RESULT_OK, &[0])
            }
            _ => cmd.set_response(cid, RESULT_OK, &[]),
        },
        ServiceKind::Stub("frd:u") => match cid {
            0x000A => {
                // GetMyMii -> write minimal valid 0x60-byte Mii StoreData ("Player") into static buf 0.
                let mut mii = [0u8; 0x60];
                mii[0x00] = 0x03; // version
                mii[0x03] = 0x30; // origin = 3DS
                mii[0x0C] = 0x90;
                mii[0x0D] = 0x01;
                mii[0x0E] = 0x02;
                mii[0x0F] = 0x03;
                for (i, ch) in "Player".encode_utf16().enumerate() {
                    mii[0x1A + i * 2..0x1C + i * 2].copy_from_slice(&ch.to_le_bytes());
                }
                mii[0x2E] = 0x40;
                mii[0x2F] = 0x40;
                let sptr = cmd.static_buf_ptr(0);
                if sptr != 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(mii.as_ptr(), mem_base.add(sptr as usize), mii.len());
                    }
                }
                // Return 0x60 bytes in normal response too (3DS `FRDU:GetMyMii` returns 24 words).
                let mut resp = [0u32; 24];
                for (i, chunk) in mii.as_chunks::<4>().0.iter().enumerate() {
                    resp[i] = u32::from_le_bytes(*chunk);
                }
                cmd.set_response(cid, RESULT_OK, &resp)
            }
            _ => cmd.set_response(cid, RESULT_OK, &[]),
        },
        ServiceKind::PtmU | ServiceKind::NdmU | ServiceKind::Stub(_) => {
            cmd.set_response(cid, RESULT_OK, &[])
        }
    }
}
