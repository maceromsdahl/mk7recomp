use std::env;
use std::process::ExitCode;

use anyhow::{bail, Result};

fn data_dir() -> std::path::PathBuf {
    mk7_pica::paths::data_dir()
}

struct SharedFramebuffers {
    top_rgba: Vec<u8>,
    top_size: (u32, u32),
    top_seq: u64,
    bottom_rgba: Vec<u8>,
    bottom_size: (u32, u32),
    bot_seq: u64,
    frames: u64,
    draws: u64,
    pixels: u64,
}

impl Default for SharedFramebuffers {
    fn default() -> Self {
        Self {
            top_rgba: vec![0; 400 * 240 * 4],
            top_size: (400, 240),
            top_seq: 0,
            bottom_rgba: vec![0; 320 * 240 * 4],
            bottom_size: (320, 240),
            bot_seq: 0,
            frames: 0,
            draws: 0,
            pixels: 0,
        }
    }
}

struct PicaGpuBackend {
    raster: mk7_pica::PicaRasterizer,
    fb_out: std::sync::Arc<std::sync::Mutex<SharedFramebuffers>>,
}

impl mk7_kernel::GpuBackend for PicaGpuBackend {
    fn process_command_list(&mut self, mem_base: *mut u8, list: &[u8]) {
        unsafe {
            self.raster.execute_command_list(mem_base, list);
        }
    }
    fn display_transfer(
        &mut self,
        mem_base: *mut u8,
        src: u32,
        dst: u32,
        in_dim: u32,
        out_dim: u32,
        flags: u32,
    ) {
        unsafe {
            self.raster
                .display_transfer(mem_base, src, dst, in_dim, out_dim, flags);
        }
        if self.raster.top_dirty || self.raster.bottom_dirty {
            if let Ok(mut out) = self.fb_out.try_lock() {
                if self.raster.top_dirty {
                    std::mem::swap(&mut out.top_rgba, &mut self.raster.top_rgba);
                    out.top_size = self.raster.top_size;
                    out.top_seq = out.top_seq.wrapping_add(1);
                    self.raster.top_dirty = false;
                }
                if self.raster.bottom_dirty {
                    std::mem::swap(&mut out.bottom_rgba, &mut self.raster.bottom_rgba);
                    out.bottom_size = self.raster.bottom_size;
                    out.bot_seq = out.bot_seq.wrapping_add(1);
                    self.raster.bottom_dirty = false;
                }
                out.frames = self.raster.frames_transferred;
                out.draws = self.raster.regs.draw_calls;
                out.pixels = self.raster.pixels_drawn;
            }
        }
    }
    fn texture_copy(
        &mut self,
        mem_base: *mut u8,
        src: u32,
        dst: u32,
        size: u32,
        in_dim: u32,
        out_dim: u32,
        flags: u32,
    ) {
        unsafe {
            self.raster
                .texture_copy(mem_base, src, dst, size, in_dim, out_dim, flags);
        }
    }
    fn memory_fill(
        &mut self,
        start1: u32,
        val1: u32,
        end1: u32,
        start2: u32,
        val2: u32,
        end2: u32,
        ctrl: u32,
    ) {
        self.raster
            .memory_fill(start1, val1, end1, start2, val2, end2, ctrl);
    }
}

fn save_dual_ppm(
    path: &str,
    top: &[u8],
    top_size: (u32, u32),
    bot: &[u8],
    bot_size: (u32, u32),
) -> std::io::Result<()> {
    use std::io::Write;
    let (tw, th) = (top_size.0 as usize, top_size.1 as usize);
    let (bw, bh) = (bot_size.0 as usize, bot_size.1 as usize);
    let w = tw.max(bw);
    let h = th + bh;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..th {
        let ox = (w - tw) / 2;
        for x in 0..tw {
            let si = (y * tw + x) * 4;
            let di = (y * w + ox + x) * 3;
            rgb[di] = top[si];
            rgb[di + 1] = top[si + 1];
            rgb[di + 2] = top[si + 2];
        }
    }
    for y in 0..bh {
        let ox = (w - bw) / 2;
        for x in 0..bw {
            let si = (y * bw + x) * 4;
            let di = ((th + y) * w + ox + x) * 3;
            rgb[di] = bot[si];
            rgb[di + 1] = bot[si + 1];
            rgb[di + 2] = bot[si + 2];
        }
    }
    let mut f = std::fs::File::create(path)?;
    write!(f, "P6\n{w} {h}\n255\n")?;
    f.write_all(&rgb)?;
    Ok(())
}

fn load_dvlbs_from_cia(cia: &mut mk7_cia::CiaArchive, code: &[u8]) -> Result<Vec<mk7_pica::DvlbShader>> {
    let mut dvlbs = mk7_pica::DvlbShader::scan_and_parse(".code", code);
    let romfs = cia.open_romfs()?;
    if let Some(common) = romfs.find("/Common.szs").cloned() {
        let raw_szs = cia.read_romfs_file(&common)?;
        let dec_szs = mk7_cia::yaz0_decompress(&raw_szs)?;
        for entry in mk7_cia::parse_sarc(&dec_szs)? {
            dvlbs.extend(mk7_pica::DvlbShader::scan_and_parse(
                &format!("/Common.szs/{}", entry.name),
                &entry.data,
            ));
        }
    }
    Ok(dvlbs)
}

fn print_usage(bin: &str) {
    eprintln!("Usage:");
    eprintln!("  {bin} <path/to/decrypted.cia>                  (preload shaders, compile/load, launch)");
    eprintln!("  {bin} --inspect <path/to/decrypted.cia>");
    eprintln!("  {bin} --analyze <path/to/decrypted.cia>");
    eprintln!("  {bin} --compile <path/to/decrypted.cia>");
    eprintln!("  {bin} --preload-shaders <path/to/decrypted.cia>");
    eprintln!("  {bin} --boot-probe <path/to/decrypted.cia>");
}

fn cache_dir() -> std::path::PathBuf {
    mk7_pica::paths::cache_dir()
}

struct SharedHost {
    inner: std::sync::Mutex<RuntimeHost>,
    module_fns: *const std::collections::HashMap<u32, mk7_codegen::CompiledFn>,
    mem_base: usize,
}

unsafe impl Send for SharedHost {}
unsafe impl Sync for SharedHost {}

struct RuntimeHost {
    kernel: mk7_kernel::Kernel,
    dyn_modules: Vec<mk7_codegen::LoadedModule>,
    dyn_fns: std::collections::HashMap<u32, mk7_codegen::CompiledFn>,
    code: Vec<u8>,
    text_base: u32,
    text_size: u32,
    dispatch_misses: Vec<u32>,
    fallback_ops: Vec<(u32, u32)>,
    svc_calls: usize,
    dispatch_calls: usize,
    last_dispatch: u32,
    extra_targets_path: Option<std::path::PathBuf>,
    saved_targets: std::collections::HashSet<u32>,
}

thread_local! {
    static GUEST_TID: std::cell::Cell<u32> = const { std::cell::Cell::new(1) };
}

unsafe impl Send for RuntimeHost {}

impl RuntimeHost {
    fn jit_compile(&mut self, target: u32) -> Option<mk7_codegen::CompiledFn> {
        if target & 3 != 0 || target < self.text_base || target >= self.text_base + self.text_size {
            return None;
        }
        let f = mk7_arm11::analyze_single_function(&self.code, self.text_base, self.text_size, target);
        if f.blocks.is_empty() {
            return None;
        }
        let obj = mk7_codegen::compile_single_object(&f).ok()?;
        let loaded = mk7_codegen::LoadedModule::load_objects(&[obj], &std::collections::HashMap::new()).ok()?;
        let fp = loaded.entry(target)?;
        if self.dyn_fns.len() < 16 {
            eprintln!("[jit] compiled missing target 0x{target:08x} ({} blocks)", f.blocks.len());
        }
        self.dyn_fns.insert(target, fp);
        self.dyn_modules.push(loaded);
        if let Some(p) = self.extra_targets_path.as_ref() {
            if self.saved_targets.insert(target) {
                use std::io::Write;
                if let Ok(mut fh) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                    let _ = writeln!(fh, "0x{target:08x}");
                }
            }
        }
        Some(fp)
    }
}

/// Clean-room HLE shim for `0x0010e59c` / `0x001301d0` (`CFL` Mii CharModel draw helpers)
/// when the user has not provided a dumped 3DS system archive `CFL_Res.dat` (`0x0004009b_00010202`).
/// Without `CFL_Res.dat`, `[model + 0x6c]` is NULL; skip the draw and replicate the tail clear
/// of `0x00666478` (`0x0010e5ec`).
extern "C" fn hle_cfl_draw_noop(cpu: *mut mk7_codegen::CpuState) {
    unsafe {
        let mem = (*cpu).mem_base;
        let flag_addr = mem.add(0x00666478) as *mut u32;
        let old = std::ptr::read_unaligned(flag_addr);
        std::ptr::write_unaligned(flag_addr, 0);
        (*cpu).r[0] = old;
    }
}

/// Guard `CFL` `CharModel` destroy helper (`0x0012ffd4`) when `CFL_Res.dat` is absent
/// (`[model + 0x6c] == NULL`). Falls back to returning cleanly without dereferencing NULL.
extern "C" fn hle_cfl_destroy_noop(cpu: *mut mk7_codegen::CpuState) {
    unsafe {
        (*cpu).r[0] = 0;
    }
}

fn cfl_hle_overrides() -> std::collections::HashMap<&'static str, usize> {
    let mut syms = std::collections::HashMap::new();
    let f: mk7_codegen::CompiledFn = hle_cfl_draw_noop;
    syms.insert("fn_0010e59c", f as usize);
    syms.insert("fn_001301d0", f as usize);
    syms.insert("fn_00282bfc", f as usize);
    syms.insert("fn_001301c8", f as usize);
    let d: mk7_codegen::CompiledFn = hle_cfl_destroy_noop;
    syms.insert("fn_0012ffd4", d as usize);
    syms
}

extern "C" fn rt_dispatch(cpu: *mut mk7_codegen::CpuState, target: u32) {
    unsafe {
        let shared = &*((*cpu).ctx as *const SharedHost);
        if (*cpu).exit_flag != 0 {
            return;
        }
        // Fast lock-free path for statically compiled AOT functions.
        if let Some(&fp) = (*shared.module_fns).get(&target) {
            fp(cpu);
            return;
        }
        let fp_opt = {
            let mut host = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            host.dispatch_calls += 1;
            host.last_dispatch = target;
            if let Some(&fp) = host.dyn_fns.get(&target) {
                Some(fp)
            } else if let Some(fp) = host.jit_compile(target) {
                Some(fp)
            } else {
                if host.dispatch_misses.len() < 32 {
                    eprintln!("[dispatch miss] target=0x{target:08x} lr=0x{:08x}", (*cpu).r[14]);
                    host.dispatch_misses.push(target);
                }
                (*cpu).exit_flag = 1;
                None
            }
        };
        if let Some(fp) = fp_opt {
            fp(cpu);
        }
    }
}

fn load_dedup_targets(path: &std::path::Path) -> std::collections::HashSet<u32> {
    let mut set = std::collections::HashSet::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return set;
    };
    let mut total_lines = 0usize;
    for line in text.lines() {
        total_lines += 1;
        let s = line.trim();
        let hex = s.strip_prefix("0x").unwrap_or(s);
        if let Ok(v) = u32::from_str_radix(hex, 16) {
            set.insert(v);
        }
    }
    // Compact bloated duplicate logs in place once.
    if total_lines > set.len().saturating_mul(2) + 64 {
        let mut sorted: Vec<u32> = set.iter().copied().collect();
        sorted.sort_unstable();
        let mut out = String::with_capacity(sorted.len() * 11);
        for v in sorted {
            out.push_str(&format!("0x{v:08x}\n"));
        }
        let _ = std::fs::write(path, out);
    }
    set
}

extern "C" fn rt_svc(cpu: *mut mk7_codegen::CpuState, imm: u32) {
    let my_tid = GUEST_TID.with(|t| t.get());
    let (pending, shared_ptr, mem_base) = unsafe {
        let shared = &*((*cpu).ctx as *const SharedHost);
        // For blocking WaitSynchronizationN (0x25) and WaitSynchronization1 (0x24),
        // retry outside the mutex until signaled or timeout expires so background
        // listener threads (like APT 0x00103c50) never spuriously wake with idx=0.
        if imm == 0x24 || imm == 0x25 {
            let timeout_ns: i64 = if imm == 0x25 {
                ((*cpu).r[0] as u64 | (((*cpu).r[4] as u64) << 32)) as i64
            } else {
                ((*cpu).r[1] as u64 | (((*cpu).r[2] as u64) << 32)) as i64
            };
            let is_infinite = timeout_ns < 0;
            let deadline = if is_infinite || timeout_ns == 0 {
                None
            } else {
                Some(
                    std::time::Instant::now()
                        + std::time::Duration::from_nanos((timeout_ns as u64).min(50_000_000)),
                )
            };
            let orig_r0 = (*cpu).r[0];
            let orig_r1 = (*cpu).r[1];
            let orig_r2 = (*cpu).r[2];
            let orig_r3 = (*cpu).r[3];
            let orig_r4 = (*cpu).r[4];
            loop {
                (*cpu).r[0] = orig_r0;
                (*cpu).r[1] = orig_r1;
                (*cpu).r[2] = orig_r2;
                (*cpu).r[3] = orig_r3;
                (*cpu).r[4] = orig_r4;
                {
                    let mut host = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
                    host.svc_calls += 1;
                    host.kernel.current_tid = my_tid;
                    let mut args = mk7_kernel::SvcArgs {
                        r: &mut (*cpu).r,
                        tls_ptr: (*cpu).tls_ptr,
                        mem_base: (*cpu).mem_base,
                        exit_flag: &mut (*cpu).exit_flag,
                    };
                    host.kernel.handle_svc(imm, &mut args);
                }
                if (*cpu).r[0] == 0 || (*cpu).exit_flag != 0 || timeout_ns == 0 {
                    break;
                }
                if let Some(dl) = deadline {
                    if std::time::Instant::now() >= dl {
                        break;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            return;
        }
        let sleep_us = if imm == 0x0A {
            let ns = ((*cpu).r[0] as u64) | (((*cpu).r[1] as u64) << 32);
            if ns == 0 {
                50
            } else {
                (ns / 1000).clamp(50, 5_000)
            }
        } else {
            0
        };
        let (pending, arb_sleep) = {
            let mut host = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
            host.svc_calls += 1;
            host.kernel.current_tid = my_tid;
            let arb_type = (*cpu).r[2];
            let mut args = mk7_kernel::SvcArgs {
                r: &mut (*cpu).r,
                tls_ptr: (*cpu).tls_ptr,
                mem_base: (*cpu).mem_base,
                exit_flag: &mut (*cpu).exit_flag,
            };
            host.kernel.handle_svc(imm, &mut args);
            let pending = std::mem::take(&mut host.kernel.pending_threads);
            let arb_sleep = if imm == 0x22 && matches!(arb_type, 1 | 2 | 3) {
                100
            } else {
                0
            };
            (pending, arb_sleep)
        };
        let final_sleep = sleep_us.max(arb_sleep);
        if final_sleep > 0 {
            std::thread::sleep(std::time::Duration::from_micros(final_sleep));
        }
        (pending, (*cpu).ctx as usize, shared.mem_base)
    };

    for pt in pending {
        eprintln!(
            "[thread] spawning tid={} entry=0x{:08x} arg=0x{:08x} sp=0x{:08x} tls=0x{:08x}",
            pt.tid, pt.entry, pt.arg, pt.sp, pt.tls
        );
        std::thread::spawn(move || {
            GUEST_TID.with(|t| t.set(pt.tid));
            let mut tcpu = mk7_codegen::CpuState::new(
                mem_base as *mut u8,
                rt_dispatch,
                rt_svc,
                rt_fallback,
                shared_ptr as *mut std::ffi::c_void,
            );
            tcpu.r[0] = pt.arg;
            tcpu.r[13] = pt.sp;
            tcpu.tls_ptr = pt.tls;
            rt_dispatch(&mut tcpu, pt.entry);
            eprintln!("[thread] tid={} exited (flag={})", pt.tid, tcpu.exit_flag);
        });
    }
}

extern "C" fn rt_fallback(cpu: *mut mk7_codegen::CpuState, raw: u32) {
    unsafe {
        let shared = &*((*cpu).ctx as *const SharedHost);
        let mut host = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        if host.fallback_ops.len() < 8 {
            eprintln!("[fallback] @0x{:08x}: 0x{raw:08x}", (*cpu).last_pc);
            host.fallback_ops.push(((*cpu).last_pc, raw));
        }
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let bin = args.first().map(String::as_str).unwrap_or("mk7recomp");

    match args.as_slice() {
        [_, flag, path] if flag == "--preload-shaders" => {
            let mut cia = mk7_cia::CiaArchive::open(path)?;
            let exhdr = cia.game_exheader().clone();
            let raw = cia.read_exefs_file(".code")?;
            let code = if exhdr.code_compressed {
                mk7_cia::blz_decompress(&raw)?
            } else {
                raw
            };
            let mut dvlbs = mk7_pica::DvlbShader::scan_and_parse(".code", &code);
            let romfs = cia.open_romfs()?;
            if let Some(common) = romfs.find("/Common.szs").cloned() {
                let raw_szs = cia.read_romfs_file(&common)?;
                let dec_szs = mk7_cia::yaz0_decompress(&raw_szs)?;
                for entry in mk7_cia::parse_sarc(&dec_szs)? {
                    dvlbs.extend(mk7_pica::DvlbShader::scan_and_parse(
                        &format!("/Common.szs/{}", entry.name),
                        &entry.data,
                    ));
                }
            }
            let tev_manifest = mk7_pica::TevStateKey::seed_manifest();
            let cache_path = cache_dir().join("vk_pipeline_cache.bin");
            let mut vk = mk7_pica::VulkanContext::new_headless()?;
            let rep = vk.preload_shaders(&dvlbs, &tev_manifest, &cache_path, |done, total| {
                if done == 1 || done == total || done % 20 == 0 {
                    eprintln!("  [shaders] {done}/{total}");
                }
            })?;
            println!("Vulkan GPU: {}", rep.gpu_name);
            println!(
                "Preloaded {} DVLB / {} DVLE vertex shaders, {} TEV fragment shaders, uber={}, loading_bar={}",
                rep.dvlb_count,
                rep.dvle_modules_built,
                rep.tev_modules_built,
                rep.uber_module_built,
                rep.loading_bar_built
            );
            println!(
                "VkPipelineCache: {} bytes ({}) in {} ms -> {}",
                rep.pipeline_cache_bytes,
                if rep.cache_hit { "cache hit" } else { "fresh" },
                rep.elapsed_ms,
                cache_path.display()
            );
            Ok(())
        }
        [_, flag, path] if flag == "--boot-probe" => {
            let mut cia = mk7_cia::CiaArchive::open(path)?;
            let exhdr = cia.game_exheader().clone();
            let raw = cia.read_exefs_file(".code")?;
            let code = if exhdr.code_compressed {
                mk7_cia::blz_decompress(&raw)?
            } else {
                raw
            };
            let sha = mk7_cia::sha256_hex(&code);
            let ro_off = (exhdr.ro.addr - exhdr.text.addr) as usize;
            let data_off = (exhdr.data.addr - exhdr.text.addr) as usize;
            let (funcs, _rep) = mk7_arm11::analyze_code(
                &code,
                exhdr.text.addr,
                exhdr.text.size,
                ro_off,
                exhdr.ro.size as usize,
                data_off,
                exhdr.data.size as usize,
            );
            let cache_path = cache_dir().join(mk7_pica::paths::object_cache_filename(&sha[..16]));
            let (module, from_cache) = mk7_codegen::compile_or_load_cached(
                &cache_path,
                &funcs,
                &cfl_hle_overrides(),
            )?;
            println!(
                "Loaded {} functions ({}), probing CRT0 at 0x{:08x}...",
                module.functions.len(),
                if from_cache { "cache hit" } else { "fresh compile" },
                exhdr.text.addr
            );

            let mem = mk7_codegen::GuestMemory::new()?;
            let total_img = (exhdr.data.addr - exhdr.text.addr) as usize
                + (exhdr.data.size as usize)
                + (exhdr.bss_size as usize)
                + 0x10000;
            mem.map_rw(exhdr.text.addr, total_img)?;
            unsafe { mem.write_bytes(exhdr.text.addr, &code) };
            // Map stack, VRAM, DSP RAM, shared page, TLS, GSP/HID shared memory
            mem.map_rw(mk7_kernel::MAIN_STACK_TOP - 0x20000, 0x20000)?;
            mem.map_rw(mk7_kernel::VRAM_BASE, mk7_kernel::VRAM_SIZE)?;
            mem.map_rw(mk7_kernel::DSP_RAM_BASE, mk7_kernel::DSP_RAM_SIZE)?;
            mem.map_rw(mk7_kernel::SHARED_PAGE_BASE, 0x2000)?;
            mem.map_rw(mk7_kernel::TLS_BASE, 0x4000)?;
            mem.map_rw(mk7_kernel::GSP_SHARED_MEM, 0x4000)?;

            let fb_out = std::sync::Arc::new(std::sync::Mutex::new(SharedFramebuffers::default()));
            let mut kernel = mk7_kernel::Kernel::new();
            let mut raster = mk7_pica::PicaRasterizer::new();
            let vk_cache_path = cache_dir().join("vk_pipeline_cache.bin");
            if std::env::var("MK7_CPU_RASTER").is_err() {
                match mk7_pica::VulkanGpuRenderer::new_aot(&vk_cache_path) {
                        Ok(mut gpu) => {
                            let scale: u32 = env::var("MK7_RENDER_SCALE")
                                .ok()
                                .and_then(|v| v.parse().ok())
                                .unwrap_or(1)
                                .clamp(1, 4);
                            gpu.sync_render_scale(scale);
                            let cache_sz = std::fs::metadata(&vk_cache_path).map(|m| m.len()).unwrap_or(0);
                            println!(
                                "Vulkan GPU ready ({}): {} AOT 6-stage TEV pipelines, {}x native res (cache {} B)",
                                gpu.gpu_name(),
                                gpu.aot_pipelines,
                                gpu.render_scale(),
                                cache_sz
                            );
                            raster.vk_gpu = Some(gpu);
                        }
                    Err(e) => eprintln!("Vulkan GPU init failed (using CPU fallback): {e}"),
                }
            }
            kernel.set_gpu_backend(Box::new(PicaGpuBackend {
                raster,
                fb_out: fb_out.clone(),
            }));
            kernel.fs = mk7_kernel::FsBackend::open_cia(
                path,
                data_dir().join("0004000000030800.sav"),
            )?;
            unsafe { kernel.init_config_mem(mem.base()) };
            let targets_path = cache_dir().join(format!("{}_targets.txt", &sha[..16]));
            let saved_targets = load_dedup_targets(&targets_path);
            let shared = Box::new(SharedHost {
                module_fns: &module.functions,
                inner: std::sync::Mutex::new(RuntimeHost {
                    kernel,
                    dyn_modules: Vec::new(),
                    dyn_fns: std::collections::HashMap::new(),
                    code: code.clone(),
                    text_base: exhdr.text.addr,
                    text_size: exhdr.text.size,
                    dispatch_misses: Vec::new(),
                    fallback_ops: Vec::new(),
                    svc_calls: 0,
                    dispatch_calls: 0,
                    last_dispatch: 0,
                    extra_targets_path: Some(targets_path),
                    saved_targets,
                }),
                mem_base: mem.base() as usize,
            });
            let shared_ptr = Box::into_raw(shared);
            // Pump 60 Hz VBlank interrupts (PDC0=2, PDC1=3) & HID shared memory updates.
            let vblank_shared = shared_ptr as usize;
            let vblank_mem = mem.base() as usize;
            let dump_ppm = env::var("MK7_DUMP_PPM").ok();
            let dump_seq = env::var("MK7_DUMP_SEQ").is_ok();
            let auto_a = env::var("MK7_PRESS_A").is_ok();
            let fb_probe = fb_out.clone();
            std::thread::spawn(move || {
                let mut tick_count = 0u64;
                loop {
                    std::thread::sleep(std::time::Duration::from_micros(16_667));
                    tick_count += 1;
                    unsafe {
                        let sh = &*(vblank_shared as *const SharedHost);
                        if let Ok(mut host) = sh.inner.lock() {
                            if auto_a {
                                let once = env::var_os("MK7_PRESS_A_ONCE").is_some();
                                let in_pulse = if once {
                                    tick_count >= 140 && tick_count < 150
                                } else {
                                    tick_count >= 140 && ((tick_count - 140) % 90) < 10
                                };
                                host.kernel.hid.set_buttons(if in_pulse { 1 } else { 0 });
                                host.kernel.hid.touch_down = false;
                            }
                            let tick = host.kernel.system_tick();
                            let hid_va = host.kernel.hid_mapped_va;
                            host.kernel.trigger_vblank(vblank_mem as *mut u8);
                            host.kernel
                                .hid
                                .write_to_shared_mem(vblank_mem as *mut u8, hid_va, tick);
                        }
                    }
                    if tick_count % 60 == 0 {
                        let sec = tick_count / 60;
                        if let Ok(fb) = fb_probe.lock() {
                            let top_nz = fb.top_rgba.iter().filter(|&&b| b != 0).count();
                            let bot_nz = fb.bottom_rgba.iter().filter(|&&b| b != 0).count();
                            let (svcs, disps, last_d) = unsafe {
                                let sh = &*(vblank_shared as *const SharedHost);
                                sh.inner.lock().map(|h| (h.svc_calls, h.dispatch_calls, h.last_dispatch)).unwrap_or((0, 0, 0))
                            };
                            eprintln!(
                                "[probe {sec}s] frames={} draws={} pixels={} top_nz={} bot_nz={} svcs={} disps={} last_d=0x{:08x}",
                                fb.frames, fb.draws, fb.pixels, top_nz, bot_nz, svcs, disps, last_d
                            );
                            if let Some(ref path) = dump_ppm {
                                let out_p = if dump_seq {
                                    format!("{path}_{sec:02}.ppm")
                                } else {
                                    path.clone()
                                };
                                let _ = save_dual_ppm(
                                    &out_p,
                                    &fb.top_rgba,
                                    fb.top_size,
                                    &fb.bottom_rgba,
                                    fb.bottom_size,
                                );
                            }
                        }
                    }
                }
            });
            let mut cpu = mk7_codegen::CpuState::new(
                mem.base(),
                rt_dispatch,
                rt_svc,
                rt_fallback,
                shared_ptr.cast(),
            );
            cpu.r[13] = mk7_kernel::MAIN_STACK_TOP - 0x1000;
            cpu.tls_ptr = mk7_kernel::TLS_BASE;

            let entry = module
                .entry(exhdr.text.addr)
                .ok_or_else(|| anyhow::anyhow!("missing CRT0 entry"))?;
            entry(&mut cpu);

            let host = unsafe { (*shared_ptr).inner.lock().unwrap_or_else(|e| e.into_inner()) };
            println!(
                "Boot probe finished: exit_flag={}, svcs={}, last_pc=0x{:08x}",
                cpu.exit_flag, host.svc_calls, cpu.last_pc
            );
            println!(
                "  SVCs invoked ({}): {}",
                host.kernel.svc_log.len(),
                host.kernel
                    .svc_log
                    .iter()
                    .take(24)
                    .map(|s| format!("0x{s:02x}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            if !host.kernel.service_log.is_empty() {
                println!(
                    "  IPC calls ({}): {}",
                    host.kernel.service_log.len(),
                    host.kernel.service_log.iter().take(24).cloned().collect::<Vec<_>>().join(", ")
                );
            }
            if !host.dispatch_misses.is_empty() {
                println!(
                    "  First unmapped indirect targets: {}",
                    host.dispatch_misses
                        .iter()
                        .map(|a| format!("0x{a:08x}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            if !host.fallback_ops.is_empty() {
                println!(
                    "  Fallback ops hit ({}): {}",
                    host.fallback_ops.len(),
                    host.fallback_ops
                        .iter()
                        .take(12)
                        .map(|(a, w)| format!("0x{a:08x}:0x{w:08x}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            Ok(())
        }
        [_, flag, path] if flag == "--compile" => {
            let t0 = std::time::Instant::now();
            let mut cia = mk7_cia::CiaArchive::open(path)?;
            let exhdr = cia.game_exheader().clone();
            let raw = cia.read_exefs_file(".code")?;
            let code = if exhdr.code_compressed {
                mk7_cia::blz_decompress(&raw)?
            } else {
                raw
            };
            let sha = mk7_cia::sha256_hex(&code);
            let ro_off = (exhdr.ro.addr - exhdr.text.addr) as usize;
            let data_off = (exhdr.data.addr - exhdr.text.addr) as usize;
            let (funcs, rep) = mk7_arm11::analyze_code(
                &code,
                exhdr.text.addr,
                exhdr.text.size,
                ro_off,
                exhdr.ro.size as usize,
                data_off,
                exhdr.data.size as usize,
            );
            let t_analyze = t0.elapsed();
            let cache_path = cache_dir().join(mk7_pica::paths::object_cache_filename(&sha[..16]));
            let host_syms = std::collections::HashMap::new();
            let t1 = std::time::Instant::now();
            let (module, from_cache) =
                mk7_codegen::compile_or_load_cached(&cache_path, &funcs, &host_syms)?;
            let t_codegen = t1.elapsed();
            println!(
                "Compiled/loaded {} functions ({} blocks) in {:.2}s (analyze {:.2}s, {})",
                module.functions.len(),
                rep.block_count,
                t_codegen.as_secs_f64(),
                t_analyze.as_secs_f64(),
                if from_cache { "cache hit" } else { "fresh compile" }
            );
            println!("Cache: {}", cache_path.display());
            println!(
                "CRT0 entry 0x{:08x} mapped: {}",
                exhdr.text.addr,
                module.entry(exhdr.text.addr).is_some()
            );
            Ok(())
        }
        [_, flag, path] if flag == "--analyze" => {
            let mut cia = mk7_cia::CiaArchive::open(path)?;
            let exhdr = cia.game_exheader().clone();
            let raw = cia.read_exefs_file(".code")?;
            let code = if exhdr.code_compressed {
                mk7_cia::blz_decompress(&raw)?
            } else {
                raw
            };
            let ro_off = (exhdr.ro.addr - exhdr.text.addr) as usize;
            let data_off = (exhdr.data.addr - exhdr.text.addr) as usize;
            let (_funcs, rep) = mk7_arm11::analyze_code(
                &code,
                exhdr.text.addr,
                exhdr.text.size,
                ro_off,
                exhdr.ro.size as usize,
                data_off,
                exhdr.data.size as usize,
            );
            println!("ARM11 Analysis: {path}");
            println!(
                "  Functions: {} | Basic blocks: {} | .text visited: {:.2}%",
                rep.function_count, rep.block_count, rep.text_coverage_pct
            );
            println!(
                "  Reachable decoded: {} | Unknown: {} ({:.3}% decoded)",
                rep.decoded_insns,
                rep.unknown_insns,
                rep.reachable_decode_pct()
            );
            println!(
                "  Linear .text unknown (incl. literal pools): {:.2}%",
                rep.linear_unknown_pct
            );
            println!(
                "  VFPv2: {} | LDREX/STREX: {} | TLS MRC p15: {} | Indirect branches: {}",
                rep.vfp_count, rep.ldrex_count, rep.tls_mrc_count, rep.indirect_branches
            );
            let svcs: Vec<String> = rep
                .svc_counts
                .iter()
                .filter(|(&imm, _)| imm < 0x80)
                .map(|(imm, cnt)| format!("0x{imm:02x}({cnt})"))
                .collect();
            println!("  SVCs in CFG ({}): {}", svcs.len(), svcs.join(", "));
            if !rep.sample_unknowns.is_empty() {
                println!("  Sample unknown instructions in reachable CFG:");
                for (addr, raw) in &rep.sample_unknowns {
                    println!("    @0x{addr:08x}: 0x{raw:08x}");
                }
            }
            Ok(())
        }
        [_, flag, path] if flag == "--inspect" => {
            let report = mk7_cia::inspect_cia(path)?;
            print!("{report}");
            if !report.code_dvlbs.is_empty() {
                println!("  .code DVLB entries:");
                for d in &report.code_dvlbs {
                    println!(
                        "    @vaddr 0x{:06x} | {} DVLE | {} code words | {} op descs",
                        d.offset, d.dvle_count, d.code_words, d.op_desc_count
                    );
                }
            }
            if !report.patch_files.is_empty() {
                println!("  Patch files:");
                for p in &report.patch_files {
                    println!("    {p}");
                }
            }
            if !report.moflex_files.is_empty() {
                println!("  FMV (.moflex) files:");
                for m in &report.moflex_files {
                    println!("    {m}");
                }
            }
            Ok(())
        }
        [_, path] if !path.starts_with('-') => {
            let mut cia = mk7_cia::CiaArchive::open(path)?;
            let exhdr = cia.game_exheader().clone();
            let title_id = cia.title_id();
            let raw = cia.read_exefs_file(".code")?;
            let code = if exhdr.code_compressed {
                mk7_cia::blz_decompress(&raw)?
            } else {
                raw
            };
            let sha = mk7_cia::sha256_hex(&code);
            let profile = mk7_cia::match_profile(&sha)
                .map(|p| p.id)
                .unwrap_or("unknown");
            println!("mk7recomp: {} (title 0x{title_id:016x}, profile {profile})", cia.game_ncch().product_code);

            // 1. Load or seed copyright-free TEV manifest.
            let manifest_path = std::path::PathBuf::from("manifests")
                .join(profile)
                .join("tev_manifest.bin");
            let tev_manifest = mk7_pica::TevStateKey::load_manifest_or_seed(&manifest_path);
            if !manifest_path.exists() && profile != "unknown" {
                let _ = mk7_pica::TevStateKey::save_manifest(&manifest_path, &tev_manifest);
            }

            // 2. Open faithful 3DS dual-screen window (gracefully skip if headless).
            let mut window = mk7_pica::DualScreenWindow::new("mk7recomp", 2).ok();
            if let Some(w) = window.as_mut() {
                w.draw_loading_bar(0, 1);
            }

            // 3. Pre-load ALL 21 DVLB / 65 DVLE shaders + TEV manifest + uber-shader on Vulkan.
            let dvlbs = load_dvlbs_from_cia(&mut cia, &code)?;
            let vk_cache_path = cache_dir().join("vk_pipeline_cache.bin");
            let mut vk = mk7_pica::VulkanContext::new_headless()?;
            let preload = vk.preload_shaders(&dvlbs, &tev_manifest, &vk_cache_path, |done, total| {
                if let Some(w) = window.as_mut() {
                    if done == 1 || done == total || done % 8 == 0 {
                        w.draw_loading_bar(done, total);
                        let _ = w.poll_events();
                    }
                }
            })?;
            // Release the preload-only Vulkan device before creating the live GPU renderer.
            drop(vk);
            let mut vk_gpu_opt = None;
            if std::env::var("MK7_CPU_RASTER").is_err() {
                match mk7_pica::VulkanGpuRenderer::new_aot(&vk_cache_path) {
                    Ok(gpu) => {
                        let cache_sz = std::fs::metadata(&vk_cache_path).map(|m| m.len()).unwrap_or(0);
                        println!(
                            "Vulkan GPU ready ({}): {} AOT 6-stage TEV pipelines (cache {} B)",
                            gpu.gpu_name(),
                            gpu.aot_pipelines,
                            cache_sz
                        );
                        vk_gpu_opt = Some(gpu);
                    }
                    Err(e) => eprintln!("Vulkan GPU init failed (using CPU fallback): {e}"),
                }
            }
            println!(
                "Vulkan ready ({}): {} DVLB / {} DVLE + {} TEV + uber ({} ms, cache {} B)",
                preload.gpu_name,
                preload.dvlb_count,
                preload.dvle_modules_built,
                preload.tev_modules_built,
                preload.elapsed_ms,
                preload.pipeline_cache_bytes
            );

            // 4. Analyze & compile/load cached native x86-64 bundle (zero gcc/clang).
            let ro_off = (exhdr.ro.addr - exhdr.text.addr) as usize;
            let data_off = (exhdr.data.addr - exhdr.text.addr) as usize;
            let (funcs, _rep) = mk7_arm11::analyze_code(
                &code,
                exhdr.text.addr,
                exhdr.text.size,
                ro_off,
                exhdr.ro.size as usize,
                data_off,
                exhdr.data.size as usize,
            );
            let obj_cache_path = cache_dir().join(mk7_pica::paths::object_cache_filename(&sha[..16]));
            let (module, from_cache) = mk7_codegen::compile_or_load_cached(
                &obj_cache_path,
                &funcs,
                &cfl_hle_overrides(),
            )?;
            println!(
                "Codegen ready: {} functions ({}) -> {}",
                module.functions.len(),
                if from_cache { "cache hit" } else { "fresh compile" },
                obj_cache_path.display()
            );

            // 5. Initialize guest memory, RomFS/SaveData fs:USER backend, PICA200 GPU backend & HID.
            let save_path = data_dir().join(format!("{title_id:016x}.sav"));
            let fb_out = std::sync::Arc::new(std::sync::Mutex::new(SharedFramebuffers::default()));
            let mut kernel = mk7_kernel::Kernel::new();
            kernel.fs = mk7_kernel::FsBackend::open_cia(path, save_path.clone())?;
            let mut raster = mk7_pica::PicaRasterizer::new();
            let skip_re_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
                window
                    .as_ref()
                    .map(|w| w.settings.graphics.skip_right_eye_pass)
                    .unwrap_or(true),
            ));
            let tex3d_lin_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
                window
                    .as_ref()
                    .map(|w| w.settings.graphics.tex3d_linear_filter)
                    .unwrap_or(true),
            ));
            let render_scale_atom = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(
                window
                    .as_ref()
                    .map(|w| w.settings.graphics.render_scale.clamp(1, 4))
                    .unwrap_or(2),
            ));
            let audio_enabled_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
                window
                    .as_ref()
                    .map(|w| w.settings.audio.enabled)
                    .unwrap_or(false),
            ));
            let audio_vol_bits = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(
                window
                    .as_ref()
                    .map(|w| w.settings.audio.volume.to_bits())
                    .unwrap_or(0.8f32.to_bits()),
            ));
            let tex_pack = std::sync::Arc::new(std::sync::Mutex::new(
                mk7_pica::TexturePack::new(mk7_pica::TexturePack::default_dir()),
            ));
            let tex_pack_reload = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let active_voices_atom = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let audio_ring = std::sync::Arc::new(std::sync::Mutex::new(Vec::<i16>::with_capacity(4096)));
            raster.skip_right_eye_enabled = Some(skip_re_flag.clone());
            raster.tex_pack = Some(tex_pack.clone());
            raster.tex_pack_reload = Some(tex_pack_reload.clone());
            raster.tex3d_linear_enabled = Some(tex3d_lin_flag.clone());
            raster.render_scale_setting = Some(render_scale_atom.clone());
            if let Some(gpu) = vk_gpu_opt.as_mut() {
                gpu.sync_render_scale(render_scale_atom.load(std::sync::atomic::Ordering::Relaxed));
            }
            raster.vk_gpu = vk_gpu_opt;
            kernel.set_gpu_backend(Box::new(PicaGpuBackend {
                raster,
                fb_out: fb_out.clone(),
            }));
            println!(
                "FS ready: {} RomFS files, {} KiB SaveData ({})",
                kernel.fs.romfs_file_count(),
                kernel.fs.save_size() / 1024,
                save_path.display()
            );

            let mem = mk7_codegen::GuestMemory::new()?;
            let total_img = (exhdr.data.addr - exhdr.text.addr) as usize
                + (exhdr.data.size as usize)
                + (exhdr.bss_size as usize)
                + 0x10000;
            mem.map_rw(exhdr.text.addr, total_img)?;
            unsafe { mem.write_bytes(exhdr.text.addr, &code) };
            mem.map_rw(mk7_kernel::MAIN_STACK_TOP - 0x20000, 0x20000)?;
            mem.map_rw(mk7_kernel::VRAM_BASE, mk7_kernel::VRAM_SIZE)?;
            mem.map_rw(mk7_kernel::DSP_RAM_BASE, mk7_kernel::DSP_RAM_SIZE)?;
            mem.map_rw(mk7_kernel::SHARED_PAGE_BASE, 0x2000)?;
            mem.map_rw(mk7_kernel::TLS_BASE, 0x4000)?;
            mem.map_rw(mk7_kernel::GSP_SHARED_MEM, 0x4000)?;
            unsafe {
                kernel.init_config_mem(mem.base());
                kernel
                    .hid
                    .write_to_shared_mem(mem.base(), mk7_kernel::HID_SHARED_MEM, 0);
            }

            if let Some(w) = window.as_mut() {
                w.draw_dual_screen_bounds();
            }

            let targets_path = cache_dir().join(format!("{}_targets.txt", &sha[..16]));
            let saved_targets = load_dedup_targets(&targets_path);
            let shared = Box::new(SharedHost {
                module_fns: &module.functions,
                inner: std::sync::Mutex::new(RuntimeHost {
                    kernel,
                    dyn_modules: Vec::new(),
                    dyn_fns: std::collections::HashMap::new(),
                    code: code.clone(),
                    text_base: exhdr.text.addr,
                    text_size: exhdr.text.size,
                    dispatch_misses: Vec::new(),
                    fallback_ops: Vec::new(),
                    svc_calls: 0,
                    dispatch_calls: 0,
                    last_dispatch: 0,
                    extra_targets_path: Some(targets_path),
                    saved_targets,
                }),
                mem_base: mem.base() as usize,
            });
            let shared_ptr = Box::into_raw(shared);
            // Lock-free atomic input bridge so heavy render frames NEVER drop keyboard or mouse events.
            let inp_held = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
            let inp_latch = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
            let inp_circle = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
            let inp_touch = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)); // (down<<32) | (y<<16) | x
            let inp_touch_latch = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)); // (pending<<32) | (y<<16) | x
            let vb_held = inp_held.clone();
            let vb_latch = inp_latch.clone();
            let vb_circle = inp_circle.clone();
            let vb_touch = inp_touch.clone();
            let vb_touch_latch = inp_touch_latch.clone();

            // Pump 60 Hz VBlank interrupts (PDC0=2, PDC1=3) & HID shared memory on a monotonic deadline.
            let vblank_shared = shared_ptr as usize;
            let vblank_mem = mem.base() as usize;
            std::thread::Builder::new()
                .name("mk7-vblank".into())
                .spawn(move || {
                    let period = std::time::Duration::from_nanos(16_666_667);
                    let mut next_tick = std::time::Instant::now() + period;
                    loop {
                        let now = std::time::Instant::now();
                        if next_tick > now {
                            std::thread::sleep(next_tick - now);
                        } else if now - next_tick > period * 4 {
                            next_tick = now;
                        }
                        next_tick += period;
                        unsafe {
                            let sh = &*(vblank_shared as *const SharedHost);
                            if let Ok(mut host) = sh.inner.lock() {
                                let held = vb_held.load(std::sync::atomic::Ordering::Relaxed);
                                let latch = vb_latch.swap(0, std::sync::atomic::Ordering::AcqRel);
                                let cpack = vb_circle.load(std::sync::atomic::Ordering::Relaxed);
                                let cx = (cpack & 0xFFFF) as u16 as i16;
                                let cy = (cpack >> 16) as u16 as i16;
                                let tpack = vb_touch.load(std::sync::atomic::Ordering::Acquire);
                                let tdown = ((tpack >> 32) & 1) != 0;
                                let lpack = vb_touch_latch.swap(0, std::sync::atomic::Ordering::AcqRel);
                                let tlatch = ((lpack >> 32) & 1) != 0;
                                let (tx, ty) = if tlatch && !tdown {
                                    ((lpack & 0xFFFF) as u16, ((lpack >> 16) & 0xFFFF) as u16)
                                } else {
                                    ((tpack & 0xFFFF) as u16, ((tpack >> 16) & 0xFFFF) as u16)
                                };
                                host.kernel.hid.pending_press |= latch;
                                host.kernel.hid.held = held;
                                host.kernel.hid.circle_x = cx;
                                host.kernel.hid.circle_y = cy;
                                host.kernel.hid.touch_down = tdown;
                                host.kernel.hid.pending_touch |= tlatch;
                                host.kernel.hid.touch_x = tx;
                                host.kernel.hid.touch_y = ty;
                                let tick = host.kernel.system_tick();
                                let hid_va = host.kernel.hid_mapped_va;
                                host.kernel.trigger_vblank(vblank_mem as *mut u8);
                                host.kernel
                                    .hid
                                    .write_to_shared_mem(vblank_mem as *mut u8, hid_va, tick);
                            }
                        }
                    }
                })?;

            // Dedicated monotonic DSP audio thread at exact 32,728 / 160 = 204.55 Hz (~4.8888 ms/frame).
            let audio_shared = shared_ptr as usize;
            let audio_mem = mem.base() as usize;
            let vb_audio_en = audio_enabled_flag.clone();
            let vb_audio_vol = audio_vol_bits.clone();
            let vb_voices = active_voices_atom.clone();
            let vb_audio_ring = audio_ring.clone();
            std::thread::Builder::new()
                .name("mk7-audio".into())
                .spawn(move || {
                    let frame_ns = (1_000_000_000.0f64
                        * mk7_kernel::dsp::DSP_SAMPLES_PER_FRAME as f64
                        / mk7_kernel::dsp::DSP_SAMPLE_RATE as f64)
                        .round() as u64;
                    let period = std::time::Duration::from_nanos(frame_ns);
                    let mut next_tick = std::time::Instant::now() + period;
                    let mut dsp_buf = [0i16; mk7_kernel::dsp::DSP_SAMPLES_PER_FRAME * 2];
                    loop {
                        let now = std::time::Instant::now();
                        if next_tick > now {
                            std::thread::sleep(next_tick - now);
                        } else if now - next_tick > period * 8 {
                            next_tick = now;
                        }
                        next_tick += period;
                        let gain = if vb_audio_en.load(std::sync::atomic::Ordering::Relaxed) {
                            f32::from_bits(vb_audio_vol.load(std::sync::atomic::Ordering::Relaxed))
                        } else {
                            0.0
                        };
                        let produced = unsafe {
                            let sh = &*(audio_shared as *const SharedHost);
                            if let Ok(mut host) = sh.inner.lock() {
                                let n = host.kernel.tick_dsp_audio(
                                    audio_mem as *mut u8,
                                    gain,
                                    &mut dsp_buf,
                                );
                                vb_voices.store(
                                    host.kernel.dsp_mixer.active_voices,
                                    std::sync::atomic::Ordering::Relaxed,
                                );
                                n
                            } else {
                                0
                            }
                        };
                        if produced > 0 {
                            if let Ok(mut ring) = vb_audio_ring.lock() {
                                if ring.len() < 16_384 {
                                    ring.extend_from_slice(&dsp_buf[..produced * 2]);
                                }
                            }
                        }
                    }
                })?;
            let mut cpu = mk7_codegen::CpuState::new(
                mem.base(),
                rt_dispatch,
                rt_svc,
                rt_fallback,
                shared_ptr.cast(),
            );
            cpu.r[13] = mk7_kernel::MAIN_STACK_TOP - 0x1000;
            cpu.tls_ptr = mk7_kernel::TLS_BASE;

            let entry = module
                .entry(exhdr.text.addr)
                .ok_or_else(|| anyhow::anyhow!("missing CRT0 entry"))?;

            // Run guest CRT0 on a worker thread so the main thread pumps SDL2 video & input at 60 Hz.
            let guest_shared = shared_ptr as usize;
            let guest_mem = mem.base() as usize;
            let guest_entry = entry as usize;
            std::thread::Builder::new()
                .name("mk7-main".into())
                .stack_size(8 * 1024 * 1024)
                .spawn(move || unsafe {
                    let mut gcpu = mk7_codegen::CpuState::new(
                        guest_mem as *mut u8,
                        rt_dispatch,
                        rt_svc,
                        rt_fallback,
                        (guest_shared as *mut SharedHost).cast(),
                    );
                    gcpu.r[13] = mk7_kernel::MAIN_STACK_TOP - 0x1000;
                    gcpu.tls_ptr = mk7_kernel::TLS_BASE;
                    let fp: mk7_codegen::CompiledFn = std::mem::transmute(guest_entry);
                    fp(&mut gcpu);
                })?;

            let _ = cpu;
            if let Some(mut w) = window {
                let mut local_top = vec![0u8; 400 * 240 * 4];
                let mut local_top_size = (400u32, 240u32);
                let mut local_top_seq = u64::MAX;
                let mut local_bot = vec![0u8; 320 * 240 * 4];
                let mut local_bot_size = (320u32, 240u32);
                let mut local_bot_seq = u64::MAX;
                let mut last_target_fps = mk7_pica::settings::clamp_frame_rate_preset(
                    w.settings.graphics.frame_rate,
                );
                let mut next_frame_deadline = std::time::Instant::now()
                    + std::time::Duration::from_secs_f64(1.0 / last_target_fps as f64);
                let mut fps_timer = std::time::Instant::now();
                let mut fps_frames = 0u32;
                let mut prev_guest_frames = 0u64;
                let mut last_iter = std::time::Instant::now();
                let mut local_audio = Vec::<i16>::with_capacity(4096);
                loop {
                    let iter_now = std::time::Instant::now();
                    let iter_ms = (iter_now - last_iter).as_secs_f32() * 1000.0;
                    last_iter = iter_now;
                    w.perf.record_frame_ms(iter_ms);

                    let inp = w.poll_input();
                    if !inp.running {
                        break;
                    }
                    skip_re_flag.store(
                        w.settings.graphics.skip_right_eye_pass,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    tex3d_lin_flag.store(
                        w.settings.graphics.tex3d_linear_filter,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    render_scale_atom.store(
                        w.settings.graphics.render_scale.clamp(1, 4),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    audio_enabled_flag.store(
                        w.settings.audio.enabled,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    audio_vol_bits.store(
                        w.settings.audio.volume.to_bits(),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    if let Ok(pack) = tex_pack.try_lock() {
                        pack.dump_enabled.store(
                            w.settings.graphics.dump_textures,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        pack.replace_enabled.store(
                            w.settings.graphics.replace_textures,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        w.perf.tex_dumped = pack.dumped_count.load(std::sync::atomic::Ordering::Relaxed);
                        w.perf.tex_replaced = pack.replaced_count.load(std::sync::atomic::Ordering::Relaxed);
                    }
                    if w.reload_textures_req {
                        w.reload_textures_req = false;
                        tex_pack_reload.store(true, std::sync::atomic::Ordering::Release);
                    }
                    w.perf.active_voices =
                        active_voices_atom.load(std::sync::atomic::Ordering::Relaxed);
                    local_audio.clear();
                    if let Ok(mut ring) = audio_ring.lock() {
                        if !ring.is_empty() {
                            std::mem::swap(&mut local_audio, &mut *ring);
                        }
                    }
                    if !local_audio.is_empty() {
                        w.audio.push(&local_audio);
                    }
                    inp_held.store(inp.held, std::sync::atomic::Ordering::Relaxed);
                    if inp.pressed_latch != 0 {
                        inp_latch.fetch_or(inp.pressed_latch, std::sync::atomic::Ordering::AcqRel);
                    }
                    let cpack = ((inp.circle_x as u16) as u32) | (((inp.circle_y as u16) as u32) << 16);
                    inp_circle.store(cpack, std::sync::atomic::Ordering::Relaxed);
                    let tpack = (u64::from(inp.touch_down) << 32)
                        | ((inp.touch_y as u64) << 16)
                        | (inp.touch_x as u64);
                    inp_touch.store(tpack, std::sync::atomic::Ordering::Release);
                    if inp.touch_latch {
                        let lpack = (1u64 << 32)
                            | ((inp.touch_y as u64) << 16)
                            | (inp.touch_x as u64);
                        inp_touch_latch.store(lpack, std::sync::atomic::Ordering::Release);
                    }

                    if let Ok(fb) = fb_out.try_lock() {
                        w.perf.draws = fb.draws;
                        if fb.top_seq != local_top_seq {
                            if local_top.len() != fb.top_rgba.len() {
                                local_top.resize(fb.top_rgba.len(), 0);
                            }
                            local_top.copy_from_slice(&fb.top_rgba);
                            local_top_size = fb.top_size;
                            local_top_seq = fb.top_seq;
                        }
                        if fb.bot_seq != local_bot_seq {
                            if local_bot.len() != fb.bottom_rgba.len() {
                                local_bot.resize(fb.bottom_rgba.len(), 0);
                            }
                            local_bot.copy_from_slice(&fb.bottom_rgba);
                            local_bot_size = fb.bottom_size;
                            local_bot_seq = fb.bot_seq;
                        }
                        if fps_timer.elapsed() >= std::time::Duration::from_secs(2) {
                            let elapsed_s = fps_timer.elapsed().as_secs_f64();
                            w.perf.guest_fps =
                                (fb.frames.saturating_sub(prev_guest_frames) as f64 / elapsed_s) as f32;
                            prev_guest_frames = fb.frames;
                        }
                    }
                    w.present_frames(
                        &local_top,
                        local_top_size.0,
                        local_top_size.1,
                        local_top_seq,
                        &local_bot,
                        local_bot_size.0,
                        local_bot_size.1,
                        local_bot_seq,
                    );
                    fps_frames += 1;
                    if fps_timer.elapsed() >= std::time::Duration::from_secs(2) {
                        let fps = fps_frames as f64 / fps_timer.elapsed().as_secs_f64();
                        w.set_current_fps(fps as f32);
                        eprintln!("[fps] {fps:.1} fps (window)");
                        fps_frames = 0;
                        fps_timer = std::time::Instant::now();
                    }
                    let target_fps = mk7_pica::settings::clamp_frame_rate_preset(
                        w.settings.graphics.frame_rate,
                    );
                    let target_dt = std::time::Duration::from_secs_f64(1.0 / target_fps as f64);
                    if target_fps != last_target_fps {
                        last_target_fps = target_fps;
                        next_frame_deadline = std::time::Instant::now() + target_dt;
                    } else {
                        let now = std::time::Instant::now();
                        if next_frame_deadline > now {
                            let remaining = next_frame_deadline - now;
                            if remaining > std::time::Duration::from_micros(1_500) {
                                std::thread::sleep(
                                    remaining - std::time::Duration::from_micros(1_000),
                                );
                            }
                            while std::time::Instant::now() < next_frame_deadline {
                                std::hint::spin_loop();
                            }
                        }
                        let after = std::time::Instant::now();
                        next_frame_deadline += target_dt;
                        if after > next_frame_deadline + target_dt {
                            next_frame_deadline = after + target_dt;
                        }
                    }
                }
            } else {
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
            }
            Ok(())
        }
        _ => {
            print_usage(bin);
            bail!("invalid arguments");
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
