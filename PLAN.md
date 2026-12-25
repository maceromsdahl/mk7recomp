# mk7recomp — Architecture & Implementation Plan

A **pure-Rust, self-contained** static recompiler and native Linux runtime for user-supplied **decrypted** Nintendo 3DS Mario Kart 7 `.cia` archives.

> **Scope & Legal Boundary:** `mk7recomp` accepts only already-decrypted `.cia` files (`NoCrypto` NCCH). It contains no decryption keys, titlekey handling, or DRM-bypass code, and no copyrighted Nintendo code or assets are committed to this repository.

---

## 1. Verified Target Facts (`mk7.cia`)

Observed read-only from the local test file (`mk7.cia`, not tracked in git):

| Property | Value |
|---|---|
| File size / SHA-256 | `665,146,432` bytes / `9406b889de65de8d1ea7d8aeaab07c855bfe32fa2703532d936bb37f2830306d` |
| Encryption | Fully decrypted (`cia_encrypted=False`, NCCH `NoCrypto=True` on all 3 contents) |
| Game NCCH (Content 0) | Title ID `0x0004000000030800` (`CTR-P-AMKE`, USA), Title Version `2112` |
| Extra contents | Content 1 (manual, `1.04 MiB`), Content 2 (Download Play child, `25.3 MiB`) |
| `.code` (compressed → raw) | `0x3039b0` → `0x577000` bytes (BLZ), SHA-256 `5524740f9552f518085eec0cdc163d8666d6bfe5a4f3ca3674f195103eaeede7` |
| Memory layout (ExHeader) | `.text` `0x00100000` (`0x4eb57c`), `.ro` `0x005ec000` (`0x67b04`), `.data` `0x00654000` (`0x22fa0`), `.bss` `0x47568`, stack `0x4000`, save `0x80000` (512 KiB) |
| Dynamic modules | None (no `.cro`/`.crr` in RomFS — all game code is statically linked in `.code`) |
| ISA profile (`.text`) | Virtually pure ARMv6K (no Thumb detected; ~64k `BL`, ~15.6k `STMFD SP!`, `101,971` VFPv2 ops, `40` `LDREX*`, `381` TLS `MRC p15` reads) |
| OS surface (ExHeader ACI) | 30 services, 29 real SVCs observed in `.text` (`0x01`–`0x3c`, including `0x32` `SendSyncRequest` at 337 sites) |
| RomFS | 202 dirs, 621 files (`Course`, `Driver`, `Kart`, `Menu3D`, `Patch`, `Sound`, `UI`, `banner`, `cec`, `replay`, + 4 root `.szs`). `Patch/Course/` holds 4 patched `.kmp` files. |
| Audio | 88 `.bcstm` files (all encoding `2`: DSP-ADPCM), 54 `.bcgrp` sound groups |
| FMVs | 5 `.moflex` files (`272 MiB` total): `CourseSelectBattle`, `CourseSelectRace`, `ModeSelect`, `Ending`, `Ending2` |
| Shaders (`DVLB`) | **21 total / 65 `DVLE`**: 3 in `.code` (`0x602c00`, `0x603000`, `0x603280`) + 18 in `/Common.szs` (hash-only SARC entries, incl. 1 embedded in `CGFX` `hash_d48371e8`). Fragment shading is fixed-function PICA200 TEV state via `gsp::Gpu`. |

### Host Toolchain Baseline
- Rust `1.100.1` / Cargo `1.100.1`
- Runtime libs present: `libvulkan.so.1` (RTX 3050 Laptop Vulkan 1.4.357 / RADV 1.4.354), `libSDL2-2.0.so` (+ dev symlink), `libpipewire-0.3`, `libpulse`, `libasound`
- Note: `ash` loads `libvulkan.so.1` dynamically (no `libvulkan-dev` headers required).
- REA reports Hopper Disassembler available for targeted static cross-checking.

---

## 2. Core Technical Decisions

1. **Pure Rust workspace** — lifter, codegen, HLE kernel, DSP audio, PICA200→Vulkan renderer (`ash` + `sdl2`), and launcher in Cargo.
2. **Self-contained AOT compilation (no `gcc`/`clang` needed by players)** — Cranelift (`cranelift-frontend` + `cranelift-object` / custom cached native code+reloc loader via `mmap(PROT_READ|PROT_EXEC)`). First launch lifts `.code` and compiles to a cached x86-64 native module in `~/.cache/mk7recomp/`; subsequent launches map and boot immediately.
3. **Full single-player parity target** — staged in verifiable vertical slices so we test early while building toward menus, Grand Prix, Time Trials, Battle, unlocks, 512 KiB saves, DSP audio, `.moflex` FMVs (`y2r:u`), and clean offline Mii/StreetPass/network stubs.
4. **Pre-launch Vulkan shader loading** — compile all 21 `DVLB` shaders to SPIR-V directly in Rust (`rspirv`, no external `glslangValidator` needed) + pre-warm PICA200 TEV fragment pipelines from a baked, copyright-free register-state manifest behind a loading bar, persisted via `VkPipelineCache` on disk, with a TEV uber-shader fallback for any unseen state (background async compile + cache append).
5. **Faithful 3DS display first** — `400×240` top + `320×240` bottom stacked inside an SDL2 Vulkan window at 60 fps, with clean render-target abstractions so resolution scaling and widescreen can be added cleanly later.

---

## 3. Cargo Workspace Layout

```text
mk7recomp/
├── Cargo.toml
├── PLAN.md
├── crates/
│   ├── mk7-cia/       # Decrypted CIA/NCCH/ExHeader/ExeFS/BLZ/RomFS/Yaz0/SARC reader + SHA-256 profiles
│   ├── mk7-arm11/     # ARMv6K + VFPv2 decoder, CFG & function recovery, structured IR
│   ├── mk7-codegen/   # Cranelift lifter -> cached native x86-64 object/image loader + SVC/indirect dispatch
│   ├── mk7-kernel/    # 3DS kernel (threads, sync, memory, TLS, IPC) + 30 ACI services + HLE DSP audio + y2r:u
│   ├── mk7-pica/      # PICA200 GX command parser, DVLB/TEV -> SPIR-V (rspirv), ash Vulkan renderer & pre-loader
│   └── mk7-app/       # Player CLI/launcher (mk7recomp <path/to/mk7.cia>), loading UI, SDL2 input, cache & saves
└── manifests/
    └── amke_2112/     # Copyright-free metadata only: function map overrides, TEV pipeline state manifest
```

---

## 4. Phased Implementation Plan

### Phase 0 — Repo Scaffold & CIA/Asset Ingestion (`mk7-cia`)
- Initialize Cargo workspace and unit tests.
- Parse CIA header, TMD, Content 0 NCCH, verify `NoCrypto` flag (reject encrypted CIAs with a clear error message — no decryption code).
- Parse ExHeader (memory layout, stack, save size, ACI services/SVCs), ExeFS, BLZ-decompress `.code`, verify SHA-256 against profile (`CTR-P-AMKE` v2112 first, versioned table for future regions/versions).
- Parse RomFS (IVFC Level 3), Yaz0 decompression, SARC parser (handling hash-only entries in `Common.szs`).
- Extract all 21 `DVLB` shaders (3 from `.code` + 18 from `/Common.szs`) in memory/cache.
- **Exit gate:** `mk7recomp --inspect mk7.cia` reports exact layout, SHA-256, 30 services, 21 `DVLB` shaders, and validates RomFS integrity cleanly.

### Phase 1 — ARMv6K + VFPv2 Decoder & CFG Recovery (`mk7-arm11`)
- Complete ARMv6K instruction decoder (data processing, barrel shifter, multiply/long-mul/saturated, load/store single/half/signed/double/multiple, branch/BL/BX/BLX, `CLZ`/`REV`/`UXT`/`SXT`, `LDREX`/`STREX`, `MRC`/`MCR` `p15` TLS, `SVC`).
- Complete VFPv2 decoder (`VLDR`/`VSTR`, `VLDM`/`VSTM`, `VMOV`, `VADD`/`VSUB`/`VMUL`/`VDIV`/`VMLA`/`VMLS`/`VNMLA`/`VNMLS`/`VFMA`-none, `VCMP`/`VMRS`/`VCVT`/`VSQRT`/`VABS`/`VNEG`).
- Function & CFG recovery: seed from CRT0 (`0x00100000`), recursive `BL` targets, switch/jump tables, `.ro`/`.data` vtables & function pointers; handle tail calls and indirect branches.
- Cross-check ambiguous functions/entry stubs with REA + Hopper Disassembler (using a local gitignored scratch copy of `.code`).
- **Exit gate:** ≥99.5% of executable `.text` decoded cleanly with zero unknown opcodes on reachable CFG; round-trip disassembly & function-count report verified.

### Phase 2 — Cranelift Self-Contained AOT Compiler (`mk7-codegen`)
- Guest CPU state struct (`r0–r15`, lazy NZCV flags, `s0–s31`/`d0–d15`, `fpscr`, TLS ptr, exclusive monitor, cycle/yield counter).
- Flat guest virtual address space (`mmap`-reserved 4 GiB or checked base-relative arena matching 3DS layout: `.text`/`.ro`/`.data`/`.bss` at `0x00100000`, linear FCRAM heap, VRAM, shared memory, DSP memory, TLS pages, thread stacks).
- Lift every recovered ARM11 function to Cranelift IR:
  - Direct calls for static `BL` targets; fast open-addressed jump table for indirect `BX`/`BLX`/`LDM PC` calls.
  - `SVC` emits a direct host trampoline call (`rt_svc(ctx, imm)`).
  - `LDREX`/`STREX` lowered to atomic CAS / exclusive monitor ops.
- Emit cached native x86-64 artifact via `cranelift-object` (with a minimal pure-Rust ELF-relocatable loader calling `mmap` + `mprotect(PROT_READ|PROT_EXEC)` and resolving runtime symbols — **zero external linker required**).
- **Exit gate:** First-run compile finishes cleanly into `~/.cache/mk7recomp/`, second run loads in `<250 ms`, and lifted CRT0 + early `nn::os` init executes natively up to first `SendSyncRequest`.

### Phase 3 — 3DS Kernel, IPC & Full Offline Services (`mk7-kernel`)
- **Kernel & threading:** Cooperative or host-thread-backed 3DS scheduler matching priorities, `CreateThread`, `SleepThread`, `CreateMutex`/`Event`/`Semaphore`/`ArbitrationLock`, `WaitSynchronization1`/`N`, `ControlMemory` (heap/linear alloc), `MapMemoryBlock`, `OutputDebugString`, `GetSystemTick`.
- **Core services:**
  - `APT:U` (app lifecycle, notifications, applet launch stubs, Mii selector stub returning default Mii)
  - `fs:USER` (RomFS streaming from CIA/cache, 512 KiB SaveData backed by a local file, ExtData/SDMC stubs)
  - `hid:USER` (SDL2 keyboard + gamepad + mouse mapped to bottom touchscreen; gyro/accel defaults)
  - `cfg:u` (region USA, language EN, username, sound mode, system info)
  - `ptm:u`, `ndm:u`, `ir:USER`, `mic:u`, `cam:u` (clean offline defaults)
  - `frd:u`, `ac:u`, `cecd:u`, `boss:U`, `news:u`, `nwm::UDS`, `dlp:FKCL`, `dlp:SRVR`, `soc:U`, `http:C`, `ssl:C`, `nim:aoc`, `am:app`, `ldr:ro`, `pxi:dev`, `$hioFIO`, `$hostio*` (clean offline stubs matching exact IPC response layouts expected by MK7)
- **Media & audio:**
  - `dsp::DSP` HLE audio engine (command pipes, shared memory double-buffer, DSP-ADPCM voice decoder, volume/pan/biquad/pitch/reverb mixing, SDL2/PipeWire audio output).
  - `y2r:u` YUV→RGB converter so MK7's own recompiled Mobiclip decoder plays all 5 `.moflex` FMVs cleanly.
- **Exit gate:** Game reaches main menu loop headlessly (or with stubbed GSP), reads RomFS assets, creates/loads save data, and decodes DSP audio frames without hanging.

### Phase 4 — PICA200→SPIR-V Translator & Pre-Launch Vulkan Renderer (`mk7-pica`)
- **GX / `gsp::Gpu`:** Event signaling (`VBlank`, `P3D`, `PSC0`/`PSC1`, `PPF`, `PDC0`/`PDC1`), framebuffer swap, `GX` display transfer, memory fill, texture copy, and PICA200 command-list executor.
- **Shader translator (`rspirv`, pure Rust):**
  - `DVLB`/`DVLP`/`DVLE` PICA200 vertex/geometry shader bytecode → SPIR-V (float24-aware math, bool/int/float uniform banks, relative addressing, flow control, output semantic mapping).
  - PICA200 fixed-function **TEV fragment generator** → SPIR-V (6 combiner stages, primary/secondary color, bump/normal, procedural lighting LUTs, alpha test, fog, fragment ops, blending).
- **Texture decoder:** Morton swizzling + ETC1/ETC1A4, RGBA8, RGB8, RGB565, RGBA5551, RGBA4444, IA8, I8, IA4, I4, A8, A4, plus LRU Vulkan image cache invalidated by guest memory writes.
- **Pre-launch shader loader & caching:**
  1. Display a minimal SDL2/Vulkan progress window on launch.
  2. Compile all 21 `DVLB` shaders → SPIR-V (parallelized across CPU threads via `rayon`).
  3. Pre-build `VkPipeline` objects from `manifests/amke_2112/tev_manifest.bin` (state keys only, no Nintendo data).
  4. Load/save `VkPipelineCache` + SPIR-V cache under `~/.cache/mk7recomp/`.
  5. Bind an uber-shader fallback for any unmanifested TEV state, compile its specialized pipeline asynchronously, hot-swap, and append its state key to the local cache.
- **Faithful presentation:** `400×240` top + `320×240` bottom stacked inside an SDL2 Vulkan swapchain, VSync/60 fps pacing.
- **Exit gate:** Zero shader-compilation stutter across menu → cup select → races; accurate rendering of tracks, karts, drivers, UI, lighting, fog, and shadows.

### Phase 5 — Full Single-Player Parity & Hardening (`mk7-app`)
- End-to-end verification of:
  - Boot logos → title screen → `.moflex` background FMVs (`CourseSelectBattle`, `CourseSelectRace`, `ModeSelect`, `Ending`, `Ending2`)
  - Grand Prix (50cc/100cc/150cc/Mirror, all 32 tracks), Time Trials (incl. ghost save/load), Balloon Battle, Coin Runners
  - Unlocks, kart customization, pause/resume, save persistence across restarts
  - Audio quality (music `.bcstm`, SFX `.bcgrp`, doppler/pitch)
  - Clean user UX: first-run progress reporting, helpful error messages for encrypted/unsupported `.cia` files, config file for key/gamepad bindings, cache rebuild flag
- Collect verified TEV state manifest keys from full playthrough into `manifests/amke_2112/tev_manifest.bin`.
- **Exit gate:** Fresh user runs `mk7recomp path/to/mk7.cia` on Linux with no external compiler/toolchain and completes full single-player races with pre-loaded Vulkan shaders, audio, FMVs, and saves.

---

## 5. Key Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Indirect branch / jump-table discovery gaps in `.code` | Combine static heuristics with runtime trap-logging of unmapped indirect targets + targeted Hopper/REA verification + override table in `manifests/amke_2112/`. |
| Self-modifying code / JIT assumptions | MK7 has no `.cro` modules and runs standard compiled C++; trap unexpected writes to `.text` to verify. |
| Cranelift codegen speed vs LLVM | Enable Cranelift `opt_level=speed`, lazy CPSR flags, inline guest memory fast-path, and parallel per-chunk compilation with `rayon`. Revisit LLVM only if profiling shows CPU bottleneck. |
| PICA200 fragment shader permutation explosion | Baked manifest covers all states seen in a full single-player sweep; uber-shader fallback prevents frame drops for unseen states while async compilation fills the cache. |
| DSP audio timing / crackle | Drive `dsp::DSP` interrupts accurately relative to frame ticks and use a lock-free ring buffer into SDL2 audio callback. |
| Mobiclip `.moflex` threading & `y2r:u` | Support multi-threaded `y2r:u` conversion events accurately and validate color matrix/block layouts against all 5 FMVs. |
| Version differences (EUR/JPN/v1.0/v1.1/v1.2) | Gate strictly by `.code` SHA-256 on launch; keep manifests keyed by build ID so additional regions/versions slot in cleanly later. |
