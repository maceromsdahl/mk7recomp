# mk7recomp

Pure-Rust, self-contained static recompiler and native Linux runtime for user-supplied **decrypted** Nintendo 3DS Mario Kart 7 `.cia` archives.

> **Bring your own file:** `mk7recomp` accepts only already-decrypted `.cia` files (`NoCrypto` NCCH). It contains no decryption keys, titlekey handling, or DRM-bypass code, and no copyrighted Nintendo assets or machine code are included.

## Status

| Phase | Crate | Status | Notes |
|---|---|---|---|
| 0 | `mk7-cia` | Done | CIA/TMD/NCCH/ExHeader/ExeFS/BLZ/RomFS/Yaz0/SARC/DVLB parser; verified `CTR-P-AMKE` v2112 (`21 DVLB / 65 DVLE`). |
| 1 | `mk7-arm11` | Done | ARMv6K + VFPv2 decoder & CFG recovery (RVCT `.init_array` tables + 3-word prologues + `.text` literal-pool/tail-thunk seeding + `custom_lr_target` support; `25,077` functions, `0` unknown in reachable CFG). |
| 2 | `mk7-codegen` | Done | Self-contained Cranelift -> cached native x86-64 bundle (`CODEGEN_VERSION = 21`, `0` fallback warnings on boot, cached `mmap` load, zero `gcc`/`clang`, `VCVTR` round-to-nearest fix, custom-LR `ADD lr, pc, #imm` `B` and `ADD pc` jump-table call support for Mobiclip `VXS2`). |
| 3 | `mk7-kernel` | Done | 29 SVCs, 30 ACI services, per-path `HostFile` + `FsDir` (`SaveData`/`ExtData`/`SharedExtData`/`SDMC`), `FormatSaveData`, copyright-free default `CFL_DB.dat` Mii DB (`CRC-16/XMODEM`), `cfg:u` stereo display metrics, lock-free atomic `HidInputState` bridge, blocking `WaitSynchronization1`/`N` (`SVC 0x24`/`0x25`) retry loop with true calling `tid` (eliminating 66.5k `svcBreak`s and cutting SVC rate by 47%), DSP handle protection & dedup, `fs.rs` dirty-flag fix, DSP-ADPCM decoder, persistent service-owned IPC copy handles, and full `y2r:u` (strided planar YUV420 -> 8x8 Morton-tiled RGB565 with `dst_unit`/`dst_gap`). |
| 4 | `mk7-pica` | Done | AOT Vulkan 1.2 hardware renderer (`ash` + pure-Rust `rspirv` 6-stage TEV fragment shader with `TEX0`/`TEX1`/`TEX2`, `uv0..2`, `t2sel`, `DOT3` RGB/RGBA, `0x0E0` `combiner_buffer`, `alpha_func 0..7`, blend factors `0..14` + ops `ADD`/`SUB`/`RSUB`/`MIN`/`MAX` + `BLEND_CONSTANTS`, real `CCW` face culling, `D32_SFLOAT_S8_UINT` hardware stencil shadow volumes, linear filtering, exact 16/24-bit depth clears & `depth_func`, safe texture eviction, persisted `~/.cache/mk7recomp/vk_pipeline_cache.bin`, 48 pre-compiled pipelines). Supports live **1x–4x native internal GPU resolution scaling** (`400x240` up to `1600x960` top / `1280x960` bottom) with `16x16` cache-blocked rotation transpose and without resizing the host window, plus **GPU temporal frame interpolation** (`60 FPS (native)`, `100`, `144`, `240`, `360 FPS`) using double-buffered `XBGR8888` streaming textures and hybrid sleep/spin-wait pacing while keeping the guest VBlank locked at 60 Hz. Includes PICA200 Geometry Shader (`GS`) engine, VS `DST`/`EX2`/`LG2`, signed 8-bit `LOOP` step & clamped `MOVA`, and spec-accurate `0x22E`/`0x22F` draw triggers (value-agnostic) for `SPBD` drift smoke, blue drift sparks, exhaust flames, and collision sparks. |
| 5 | `mk7-app` | Done (core) | Default `mk7recomp <mk7.cia>` launches the SDL2 dual-screen window (`400x240` top + `320x240` bottom) with pre-launch AOT Vulkan shader loading (releasing headless `VkDevice` before gameplay), deduplicated `targets.txt`, atomic touch-latch coordinates, accurate `SleepThread` pacing, live keyboard/Circle Pad/mouse input, ImGui `F1` settings overlay, live `.moflex` video previews in Mode Select and Cup Select, full 3D menus/garage/Super Glider with hardware stencil kart shadows, and full 3D Toad Circuit races with particles/exhaust flames/drift smoke/sparks. |

## Controls

| Input | 3DS Action |
|---|---|
| `Arrow Keys` | Circle Pad (steer / menu navigation) |
| `W` / `A` / `S` / `D` | D-Pad |
| `Z` / `Space` / `K` | **A** (accelerate / confirm) |
| `X` / `J` | **B** (brake / back) |
| `E` / `O` | **R** (hop / drift) |
| `Q` / `LShift` | **L** (use item) |
| `I` / `U` | **X** / **Y** |
| `Enter` | **Start** (pause) |
| `RShift` / `Backspace` / `Tab` | **Select** |
| `Mouse Left` on bottom screen | Touch screen |
| `F1` | Toggle Dear ImGui Settings overlay (keybinds & live graphics options, saved to `~/.config/mk7recomp/settings.json`) |
| `Esc` | Quit (or close Settings overlay / cancel rebind) |

## Usage

```bash
cargo build --release --bin mk7recomp

# Launch Mario Kart 7 natively (AOT Vulkan shader preload + 60 FPS dual-screen SDL2 window)
./target/release/mk7recomp path/to/mk7.cia

# Inspect CIA layout, services, SVCs, RomFS, and DVLB/DVLE shader counts
./target/release/mk7recomp --inspect path/to/mk7.cia

# Run ARMv6K/VFPv2 CFG recovery stats
./target/release/mk7recomp --analyze path/to/mk7.cia

# Lift & compile all functions to ~/.cache/mk7recomp/<sha>.mk7o (no gcc/clang needed)
./target/release/mk7recomp --compile path/to/mk7.cia

# Pre-compile all 21 DVLB / 65 DVLE shaders + TEV manifest + uber-shader on Vulkan
./target/release/mk7recomp --preload-shaders path/to/mk7.cia

# Headless boot probe (logs frame/draw/SVC progress; supports MK7_PRESS_A=1, MK7_DUMP_PPM=<prefix>)
./target/release/mk7recomp --boot-probe path/to/mk7.cia
```

## Known Limitations

- **Audio (`dsp::DSP`):** IPC-shimmed so game audio initialization completes without stalling; Teakra DSP PCM mixing/output is not implemented yet.
- **3D Stereoscopic mode:** Discarded right-eye pass is skipped on the host for single-screen presentation and 60 FPS headroom.

## Development

```bash
cargo test --workspace
```

See [PLAN.md](PLAN.md) for the full architecture and milestone breakdown.
