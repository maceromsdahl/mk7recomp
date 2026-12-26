# mk7recomp

[![CI](https://github.com/maceromsdahl/mk7recomp/actions/workflows/ci.yml/badge.svg)](https://github.com/maceromsdahl/mk7recomp/actions/workflows/ci.yml)

Pure-Rust, self-contained static recompiler and native Linux/Windows/macOS runtime for user-supplied **decrypted** Nintendo 3DS Mario Kart 7 `.cia` archives.

> **Bring your own file:** `mk7recomp` accepts only already-decrypted `.cia` files (`NoCrypto` NCCH). It contains no decryption keys, titlekey handling, or DRM-bypass code, and no copyrighted Nintendo assets or machine code are included.

## Status

| Phase | Crate | Status | Notes |
|---|---|---|---|
| 0 | `mk7-cia` | Done | CIA/TMD/NCCH/ExHeader/ExeFS/BLZ/RomFS/Yaz0/SARC/DVLB parser; verified `CTR-P-AMKE` v2112 (`21 DVLB / 65 DVLE`). |
| 1 | `mk7-arm11` | Done | ARMv6K + VFPv2 decoder & CFG recovery (RVCT `.init_array` tables + 3-word prologues + `.text` literal-pool/tail-thunk seeding + `custom_lr_target` support; `25,077` functions, `0` unknown in reachable CFG). |
| 2 | `mk7-codegen` | Done | Self-contained Cranelift -> cached native bundle (`CODEGEN_VERSION = 21`, multi-arch `x86_64`/`aarch64` ISA & ABI via `target_lexicon`, pure-Rust ELF/COFF/Mach-O loader with trampoline stubs & `MAP_JIT` W^X support, zero `gcc`/`clang`, `VCVTR` round-to-nearest fix, custom-LR `ADD lr, pc, #imm` `B` and `ADD pc` jump-table call support for Mobiclip `VXS2`). |
| 3 | `mk7-kernel` | Done | 29 SVCs, 30 ACI services, per-path `HostFile` + `FsDir` (`SaveData`/`ExtData`/`SharedExtData`/`SDMC`), `FormatSaveData`, copyright-free default `CFL_DB.dat` Mii DB (`CRC-16/XMODEM`), `cfg:u` stereo display metrics, lock-free atomic `HidInputState` bridge, blocking `WaitSynchronization1`/`N` (`SVC 0x24`/`0x25`) retry loop with true calling `tid`, clean 15-region double-buffered **HLE `dsp::DSP` 24-voice audio mixer** (PCM8/PCM16/DSP-ADPCM @ `32,728 Hz` stereo with DSP word-swapped pointers & `SourceStatus` writeback), DSP handle protection & dedup, `fs.rs` dirty-flag fix, persistent service-owned IPC copy handles, and full `y2r:u`. |
| 4 | `mk7-pica` | Done | AOT Vulkan 1.2 hardware renderer (`ash` + pure-Rust `rspirv` 6-stage TEV fragment shader with `TEX0`/`TEX1`/`TEX2`, `uv0..2`, `t2sel`, `DOT3` RGB/RGBA, `0x0E0` `combiner_buffer`, `alpha_func 0..7`, blend factors `0..14` + ops `ADD`/`SUB`/`RSUB`/`MIN`/`MAX` + `BLEND_CONSTANTS`, real `CCW` face culling, `D32_SFLOAT_S8_UINT` hardware stencil shadow volumes, linear filtering, exact 16/24-bit depth clears & `depth_func`, zero-copy `HOST_CACHED` async readback drain, safe texture eviction, persisted `~/.cache/mk7recomp/vk_pipeline_cache.bin`, 48 pre-compiled pipelines). Supports live **1x–4x native internal GPU resolution scaling**, **GPU temporal frame interpolation** (`60 FPS (native)`, `100`, `144`, `240`, `360 FPS`), **SDL2 `AudioQueue` stereo output**, **hot-plugged SDL2 `GameController` support** (radial deadzone + Nintendo/Standard face layouts), **4 dual-screen layout presets** (`Stacked`, `Side-by-Side`, `Top + PiP`, `Top Only`), **live Performance Stats overlay** (sparkline, guest/host FPS, draws, active voices), and **custom PNG texture dump/replace packs**. Includes PICA200 Geometry Shader (`GS`) engine with draw-persistent `ShaderExecState`, `Format 1i` (`0x18..=0x1B`: `DPHI`/`DSTI`/`SGEI`/`SLTI`), `JMPU` invert, VS `DST`/`EX2`/`LG2`, signed 8-bit `LOOP` step & clamped `MOVA`, and spec-accurate `0x22E`/`0x22F` draw triggers. |
| 5 | `mk7-app` | Done (core) | Default `mk7recomp <mk7.cia>` launches the SDL2 window with pre-launch AOT Vulkan shader loading, live `32,728 Hz` stereo audio, keyboard/Circle Pad/gamepad/mouse input, ImGui `F1` settings overlay (`Keybinds`, `Graphics`, `Audio`, `Controller`, `Tools`), live `.moflex` video previews in Mode Select and Cup Select, full 3D menus/garage/Super Glider with hardware stencil kart shadows, and full 3D Toad Circuit races with particles/exhaust flames/drift smoke/sparks. |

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

## Known Limitations & Roadmap

- **Audio (`dsp::DSP`):** Core 24-voice PCM8/PCM16/DSP-ADPCM HLE mixing works at `32,728 Hz` stereo; DSP reverb/biquad filters are not yet implemented.
- **Direct Vulkan Swapchain & GPU Vertex Shaders:** Offscreen Vulkan rendering currently uses a zero-copy `HOST_CACHED` async readback drain into SDL2; moving presentation to a direct `VkSwapchainKHR` and running PICA200 `DVLB` vertex shaders on the GPU are planned next.
- **3D Stereoscopic mode:** Discarded right-eye pass is skipped on the host for single-screen presentation and 60 FPS headroom.

## Build Prerequisites & Platform Notes

- **Common:** Rust toolchain (`stable`).
- **Linux (`x86_64`):** `libsdl2-dev`, `libvulkan-dev`, and `pkg-config`.
  - Config/data/cache follow XDG (`~/.config/mk7recomp`, `~/.local/share/mk7recomp`, `~/.cache/mk7recomp`).
- **Windows (`x86_64`):** `cmake` (for bundled static SDL2 — zero `SDL2.dll` required at runtime; on CMake 4+, set `CMAKE_POLICY_VERSION_MINIMUM=3.5`). Vulkan (`vulkan-1.dll`) is provided by your NVIDIA/AMD/Intel GPU driver.
  - Config/data/cache use `%APPDATA%\mk7recomp` and `%LOCALAPPDATA%\mk7recomp\cache`.
  - Console subsystem is enabled so CLI flags (`--inspect`, `--analyze`, `--boot-probe`) and logs stay visible.
- **macOS (`aarch64` Apple Silicon & `x86_64` Intel):** `cmake` (for bundled static SDL2 — zero `libSDL2.dylib` required; on CMake 4+, set `CMAKE_POLICY_VERSION_MINIMUM=3.5`). On first launch, if system Vulkan/MoltenVK isn't found, `mk7recomp` automatically downloads and SHA-256-verifies the official `KhronosGroup/MoltenVK` `v1.4.2` dylib into `~/Library/Application Support/mk7recomp/runtime/`.
  - Config/data/cache use `~/Library/Application Support/mk7recomp` and `~/Library/Caches/mk7recomp`.
  - For hardened runtime / `.app` packaging on Apple Silicon, ad-hoc sign with the included JIT entitlement:
    ```bash
    codesign --force --sign - --entitlements packaging/macos/entitlements.plist target/release/mk7recomp
    ```
- **Cross-platform cache isolation:** Compiled object caches are named `<sha16>_<arch>-<os>.mk7o` so caches never collide if copied across platforms.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).

## Development

```bash
cargo test --workspace
```

See [PLAN.md](PLAN.md) for the full architecture and milestone breakdown.
