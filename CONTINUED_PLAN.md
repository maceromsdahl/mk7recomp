# mk7recomp — Continued Plan

Last updated: 2026-12-25 (paused before fixing remaining graphics, save-reload, Mii, and Y2R items)

See [PLAN.md](PLAN.md) for the original architecture and phase breakdown.

## Current Verified State

- **Workspace builds cleanly** in release mode (`cargo build --release -p mk7-app`) with pure Rust (`ash` + `rspirv` + `sdl2` + `cranelift`).
- **AOT recompilation & boot:** Recompiles 25,064 functions from decrypted `mk7.cia` (`CODEGEN_VERSION = 11`, cached at `~/.cache/mk7recomp/5524740f9552f518.mk7o`) and boots across 13 real OS threads at ~40–60 FPS with lock-free `rt_dispatch` and atomic `LDREX`/`STREX`.
- **Kernel & IPC fixes completed:**
  - `TLS + 0x180` static receive buffer table (`ReadPipeIfPossible`, `ReadHWRegs`, `GetConfigInfoBlk2`).
  - VFPv2 `opc=0b111` unary/convert/compare bit-7 selector fix (`VNEG`/`VSQRT`, `VMOV`/`VABS`).
  - Real per-path virtual archives in `crates/mk7-kernel/src/fs.rs` (`savedata/`, `extdata/`, `shared_extdata/`, `sdmc/`).
  - `FsUser::0x080B` (`OpenDirectory`) + `ServiceKind::FsDir` (`0x0801` Read, `0x0802` Close) and `FsUser::0x0808` (`CreateFile`).
  - `FsUser::0x084C` (`FormatSaveData`) clears `savedata/` and zero-fills fallback buffer.
  - `open_dir` fixed so it only `create_dir_all`s the root `savedata/` directory (not subpaths like `system2.dat`).
  - Minimal copyright-free `CFL_DB.dat` (`0x4BD20` B, `CFOG`/`CFHE`/`CFRA`, CRC16-XMODEM at `0xC81E`, 1 `"Player"` Mii) generated on `OpenArchive(0x0000_0007)`, plus `frd:u::0x000A` (`GetMyMii`) returning the same default Mii.
  - Real MK7 save files created on disk:
    - `~/.local/share/mk7recomp/savedata/system0.dat` (20,692 B, magic `SSDC`, valid CRC32 `0x07f65640` at `0x50d0`)
    - `~/.local/share/mk7recomp/savedata/system1.dat` (20,692 B, byte-for-byte identical to `system0.dat`)
    - `~/.local/share/mk7recomp/shared_extdata/ubll.lst` (12,000 B written by MK7)
    - `~/.local/share/mk7recomp/shared_extdata/CFL_DB.dat` (310,560 B seeded)
- **Live PICA200 software rasterizer & SDL2 window:**
  - `crates/mk7-pica/src/raster.rs` executes nested command lists (`0x23C`/`0x23D`), vertex shaders, `IA4`/`I4`/`A4`/`HILO8` textures, wrap modes (`0x083`), 6-stage TEV combiners, blending (`0x100`/`0x101`), `DISPLAY_TRANSFER`, and `TEXTURE_COPY`.
  - Real MK7 UI dialogs render and respond to `A` / touch input:
    - `"The Mario Kart 7 save data is corrupted and will be deleted."` + glossy yellow/orange `OK` button.
    - `"Creating save data..."` -> `"Save data created."` -> `"There are currently no Mii characters in Mii Maker."`
  - One run with `system2.dat` present dismissed the Mii dialog and reached `Y2rU::0x002b` (`DriverInitialize`) for the opening `.moflex` FMV.

## Temporary Debug State Currently Left in Repo

Revert/clean these before finishing:

1. **`crates/mk7-pica/src/raster.rs` (~line 922):** Currently has `for (si, &base) in TEV_BASES.iter().take(1).enumerate()` (temporary st0-only bypass used to read dialog text). **Must be restored** to `TEV_BASES.iter().enumerate()` once the TEV stage 3–5 alpha issue is solved.
2. **`crates/mk7-pica/src/raster.rs`:** Leftover `dbg_tev = false;` / `DRAW_DBG` / `printed_px` debug scaffolding around lines 496 and 841.
3. **`crates/mk7-kernel/src/services.rs`:** Verbose `eprintln!` debug logs in `FsUser::0x0802`/`0x0803` (`[fs] Open`, `bin_path`), `FsUser::0x080C` (`[fs] OpenArchive`), `FsFile::0x0802` (`[fs] Read`), and `main.rs` (`[probe`, `[ipc new]`, `[gsp]`).
4. **`crates/mk7-app/src/main.rs` (lines 813–863):** Default GUI launch arm still includes `MK7_PRESS_A` / `MK7_DUMP_PPM` / `[probe Ns]` logging copied from `--boot-probe`; keep probe hooks gated to `--boot-probe` only.

## Remaining Work (Priority Order)

### 1. Fix PICA200 Text Rendering (TEV Stages 3–5, Position Offset, Color)
- **Invisible text with full 6-stage TEV:**
  - On `nw::font` draws (`d#992` `OK`, `d#997` dialog text), MK7 writes `st3: s3=0ee30ee3`, `st4: s4=0fde0fde, c4=00040004 (Interpolate), k4=0x01ffffff`, `st5: s5=0ff00ff0, c5=00010001`, and `0x0FD` (`buf`) = `0x00ffffff` / `0x00141414` / `0x01141414`.
  - Because `k4.a = 0x01` (`1/255`) and `buf.a = 0x00` or `0x01`, `st4` outputs `alpha <= 1/255` (`c_final.a = 0.00026..0.00392`).
  - Similarly, card background draws (`d#994`–`d#996`, `fmt=0xc` ETC1, `k4=0xff46739b`) have `v0.color.a = 0.00`, causing `at=true aref=0` and `st5` (`Modulate(primary, prev)`) to discard them completely.
  - **Action:** Trace the guest command-list generation / VFP / float-to-u8 path to find whether MK7 itself is miscomputing those alpha values due to a recompiler bug, OR whether a PICA200 register/write/mask bug in `raster.rs` is misinterpreting `0x0F3`/`0x0FD`/vertex colors.
- **Right-shifted & clipped text (`+160px`):**
  - Measured on `mk7_mii_ok.png` (320px bottom screen):
    - `OK` button: `x = 91..226` (center `158.5`, correct).
    - Dialog text (`"The Mario Kart 7 s..."`): `x = 158..319` (starts at center, clipped on right).
    - `OK` text: `x = 160..219` (starts at center, shifted right).
  - **Action:** Dump `v_in`, `v_out`, `c[0..8]`, `vp_x/y/w/h`, and vertex shader instructions for `d#992` vs `d#1003` to find why `nw::font` vertices land at `y_fb ≈ 268` instead of centered/left-aligned.
- **Text color mismatch:**
  - `d#997` has `v0.color = (0.08, 0.06, 0.06, 1.00)`, yet `mk7_st0.png` / `mk7_frame14.png` rendered text as dark blue `(16, 8, 132)` (`0x1050` in RGB565).
  - **Action:** Verify `RGB565` vs `RGBA4` / clear value / blend dst read path and `display_transfer` `in_fmt` for `0x1f0f8000`.
- Restore `TEV_BASES.iter().enumerate()` once fixed and verify visually (crisp dialog card, centered legible text, glossy `OK` button with filled text).

### 2. Fix SaveData Reload Across Boots
- `system0.dat` and `system1.dat` are byte-for-byte identical, 20,692 B, magic `SSDC`, with **valid CRC32 `0x07f65640`** at offset `0x50d0`.
- On subsequent boots, MK7 reads `//system1.dat` (`0x50d0` + `0x4` bytes) and closes it, yet still enters the `"save data is corrupted"` branch (`bot_nz=33316`).
- **Action:**
  - Check what happens right after `FsFile(7)::0x0808` (`Close` of `system1.dat`) and `OpenArchive(0x0000_0004)` (`p=ec`).
  - Check `FsFile::0x0802` (`Read`) return value and `FsUser::0x0804` (`DeleteFile`) / `0x0809` (`CreateDirectory` vs `CommitSaveData` / `ControlArchive`).
  - Verify whether `system1.dat`'s internal checksum/HMAC/Mii ID check fails because of a recompiler bug (`SMULBB`/`SMLABB` or VFP/CPSR) or because `0x0803`/`0x0802` returns unexpected data.
  - Also clean up any leftover `0004000000030800.sav` flat file confusion once directory-based `savedata/` is verified.

### 3. Pass the Mii Maker Check & Reach Title Screen
- MK7 still shows `"There are currently no Mii characters in Mii Maker."` even with `shared_extdata/CFL_DB.dat` and `frd:u::0x000A` implemented.
- Note: MK7 opened `0xF000_000B` (`/ubll.lst`, `/ublg.lst`) and read `ubll.lst`, but **never logged an `Open("/CFL_DB.dat")` call**.
- **Action:**
  - Find which service/file/command triggers the `"no Mii characters"` branch (check `OpenArchive` / `OpenFile` / `frd:u::0x0005`, `0x0007`, `0x0009`, `0x000A`, `0x0011..0x0017`, and `0x00193d14`/`0x00193d18`).
  - Verify `CFL_DB.dat` header/section layout if MK7 does open it via another path or command ID.
  - Re-test pressing OK on the Mii dialog (earlier run wrote `system2.dat` and hit `Y2rU::0x002b`).

### 4. Implement Real `y2r:u` Conversion & Verify Top Screen
- MK7 already invokes `Y2rU::0x002b` (`DriverInitialize`) when transitioning to the opening `.moflex` movie.
- **Action:**
  - Implement full `y2r:u` IPC handling in `crates/mk7-kernel/src/services.rs` (`SetSendingY/U/V`, `SetReceiving`, `GetTransferEndEvent`, `StartConversion`, `StopConversion`, `IsBusy`, `DriverInitialize`, etc.) wired to `crates/mk7-kernel/src/y2r.rs` (add `RGB565` / `RGBA5551` / rotation output formats as needed).
  - Verify `top_rgba` (`top_nz > 0`) displays the opening FMV and/or MK7 Title Screen on the `400x240` top screen alongside the `320x240` bottom screen.
  - Confirm `display_transfer` handles both left-eye top screen (`400x240`) and bottom screen (`320x240`) buffers properly (and skips right-eye stereo buffer).

### 5. Implement Missing ARMv6K Multiply Instructions
- Two `[fallback]` warnings occur repeatedly in MK7's audio/DSP thread:
  - `@0x00193d14: 0xe1650383` (`SMULBB r5, r3, r3`)
  - `@0x00193d18: 0xe1055c8c` (`SMLABB r5, r12, r12, r5`)
- **Action:** Decode and lift `SMULxy` / `SMLAxy` (and optionally `SMULWy` / `SMLAWy`) in `crates/mk7-arm11` and `crates/mk7-codegen/src/lift.rs`, bump `CODEGEN_VERSION`, and confirm zero `[fallback]` warnings.

### 6. Audio Output (`dsp::DSP` -> SDL2 Audio)
- MK7's audio thread is running and ticking `DSP_RAM`, but no host PCM output is wired yet.
- **Action:** Add SDL2 audio queue/callback fed from decoded `dsp::DSP` voices/frames in `mk7-kernel` + `mk7-app`.

### 7. Cleanup, Verification, and Tracking Sync
- Remove all temporary debug `eprintln!`s and `take(1)` bypass; separate `--boot-probe` env hooks from the default GUI launch path.
- Run `cargo test` across the workspace (zero warnings, all tests passing) and add targeted unit tests for:
  - VFPv2 bit-7 selector (`VNEG`/`VSQRT`, `VMOV`/`VABS`)
  - Atomic `LDREX`/`STREX`
  - MSB-first packed `float24` unpacking
  - `FsDir` (`OpenDirectory`/`Read`/`Close`) and `CFL_DB.dat` CRC16-XMODEM
- Run end-to-end visual verification on `mk7recomp --boot-probe mk7.cia` and interactive `mk7recomp mk7.cia` confirming crisp top + bottom MK7 screens and live keyboard/mouse input.
- Update `README.md` with current controls/status and sync Notion (`mk7recomp` project `4417ae9c-fcd9-8109-b1a6-c7428afc70e2`, Phase 3 `4417ae9c-fcd9-81c2-b175-ca21e5cb4d37`, Phase 5 `4417ae9c-fcd9-814e-8fe0-e4efd45490a2`, always passing `instructions_version="0.0.7"`).
