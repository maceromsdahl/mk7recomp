fn main() {
    // sdl2-sys 0.37 omits advapi32 when statically linking SDL2 on MSVC Windows
    // (needed by SDL_windows.obj / SDL_windowsmouse.obj for RegOpenKeyExW/RegQueryValueExW/RegCloseKey).
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        println!("cargo:rustc-link-lib=advapi32");
    }
}
