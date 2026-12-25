//! Custom PNG texture dumper & hot-reloadable replacement pack (`~/.local/share/mk7recomp/textures/`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

pub struct TexturePack {
    pub dump_dir: PathBuf,
    pub load_dir: PathBuf,
    pub dump_enabled: AtomicBool,
    pub replace_enabled: AtomicBool,
    pub dumped_count: AtomicUsize,
    pub replaced_count: AtomicUsize,
    dumped_hashes: HashSet<u64>,
    loaded: HashMap<u64, (u32, u32, Vec<u8>)>,
    missing_hashes: HashSet<u64>,
}

impl TexturePack {
    pub fn new(base_dir: PathBuf) -> Self {
        Self {
            dump_dir: base_dir.join("dump"),
            load_dir: base_dir.join("load"),
            dump_enabled: AtomicBool::new(false),
            replace_enabled: AtomicBool::new(false),
            dumped_count: AtomicUsize::new(0),
            replaced_count: AtomicUsize::new(0),
            dumped_hashes: HashSet::new(),
            loaded: HashMap::new(),
            missing_hashes: HashSet::new(),
        }
    }

    pub fn default_dir() -> PathBuf {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            PathBuf::from(xdg).join("mk7recomp").join("textures")
        } else if let Ok(home) = std::env::var("HOME") {
            PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("mk7recomp")
                .join("textures")
        } else {
            PathBuf::from("textures")
        }
    }

    /// Clear cached replacement lookups so edited PNGs in `load/` are picked up live.
    pub fn reload(&mut self) {
        self.loaded.clear();
        self.missing_hashes.clear();
        self.replaced_count.store(0, Ordering::Relaxed);
    }

    /// Dump a decoded `RGBA8` texture once per unique content hash when dumping is enabled.
    pub fn maybe_dump(&mut self, hash: u64, w: u32, h: u32, rgba: &[u8]) {
        if !self.dump_enabled.load(Ordering::Relaxed)
            || w == 0
            || h == 0
            || rgba.len() < (w * h * 4) as usize
            || !self.dumped_hashes.insert(hash)
        {
            return;
        }
        let _ = fs::create_dir_all(&self.dump_dir);
        let path = self.dump_dir.join(format!("{hash:016x}_{w}x{h}.png"));
        if write_png_rgba8(&path, w, h, &rgba[..(w * h * 4) as usize]).is_ok() {
            self.dumped_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Look up an optional replacement PNG matching `<hash:016x>_<w>x<h>.png` (or `<hash:016x>.png`).
    pub fn maybe_replace(&mut self, hash: u64, w: u32, h: u32) -> Option<(u32, u32, &[u8])> {
        if !self.replace_enabled.load(Ordering::Relaxed) {
            return None;
        }
        if self.loaded.contains_key(&hash) {
            let (rw, rh, ref data) = self.loaded[&hash];
            return Some((rw, rh, data.as_slice()));
        }
        if self.missing_hashes.contains(&hash) {
            return None;
        }
        let exact = self.load_dir.join(format!("{hash:016x}_{w}x{h}.png"));
        let generic = self.load_dir.join(format!("{hash:016x}.png"));
        let path = if exact.exists() {
            exact
        } else if generic.exists() {
            generic
        } else {
            self.missing_hashes.insert(hash);
            return None;
        };
        match read_png_rgba8(&path) {
            Ok((rw, rh, data)) => {
                self.loaded.insert(hash, (rw, rh, data));
                self.replaced_count.fetch_add(1, Ordering::Relaxed);
                let (lw, lh, ref ldata) = self.loaded[&hash];
                Some((lw, lh, ldata.as_slice()))
            }
            Err(_) => {
                self.missing_hashes.insert(hash);
                None
            }
        }
    }
}

pub fn write_png_rgba8(path: &std::path::Path, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    let mut enc = png::Encoder::new(writer, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut png_w = enc.write_header()?;
    png_w.write_image_data(rgba)?;
    Ok(())
}

pub fn read_png_rgba8(path: &std::path::Path) -> std::io::Result<(u32, u32, Vec<u8>)> {
    let file = File::open(path)?;
    let mut dec = png::Decoder::new(file);
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let raw = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for p in raw.chunks_exact(3) {
                out.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for p in raw.chunks_exact(2) {
                out.extend_from_slice(&[p[0], p[0], p[0], p[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unsupported PNG color type",
            ))
        }
    };
    Ok((info.width, info.height, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_round_trip_and_texture_pack_dump_replace() {
        let dir = std::env::temp_dir().join(format!("mk7_texpack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut pack = TexturePack::new(dir.clone());
        pack.dump_enabled.store(true, Ordering::Relaxed);
        pack.replace_enabled.store(true, Ordering::Relaxed);

        let rgba = [255u8, 0, 128, 255, 0, 255, 64, 255, 10, 20, 30, 255, 200, 210, 220, 255];
        pack.maybe_dump(0xDEAD_BEEF_1234_5678, 2, 2, &rgba);
        assert_eq!(pack.dumped_count.load(Ordering::Relaxed), 1);

        // Copy dumped PNG into load/ and verify replacement succeeds.
        fs::create_dir_all(&pack.load_dir).unwrap();
        let src = pack.dump_dir.join("deadbeef12345678_2x2.png");
        let dst = pack.load_dir.join("deadbeef12345678_2x2.png");
        fs::copy(&src, &dst).unwrap();
        pack.reload();

        let (rw, rh, replaced) = pack.maybe_replace(0xDEAD_BEEF_1234_5678, 2, 2).expect("replacement should load");
        assert_eq!((rw, rh), (2, 2));
        assert_eq!(replaced, &rgba);
        assert_eq!(pack.replaced_count.load(Ordering::Relaxed), 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
