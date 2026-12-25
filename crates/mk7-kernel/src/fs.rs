//! Real `fs:USER` backend serving RomFS straight from the user's decrypted `.cia`
//! and persisting 512 KiB SaveData to a local file.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use mk7_cia::{CiaArchive, RomFs};

pub const ARCHIVE_ROMFS: u64 = 1;
pub const ARCHIVE_SAVEDATA: u64 = 2;
pub const ARCHIVE_SDMC: u64 = 3;
pub const ARCHIVE_EXTDATA: u64 = 4;
pub const ARCHIVE_SHARED_EXTDATA: u64 = 5;

#[derive(Debug, Clone)]
pub enum OpenFileKind {
    RomFs { path: String, data: Vec<u8> },
    RawRomFs { base_offset: u64, size: u64 },
    SaveData { offset: usize },
    HostFile { path: PathBuf, data: Vec<u8>, dirty: bool },
}

pub struct FsBackend {
    cia: Option<CiaArchive>,
    romfs: Option<RomFs>,
    raw_romfs_offset: u64,
    raw_romfs_size: u64,
    save_path: PathBuf,
    save_data: Vec<u8>,
    save_dirty: bool,
    open_files: BTreeMap<u32, OpenFileKind>,
    open_dirs: BTreeMap<u32, (Vec<DirEntry>, usize)>,
    next_file_id: u32,
}

#[derive(Debug, Clone)]
pub struct DirEntry {
    pub name: String,
    pub is_dir: bool,
    pub size: u64,
}

impl FsBackend {
    pub fn new_stub(save_path: PathBuf, save_size: usize) -> Self {
        let save_data = fs::read(&save_path)
            .ok()
            .filter(|b| b.len() == save_size)
            .unwrap_or_else(|| vec![0u8; save_size]);
        Self {
            cia: None,
            romfs: None,
            raw_romfs_offset: 0,
            raw_romfs_size: 0,
            save_path,
            save_data,
            save_dirty: false,
            open_files: BTreeMap::new(),
            open_dirs: BTreeMap::new(),
            next_file_id: 1,
        }
    }

    pub fn open_cia<P: AsRef<Path>>(cia_path: P, save_path: PathBuf) -> mk7_cia::Result<Self> {
        let mut cia = CiaArchive::open(cia_path)?;
        let ncch = cia.game_ncch().clone();
        // 3DS `fs:USER` exposes RomFS Level 3 directly (past the 0x1000-byte IVFC header).
        let raw_romfs_offset = ncch.offset + ncch.romfs_offset + 0x1000;
        let raw_romfs_size = ncch.romfs_size.saturating_sub(0x1000);
        let save_size = (cia.game_exheader().save_data_size as usize).max(0x80000);
        let romfs = cia.open_romfs()?;
        let save_data = fs::read(&save_path)
            .ok()
            .filter(|b| b.len() == save_size)
            .unwrap_or_else(|| vec![0u8; save_size]);
        Ok(Self {
            cia: Some(cia),
            romfs: Some(romfs),
            raw_romfs_offset,
            raw_romfs_size,
            save_path,
            save_data,
            save_dirty: false,
            open_files: BTreeMap::new(),
            open_dirs: BTreeMap::new(),
            next_file_id: 1,
        })
    }

    pub fn romfs_file_count(&self) -> usize {
        self.romfs.as_ref().map(|r| r.files().len()).unwrap_or(0)
    }

    pub fn save_size(&self) -> usize {
        self.save_data.len()
    }

    pub fn open_archive_by_id(&self, archive_id: u32) -> u64 {
        match archive_id {
            0x0000_0003 => ARCHIVE_ROMFS,
            0x0000_0004 => ARCHIVE_SAVEDATA,
            0x0000_0006 => ARCHIVE_EXTDATA,
            0x0000_0007 => ARCHIVE_SHARED_EXTDATA,
            _ => ARCHIVE_SDMC,
        }
    }

    fn archive_root(&self, archive_handle: u64) -> Option<PathBuf> {
        let base = self.save_path.parent().unwrap_or_else(|| Path::new("."));
        match archive_handle {
            ARCHIVE_SAVEDATA => Some(base.join("savedata")),
            ARCHIVE_EXTDATA => Some(base.join("extdata")),
            ARCHIVE_SHARED_EXTDATA => Some(base.join("shared_extdata")),
            ARCHIVE_SDMC => Some(base.join("sdmc")),
            _ => None,
        }
    }

    fn sanitize_rel_path(raw: &str) -> Option<PathBuf> {
        let mut out = PathBuf::new();
        for part in raw.split(['/', '\\']) {
            if part.is_empty() || part == "." {
                continue;
            }
            if part == ".." {
                return None;
            }
            out.push(part);
        }
        if out.as_os_str().is_empty() {
            None
        } else {
            Some(out)
        }
    }

    /// Open a per-path file inside a virtual archive (`SaveData`, `ExtData`, `SharedExtData`, `SDMC`).
    /// Returns `None` if the file does not exist and `FS_OPEN_CREATE` (bit 2) is not set.
    pub fn open_archive_file(&mut self, archive_handle: u64, rel_path: &str, flags: u32) -> Option<u32> {
        let root = self.archive_root(archive_handle)?;
        let rel = Self::sanitize_rel_path(rel_path)?;
        let full = root.join(rel);
        let create = (flags & 0x4) != 0;
        let existed = full.exists();
        let data = match fs::read(&full) {
            Ok(b) => b,
            Err(_) if create => {
                if let Some(p) = full.parent() {
                    let _ = fs::create_dir_all(p);
                }
                Vec::new()
            }
            Err(_) => return None,
        };
        let id = self.next_file_id;
        self.next_file_id += 1;
        self.open_files.insert(
            id,
            OpenFileKind::HostFile {
                path: full,
                data,
                dirty: create && !existed,
            },
        );
        Some(id)
    }

    pub fn format_savedata(&mut self) {
        if let Some(root) = self.archive_root(ARCHIVE_SAVEDATA) {
            let _ = fs::remove_dir_all(&root);
            let _ = fs::create_dir_all(&root);
        }
        self.save_data.fill(0);
        self.save_dirty = true;
    }

    /// Generate a minimal, copyright-free default `CFL_DB.dat` Mii database containing
    /// one blank `"Player"` Mii so MK7 proceeds past the Mii Maker check on Linux.
    pub fn ensure_default_mii_db(&self) {
        let Some(root) = self.archive_root(ARCHIVE_SHARED_EXTDATA) else {
            return;
        };
        let path = root.join("CFL_DB.dat");
        if !path.exists() {
            let _ = fs::create_dir_all(&root);
            let mut db = vec![0u8; 0x4BD20];
            // CFOG header
            db[0x0..0x4].copy_from_slice(b"CFOG");
            db[0x4..0x8].copy_from_slice(&0x0000_0100u32.to_le_bytes());
            // Slot 0: minimal valid 0x5C-byte Mii StoreData ("Player")
            let s = 0x8usize;
            db[s] = 0x03; // version = 3 (3DS)
            db[s + 0x03] = 0x30; // origin=3DS
            db[s + 0x0C] = 0x90;
            db[s + 0x0D] = 0x01;
            db[s + 0x0E] = 0x02;
            db[s + 0x0F] = 0x03;
            for (i, ch) in "Player".encode_utf16().enumerate() {
                db[s + 0x1A + i * 2..s + 0x1C + i * 2].copy_from_slice(&ch.to_le_bytes());
            }
            db[s + 0x2E] = 0x40; // height
            db[s + 0x2F] = 0x40; // build
            // CFHE header
            db[0x23F8..0x23FC].copy_from_slice(b"CFHE");
            // CRC-16/XMODEM over 0x0000..0xC81E stored big-endian at 0xC81E
            let crc = crc16_xmodem(&db[..0xC81E]);
            db[0xC81E..0xC820].copy_from_slice(&crc.to_be_bytes());
            // CFRA header
            db[0xC820..0xC824].copy_from_slice(b"CFRA");
            let _ = fs::write(path, db);
        }
        let ublg = root.join("ublg.lst");
        if !ublg.exists() {
            let _ = fs::create_dir_all(&root);
            let _ = fs::write(ublg, vec![0u8; 0x1000]);
        }
    }

    pub fn create_archive_dir(&mut self, archive_handle: u64, rel_path: &str) -> bool {
        let Some(root) = self.archive_root(archive_handle) else {
            return false;
        };
        let Some(rel) = Self::sanitize_rel_path(rel_path) else {
            return fs::create_dir_all(&root).is_ok();
        };
        fs::create_dir_all(root.join(rel)).is_ok()
    }

    pub fn create_archive_file(&mut self, archive_handle: u64, rel_path: &str, size: usize) -> bool {
        let Some(root) = self.archive_root(archive_handle) else {
            return false;
        };
        let Some(rel) = Self::sanitize_rel_path(rel_path) else {
            return false;
        };
        let full = root.join(rel);
        if let Some(p) = full.parent() {
            let _ = fs::create_dir_all(p);
        }
        fs::write(&full, vec![0u8; size.min(8 * 1024 * 1024)]).is_ok()
    }

    pub fn open_dir(&mut self, archive_handle: u64, rel_path: &str) -> Option<u32> {
        let root = self.archive_root(archive_handle)?;
        let sanitized = Self::sanitize_rel_path(rel_path);
        let is_root = sanitized.is_none();
        let target = match sanitized {
            Some(rel) => root.join(rel),
            None => root,
        };
        if archive_handle == ARCHIVE_SAVEDATA && is_root {
            let _ = fs::create_dir_all(&target);
        }
        let rd = fs::read_dir(&target).ok()?;
        let mut entries = Vec::new();
        for ent in rd.flatten() {
            let meta = ent.metadata().ok()?;
            entries.push(DirEntry {
                name: ent.file_name().to_string_lossy().to_string(),
                is_dir: meta.is_dir(),
                size: if meta.is_file() { meta.len() } else { 0 },
            });
        }
        let id = self.next_file_id;
        self.next_file_id += 1;
        self.open_dirs.insert(id, (entries, 0));
        Some(id)
    }

    pub fn read_dir(&mut self, dir_id: u32, max_entries: usize) -> Vec<DirEntry> {
        let Some((entries, cursor)) = self.open_dirs.get_mut(&dir_id) else {
            return Vec::new();
        };
        let start = *cursor;
        let end = (start + max_entries).min(entries.len());
        *cursor = end;
        entries[start..end].to_vec()
    }

    pub fn close_dir(&mut self, dir_id: u32) {
        self.open_dirs.remove(&dir_id);
    }

    pub fn open_romfs_file(&mut self, path: &str) -> Option<u32> {
        let norm = if path.starts_with('/') {
            path.to_string()
        } else {
            format!("/{path}")
        };
        let entry = self.romfs.as_ref()?.find(&norm)?.clone();
        let data = self.cia.as_mut()?.read_romfs_file(&entry).ok()?;
        let id = self.next_file_id;
        self.next_file_id += 1;
        self.open_files
            .insert(id, OpenFileKind::RomFs { path: norm, data });
        Some(id)
    }

    pub fn open_raw_romfs(&mut self) -> u32 {
        let id = self.next_file_id;
        self.next_file_id += 1;
        self.open_files.insert(
            id,
            OpenFileKind::RawRomFs {
                base_offset: self.raw_romfs_offset,
                size: self.raw_romfs_size,
            },
        );
        id
    }

    pub fn open_save_file(&mut self) -> u32 {
        let id = self.next_file_id;
        self.next_file_id += 1;
        self.open_files
            .insert(id, OpenFileKind::SaveData { offset: 0 });
        id
    }

    pub fn read_file_into(&mut self, file_id: u32, offset: u64, dst: &mut [u8]) -> usize {
        let start = offset as usize;
        match self.open_files.get(&file_id).cloned() {
            Some(OpenFileKind::RomFs { data, .. }) => {
                if start >= data.len() {
                    return 0;
                }
                let n = dst.len().min(data.len() - start);
                dst[..n].copy_from_slice(&data[start..start + n]);
                n
            }
            Some(OpenFileKind::RawRomFs { base_offset, size }) => {
                if offset >= size {
                    return 0;
                }
                let n = dst.len().min((size - offset) as usize);
                if let Some(cia) = self.cia.as_mut() {
                    let entry = mk7_cia::RomFsFile {
                        path: String::new(),
                        physical_offset: base_offset + offset,
                        size: n as u64,
                    };
                    if let Ok(bytes) = cia.read_romfs_file(&entry) {
                        dst[..bytes.len()].copy_from_slice(&bytes);
                        return bytes.len();
                    }
                }
                0
            }
            Some(OpenFileKind::SaveData { .. }) => {
                if start >= self.save_data.len() {
                    return 0;
                }
                let n = dst.len().min(self.save_data.len() - start);
                dst[..n].copy_from_slice(&self.save_data[start..start + n]);
                n
            }
            Some(OpenFileKind::HostFile { data, .. }) => {
                if start >= data.len() {
                    return 0;
                }
                let n = dst.len().min(data.len() - start);
                dst[..n].copy_from_slice(&data[start..start + n]);
                n
            }
            None => 0,
        }
    }

    pub fn read_file(&self, file_id: u32, offset: u64, len: usize) -> Option<&[u8]> {
        let start = offset as usize;
        match self.open_files.get(&file_id)? {
            OpenFileKind::RomFs { data, .. } => {
                if start >= data.len() {
                    return Some(&[]);
                }
                Some(&data[start..data.len().min(start + len)])
            }
            OpenFileKind::RawRomFs { .. } => None,
            OpenFileKind::SaveData { .. } => {
                if start >= self.save_data.len() {
                    return Some(&[]);
                }
                Some(&self.save_data[start..self.save_data.len().min(start + len)])
            }
            OpenFileKind::HostFile { data, .. } => {
                if start >= data.len() {
                    return Some(&[]);
                }
                Some(&data[start..data.len().min(start + len)])
            }
        }
    }

    pub fn write_file(&mut self, file_id: u32, offset: u64, bytes: &[u8]) -> Option<usize> {
        let start = offset as usize;
        match self.open_files.get_mut(&file_id)? {
            OpenFileKind::RomFs { .. } | OpenFileKind::RawRomFs { .. } => Some(0),
            OpenFileKind::SaveData { .. } => {
                if start >= self.save_data.len() {
                    return Some(0);
                }
                let n = bytes.len().min(self.save_data.len() - start);
                self.save_data[start..start + n].copy_from_slice(&bytes[..n]);
                self.save_dirty = true;
                Some(n)
            }
            OpenFileKind::HostFile { data, dirty, .. } => {
                let end = start.saturating_add(bytes.len()).min(8 * 1024 * 1024);
                if end > data.len() {
                    data.resize(end, 0);
                }
                let n = end.saturating_sub(start);
                if n > 0 {
                    data[start..start + n].copy_from_slice(&bytes[..n]);
                    *dirty = true;
                }
                Some(n)
            }
        }
    }

    pub fn file_size(&self, file_id: u32) -> Option<u64> {
        match self.open_files.get(&file_id)? {
            OpenFileKind::RomFs { data, .. } => Some(data.len() as u64),
            OpenFileKind::RawRomFs { size, .. } => Some(*size),
            OpenFileKind::SaveData { .. } => Some(self.save_data.len() as u64),
            OpenFileKind::HostFile { data, .. } => Some(data.len() as u64),
        }
    }

    pub fn close_file(&mut self, file_id: u32) {
        if let Some(OpenFileKind::HostFile { path, data, dirty }) = self.open_files.remove(&file_id) {
            if dirty {
                if let Some(parent) = path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let _ = fs::write(&path, &data);
            }
        }
        let _ = self.flush_save();
    }

    pub fn flush_save(&mut self) -> std::io::Result<()> {
        for f in self.open_files.values_mut() {
            if let OpenFileKind::HostFile { path, data, dirty } = f {
                if *dirty {
                    if let Some(parent) = path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    fs::write(&*path, &*data)?;
                    *dirty = false;
                }
            }
        }
        if !self.save_dirty {
            return Ok(());
        }
        if let Some(parent) = self.save_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&self.save_path, &self.save_data)?;
        self.save_dirty = false;
        Ok(())
    }
}

impl Drop for FsBackend {
    fn drop(&mut self) {
        let _ = self.flush_save();
    }
}

fn crc16_xmodem(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hostfile_fsdir_and_default_mii_db() {
        let tmp = std::env::temp_dir().join(format!("mk7_fs_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let save_path = tmp.join("test.sav");
        let mut backend = FsBackend::new_stub(save_path, 0x80000);

        assert!(backend.create_archive_dir(ARCHIVE_SAVEDATA, "/replay"));
        assert!(backend.create_archive_file(ARCHIVE_SAVEDATA, "/system0.dat", 16));
        let fid = backend.open_archive_file(ARCHIVE_SAVEDATA, "/system0.dat", 0x3).unwrap();
        assert_eq!(backend.write_file(fid, 0, b"SSDC"), Some(4));
        backend.close_file(fid);

        let did = backend.open_dir(ARCHIVE_SAVEDATA, "/").unwrap();
        let ents = backend.read_dir(did, 16);
        backend.close_dir(did);
        assert!(ents.iter().any(|e| e.name == "replay" && e.is_dir));
        assert!(ents.iter().any(|e| e.name == "system0.dat" && !e.is_dir && e.size == 16));

        backend.ensure_default_mii_db();
        let db = fs::read(tmp.join("shared_extdata/CFL_DB.dat")).unwrap();
        assert_eq!(db.len(), 0x4BD20);
        assert_eq!(&db[0..4], b"CFOG");
        let expected_crc = crc16_xmodem(&db[..0xC81E]);
        assert_eq!(u16::from_be_bytes([db[0xC81E], db[0xC81F]]), expected_crc);

        let _ = fs::remove_dir_all(&tmp);
    }
}
