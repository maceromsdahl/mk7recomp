use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::{CiaError, Result};

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[derive(Debug, Clone)]
pub struct RomFsFile {
    pub path: String,
    pub physical_offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone)]
pub struct RomFs {
    dir_count: usize,
    files: Vec<RomFsFile>,
}

impl RomFs {
    pub fn parse(file: &mut File, file_size: u64, romfs_offset: u64, romfs_size: u64) -> Result<Self> {
        if romfs_size < 0x60 || romfs_offset + romfs_size > file_size {
            return Err(CiaError::InvalidFormat("RomFS bounds"));
        }

        let mut ivfc = [0u8; 0x60];
        file.seek(SeekFrom::Start(romfs_offset))?;
        file.read_exact(&mut ivfc)?;
        if &ivfc[0..4] != b"IVFC" {
            return Err(CiaError::InvalidFormat("IVFC"));
        }

        let master_hash_sz = read_u32_le(&ivfc, 0x08) as u64;
        let l3_blksz_log2 = read_u32_le(&ivfc, 0x4C);
        let l3_blk = 1u64.checked_shl(l3_blksz_log2).unwrap_or(0x1000);
        let aligned_body = ((0x60 + master_hash_sz) + (l3_blk - 1)) & !(l3_blk - 1);

        let mut l3_off = aligned_body;
        let mut rhdr = [0u8; 0x28];
        file.seek(SeekFrom::Start(romfs_offset + l3_off))?;
        file.read_exact(&mut rhdr)?;
        if read_u32_le(&rhdr, 0) != 0x28 {
            l3_off = 0x1000;
            file.seek(SeekFrom::Start(romfs_offset + l3_off))?;
            file.read_exact(&mut rhdr)?;
            if read_u32_le(&rhdr, 0) != 0x28 {
                return Err(CiaError::InvalidFormat("RomFS Level 3 header"));
            }
        }

        let dir_meta_off = read_u32_le(&rhdr, 0x0C) as u64;
        let dir_meta_sz = read_u32_le(&rhdr, 0x10) as usize;
        let file_meta_off = read_u32_le(&rhdr, 0x1C) as u64;
        let file_meta_sz = read_u32_le(&rhdr, 0x20) as usize;
        let data_off = read_u32_le(&rhdr, 0x24) as u64;

        let mut dmeta = vec![0u8; dir_meta_sz];
        file.seek(SeekFrom::Start(romfs_offset + l3_off + dir_meta_off))?;
        file.read_exact(&mut dmeta)?;

        let mut fmeta = vec![0u8; file_meta_sz];
        file.seek(SeekFrom::Start(romfs_offset + l3_off + file_meta_off))?;
        file.read_exact(&mut fmeta)?;

        let data_base = romfs_offset + l3_off + data_off;
        let mut dir_count = 0usize;
        let mut files = Vec::new();
        Self::walk_dir(&dmeta, &fmeta, data_base, 0, "", &mut dir_count, &mut files)?;

        Ok(Self { dir_count, files })
    }

    fn decode_utf16le(bytes: &[u8]) -> String {
        let mut u16s = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            u16s.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        String::from_utf16_lossy(&u16s)
    }

    fn walk_dir(
        dmeta: &[u8],
        fmeta: &[u8],
        data_base: u64,
        doff: usize,
        prefix: &str,
        dir_count: &mut usize,
        files: &mut Vec<RomFsFile>,
    ) -> Result<()> {
        if doff + 24 > dmeta.len() {
            return Err(CiaError::InvalidFormat("RomFS dir metadata"));
        }
        let child_dir = read_u32_le(dmeta, doff + 8);
        let child_file = read_u32_le(dmeta, doff + 12);
        let name_len = read_u32_le(dmeta, doff + 20) as usize;
        if doff + 24 + name_len > dmeta.len() {
            return Err(CiaError::InvalidFormat("RomFS dir name"));
        }
        let name = Self::decode_utf16le(&dmeta[doff + 24..doff + 24 + name_len]);
        let full = if name.is_empty() {
            String::new()
        } else {
            format!("{prefix}/{name}")
        };
        *dir_count += 1;

        let mut fo = child_file;
        while fo != u32::MAX {
            let fidx = fo as usize;
            if fidx + 32 > fmeta.len() {
                return Err(CiaError::InvalidFormat("RomFS file metadata"));
            }
            let sibling = read_u32_le(fmeta, fidx + 4);
            let fdata_off = read_u64_le(fmeta, fidx + 8);
            let fdata_sz = read_u64_le(fmeta, fidx + 16);
            let fname_len = read_u32_le(fmeta, fidx + 28) as usize;
            if fidx + 32 + fname_len > fmeta.len() {
                return Err(CiaError::InvalidFormat("RomFS file name"));
            }
            let fname = Self::decode_utf16le(&fmeta[fidx + 32..fidx + 32 + fname_len]);
            files.push(RomFsFile {
                path: format!("{full}/{fname}"),
                physical_offset: data_base + fdata_off,
                size: fdata_sz,
            });
            fo = sibling;
        }

        let mut co = child_dir;
        while co != u32::MAX {
            let cidx = co as usize;
            if cidx + 8 > dmeta.len() {
                return Err(CiaError::InvalidFormat("RomFS child dir pointer"));
            }
            let sibling = read_u32_le(dmeta, cidx + 4);
            Self::walk_dir(dmeta, fmeta, data_base, cidx, &full, dir_count, files)?;
            co = sibling;
        }

        Ok(())
    }

    pub fn dir_count(&self) -> usize {
        self.dir_count
    }

    pub fn files(&self) -> &[RomFsFile] {
        &self.files
    }

    pub fn find(&self, path: &str) -> Option<&RomFsFile> {
        self.files.iter().find(|f| f.path == path)
    }
}
