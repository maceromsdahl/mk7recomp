use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::romfs::{RomFs, RomFsFile};
use crate::{CiaError, Result};

const MEDIA_UNIT: u64 = 0x200;

fn align64(v: u64) -> u64 {
    (v + 63) & !63
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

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

fn read_u16_be(b: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([b[off], b[off + 1]])
}

fn read_u32_be(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u64_be(b: &[u8], off: usize) -> u64 {
    u64::from_be_bytes([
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

fn trim_nul_ascii(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

#[derive(Debug, Clone)]
pub struct CiaHeader {
    pub header_size: u32,
    pub cia_type: u16,
    pub cia_version: u16,
    pub cert_size: u32,
    pub ticket_size: u32,
    pub tmd_size: u32,
    pub meta_size: u32,
    pub content_size: u64,
    pub content_offset: u64,
    pub tmd_offset: u64,
}

#[derive(Debug, Clone)]
pub struct ContentChunk {
    pub id: u32,
    pub index: u16,
    pub content_type: u16,
    pub size: u64,
    pub offset: u64,
    pub encrypted: bool,
}

#[derive(Debug, Clone)]
pub struct NcchHeader {
    pub offset: u64,
    pub size: u64,
    pub partition_id: u64,
    pub program_id: u64,
    pub product_code: String,
    pub exhdr_size: u32,
    pub no_crypto: bool,
    pub fixed_key: bool,
    pub seed_crypto: bool,
    pub exefs_offset: u64,
    pub exefs_size: u64,
    pub romfs_offset: u64,
    pub romfs_size: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct SectionInfo {
    pub addr: u32,
    pub pages: u32,
    pub size: u32,
}

#[derive(Debug, Clone)]
pub struct ExHeader {
    pub app_title: String,
    pub code_compressed: bool,
    pub text: SectionInfo,
    pub stack_size: u32,
    pub ro: SectionInfo,
    pub data: SectionInfo,
    pub bss_size: u32,
    pub save_data_size: u64,
    pub services: Vec<String>,
    pub allowed_svcs: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct ExeFsEntry {
    pub name: String,
    pub offset: u64,
    pub size: u64,
}

pub struct CiaArchive {
    file: File,
    file_size: u64,
    pub header: CiaHeader,
    title_id: u64,
    title_version: u16,
    contents: Vec<ContentChunk>,
    game_ncch: NcchHeader,
    game_exheader: ExHeader,
    exefs_files: Vec<ExeFsEntry>,
}

impl CiaArchive {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path)?;
        let file_size = file.metadata()?.len();
        if file_size < 0x20 {
            return Err(CiaError::InvalidFormat("CIA"));
        }

        let mut hdr_buf = [0u8; 0x20];
        file.read_exact(&mut hdr_buf)?;
        let header_size = read_u32_le(&hdr_buf, 0x00);
        if header_size != 0x2020 {
            return Err(CiaError::InvalidFormat("CIA"));
        }
        let cia_type = read_u16_le(&hdr_buf, 0x04);
        let cia_version = read_u16_le(&hdr_buf, 0x06);
        let cert_size = read_u32_le(&hdr_buf, 0x08);
        let ticket_size = read_u32_le(&hdr_buf, 0x0C);
        let tmd_size = read_u32_le(&hdr_buf, 0x10);
        let meta_size = read_u32_le(&hdr_buf, 0x14);
        let content_size = read_u64_le(&hdr_buf, 0x18);

        let cert_off = align64(header_size as u64);
        let tik_off = cert_off + align64(cert_size as u64);
        let tmd_offset = tik_off + align64(ticket_size as u64);
        let content_offset = tmd_offset + align64(tmd_size as u64);

        let header = CiaHeader {
            header_size,
            cia_type,
            cia_version,
            cert_size,
            ticket_size,
            tmd_size,
            meta_size,
            content_size,
            content_offset,
            tmd_offset,
        };

        // Parse TMD
        let mut tmd = vec![0u8; tmd_size as usize];
        Self::read_at(&mut file, file_size, tmd_offset, &mut tmd)?;
        if tmd.len() < 4 {
            return Err(CiaError::InvalidFormat("TMD"));
        }
        let sig_type = read_u32_be(&tmd, 0);
        let tmd_hdr = match sig_type {
            0x010000 | 0x010003 => 0x240,
            0x010001 | 0x010004 => 0x140,
            0x010002 | 0x010005 => 0x80,
            _ => return Err(CiaError::InvalidFormat("TMD signature")),
        };
        if tmd.len() < tmd_hdr + 0xC4 + 64 * 0x24 {
            return Err(CiaError::InvalidFormat("TMD body"));
        }
        let title_id = read_u64_be(&tmd, tmd_hdr + 0x4C);
        let title_version = read_u16_be(&tmd, tmd_hdr + 0x9C);
        let content_count = read_u16_be(&tmd, tmd_hdr + 0x9E) as usize;

        let chunk_base = tmd_hdr + 0xC4 + 64 * 0x24;
        if tmd.len() < chunk_base + content_count * 0x30 {
            return Err(CiaError::InvalidFormat("TMD chunk records"));
        }

        let mut contents = Vec::with_capacity(content_count);
        let mut cur_off = content_offset;
        for i in 0..content_count {
            let off = chunk_base + i * 0x30;
            let id = read_u32_be(&tmd, off);
            let index = read_u16_be(&tmd, off + 4);
            let content_type = read_u16_be(&tmd, off + 6);
            let size = read_u64_be(&tmd, off + 8);
            let encrypted = (content_type & 1) != 0;
            contents.push(ContentChunk {
                id,
                index,
                content_type,
                size,
                offset: cur_off,
                encrypted,
            });
            cur_off = align64(cur_off + size);
        }

        let game_chunk = contents
            .iter()
            .find(|c| c.index == 0)
            .ok_or(CiaError::InvalidFormat("CIA missing content index 0"))?;
        if game_chunk.encrypted {
            return Err(CiaError::EncryptedUnsupported(format!(
                "CIA content 0 (id 0x{:08x}) has encrypted flag set",
                game_chunk.id
            )));
        }

        let mut ncch_buf = [0u8; 0x200];
        Self::read_at(&mut file, file_size, game_chunk.offset, &mut ncch_buf)?;
        if &ncch_buf[0x100..0x104] != b"NCCH" {
            return Err(CiaError::InvalidFormat("NCCH"));
        }
        let flags = &ncch_buf[0x188..0x190];
        let fixed_key = (flags[7] & 0x01) != 0;
        let no_crypto = (flags[7] & 0x04) != 0;
        let seed_crypto = (flags[7] & 0x20) != 0;
        if !no_crypto {
            return Err(CiaError::EncryptedUnsupported(format!(
                "NCCH flags={:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x} (NoCrypto not set)",
                flags[0], flags[1], flags[2], flags[3], flags[4], flags[5], flags[6], flags[7]
            )));
        }

        let game_ncch = NcchHeader {
            offset: game_chunk.offset,
            size: read_u32_le(&ncch_buf, 0x104) as u64 * MEDIA_UNIT,
            partition_id: read_u64_le(&ncch_buf, 0x108),
            program_id: read_u64_le(&ncch_buf, 0x118),
            product_code: trim_nul_ascii(&ncch_buf[0x150..0x160]),
            exhdr_size: read_u32_le(&ncch_buf, 0x180),
            no_crypto,
            fixed_key,
            seed_crypto,
            exefs_offset: read_u32_le(&ncch_buf, 0x1A0) as u64 * MEDIA_UNIT,
            exefs_size: read_u32_le(&ncch_buf, 0x1A4) as u64 * MEDIA_UNIT,
            romfs_offset: read_u32_le(&ncch_buf, 0x1B0) as u64 * MEDIA_UNIT,
            romfs_size: read_u32_le(&ncch_buf, 0x1B4) as u64 * MEDIA_UNIT,
        };

        if game_ncch.exhdr_size < 0x400 {
            return Err(CiaError::InvalidFormat("ExHeader size"));
        }
        let mut exhdr_buf = [0u8; 0x400];
        Self::read_at(&mut file, file_size, game_ncch.offset + 0x200, &mut exhdr_buf)?;
        let game_exheader = Self::parse_exheader(&exhdr_buf);

        // Parse ExeFS table
        let mut exefs_hdr = [0u8; 0x200];
        Self::read_at(
            &mut file,
            file_size,
            game_ncch.offset + game_ncch.exefs_offset,
            &mut exefs_hdr,
        )?;
        let mut exefs_files = Vec::new();
        for i in 0..10 {
            let entry = &exefs_hdr[i * 16..(i + 1) * 16];
            let name = trim_nul_ascii(&entry[0..8]);
            if name.is_empty() {
                continue;
            }
            let rel_off = read_u32_le(entry, 8) as u64;
            let size = read_u32_le(entry, 12) as u64;
            exefs_files.push(ExeFsEntry {
                name,
                offset: game_ncch.offset + game_ncch.exefs_offset + 0x200 + rel_off,
                size,
            });
        }

        Ok(Self {
            file,
            file_size,
            header,
            title_id,
            title_version,
            contents,
            game_ncch,
            game_exheader,
            exefs_files,
        })
    }

    fn parse_exheader(b: &[u8; 0x400]) -> ExHeader {
        let app_title = trim_nul_ascii(&b[0..8]);
        let code_compressed = (b[0x0D] & 1) != 0;
        let text = SectionInfo {
            addr: read_u32_le(b, 0x10),
            pages: read_u32_le(b, 0x14),
            size: read_u32_le(b, 0x18),
        };
        let stack_size = read_u32_le(b, 0x1C);
        let ro = SectionInfo {
            addr: read_u32_le(b, 0x20),
            pages: read_u32_le(b, 0x24),
            size: read_u32_le(b, 0x28),
        };
        let data = SectionInfo {
            addr: read_u32_le(b, 0x30),
            pages: read_u32_le(b, 0x34),
            size: read_u32_le(b, 0x38),
        };
        let bss_size = read_u32_le(b, 0x3C);
        let save_data_size = read_u64_le(b, 0x1C0);

        let aci = &b[0x200..0x400];
        let mut services = Vec::new();
        for i in 0..32 {
            let s = trim_nul_ascii(&aci[0x50 + i * 8..0x50 + (i + 1) * 8]);
            if !s.is_empty() {
                services.push(s);
            }
        }
        let mut allowed_svcs = Vec::new();
        for i in 0..28 {
            let cap = read_u32_le(aci, 0x170 + i * 4);
            if (cap >> 27) == 0x1E {
                let group = ((cap >> 24) & 0x7) as u8;
                for bit in 0..24u8 {
                    if (cap & (1 << bit)) != 0 {
                        allowed_svcs.push(group * 24 + bit);
                    }
                }
            }
        }
        allowed_svcs.sort_unstable();

        ExHeader {
            app_title,
            code_compressed,
            text,
            stack_size,
            ro,
            data,
            bss_size,
            save_data_size,
            services,
            allowed_svcs,
        }
    }

    fn read_at(file: &mut File, file_size: u64, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset.checked_add(buf.len() as u64).ok_or(CiaError::OutOfBounds {
            offset,
            len: buf.len(),
        })?;
        if end > file_size {
            return Err(CiaError::OutOfBounds {
                offset,
                len: buf.len(),
            });
        }
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)?;
        Ok(())
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    pub fn title_id(&self) -> u64 {
        self.title_id
    }

    pub fn title_version(&self) -> u16 {
        self.title_version
    }

    pub fn contents(&self) -> &[ContentChunk] {
        &self.contents
    }

    pub fn game_ncch(&self) -> &NcchHeader {
        &self.game_ncch
    }

    pub fn game_exheader(&self) -> &ExHeader {
        &self.game_exheader
    }

    pub fn exefs_files(&self) -> &[ExeFsEntry] {
        &self.exefs_files
    }

    pub fn read_exefs_file(&mut self, name: &'static str) -> Result<Vec<u8>> {
        let entry = self
            .exefs_files
            .iter()
            .find(|e| e.name == name)
            .ok_or(CiaError::MissingExeFsFile(name))?
            .clone();
        let mut buf = vec![0u8; entry.size as usize];
        Self::read_at(&mut self.file, self.file_size, entry.offset, &mut buf)?;
        Ok(buf)
    }

    pub fn open_romfs(&mut self) -> Result<RomFs> {
        let romfs_off = self.game_ncch.offset + self.game_ncch.romfs_offset;
        RomFs::parse(&mut self.file, self.file_size, romfs_off, self.game_ncch.romfs_size)
    }

    pub fn read_romfs_file(&mut self, entry: &RomFsFile) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; entry.size as usize];
        Self::read_at(&mut self.file, self.file_size, entry.physical_offset, &mut buf)?;
        Ok(buf)
    }
}
