use std::fmt;
use std::io;
use std::path::Path;

use sha2::{Digest, Sha256};
use thiserror::Error;

pub mod archive;
pub mod blz;
pub mod cia;
pub mod romfs;

pub use archive::{parse_sarc, scan_dvlb_headers, yaz0_decompress, DvlbInfo, SarcEntry};
pub use blz::blz_decompress;
pub use cia::{
    CiaArchive, CiaHeader, ContentChunk, ExeFsEntry, ExHeader, NcchHeader, SectionInfo,
};
pub use romfs::{RomFs, RomFsFile};

#[derive(Debug, Error)]
pub enum CiaError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid {0} magic or header")]
    InvalidFormat(&'static str),
    #[error("encrypted content is unsupported (bring an already-decrypted .cia): {0}")]
    EncryptedUnsupported(String),
    #[error("truncated or out-of-bounds read at offset 0x{offset:x} (len {len})")]
    OutOfBounds { offset: u64, len: usize },
    #[error("BLZ decompression error: {0}")]
    Blz(String),
    #[error("Yaz0 decompression error: {0}")]
    Yaz0(String),
    #[error("missing ExeFS file: {0}")]
    MissingExeFsFile(&'static str),
}

pub type Result<T> = std::result::Result<T, CiaError>;

/// Known verified build profile for copyright-free metadata matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildProfile {
    pub id: &'static str,
    pub product_code: &'static str,
    pub title_id: u64,
    pub title_version: u16,
    pub code_sha256: &'static str,
}

pub const KNOWN_PROFILES: &[BuildProfile] = &[BuildProfile {
    id: "amke_2112",
    product_code: "CTR-P-AMKE",
    title_id: 0x0004_0000_0003_0800,
    title_version: 2112,
    code_sha256: "5524740f9552f518085eec0cdc163d8666d6bfe5a4f3ca3674f195103eaeede7",
}];

pub fn match_profile(code_sha256: &str) -> Option<&'static BuildProfile> {
    KNOWN_PROFILES
        .iter()
        .find(|p| p.code_sha256.eq_ignore_ascii_case(code_sha256))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Summary report produced by inspecting a decrypted `.cia` archive.
#[derive(Debug, Clone)]
pub struct InspectionReport {
    pub path: String,
    pub file_size: u64,
    pub title_id: u64,
    pub title_version: u16,
    pub product_code: String,
    pub content_count: usize,
    pub code_compressed_len: usize,
    pub code_decompressed_len: usize,
    pub code_sha256: String,
    pub matched_profile: Option<&'static str>,
    pub text: SectionInfo,
    pub ro: SectionInfo,
    pub data: SectionInfo,
    pub bss_size: u32,
    pub stack_size: u32,
    pub save_data_size: u64,
    pub services: Vec<String>,
    pub allowed_svcs: Vec<u8>,
    pub exefs_files: Vec<ExeFsEntry>,
    pub romfs_dir_count: usize,
    pub romfs_file_count: usize,
    pub cro_files: Vec<String>,
    pub patch_files: Vec<String>,
    pub bcstm_count: usize,
    pub bcgrp_count: usize,
    pub moflex_files: Vec<String>,
    pub code_dvlbs: Vec<DvlbInfo>,
    pub common_szs_dvlbs: Vec<DvlbInfo>,
}

impl InspectionReport {
    pub fn total_dvlb_count(&self) -> usize {
        self.code_dvlbs.len() + self.common_szs_dvlbs.len()
    }

    pub fn total_dvle_count(&self) -> usize {
        self.code_dvlbs
            .iter()
            .chain(self.common_szs_dvlbs.iter())
            .map(|d| d.dvle_count as usize)
            .sum()
    }
}

impl fmt::Display for InspectionReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "CIA: {} ({} bytes)", self.path, self.file_size)?;
        writeln!(
            f,
            "Title: {} (ID 0x{:016x}, v{}) | Contents: {}",
            self.product_code, self.title_id, self.title_version, self.content_count
        )?;
        writeln!(
            f,
            ".code: {} -> {} bytes | SHA-256: {}",
            self.code_compressed_len, self.code_decompressed_len, self.code_sha256
        )?;
        writeln!(
            f,
            "Profile: {}",
            self.matched_profile.unwrap_or("unknown (unsupported build)")
        )?;
        writeln!(
            f,
            "Sections: .text=0x{:08x}(0x{:x}) .ro=0x{:08x}(0x{:x}) .data=0x{:08x}(0x{:x}) .bss=0x{:x}",
            self.text.addr,
            self.text.size,
            self.ro.addr,
            self.ro.size,
            self.data.addr,
            self.data.size,
            self.bss_size
        )?;
        writeln!(
            f,
            "Stack: 0x{:x} | SaveData: 0x{:x} ({} KiB)",
            self.stack_size,
            self.save_data_size,
            self.save_data_size / 1024
        )?;
        writeln!(
            f,
            "Services ({}): {}",
            self.services.len(),
            self.services.join(", ")
        )?;
        let svc_strs: Vec<String> = self
            .allowed_svcs
            .iter()
            .map(|s| format!("0x{s:02x}"))
            .collect();
        writeln!(
            f,
            "Allowed SVCs ({}): {}",
            svc_strs.len(),
            svc_strs.join(", ")
        )?;
        let exefs_names: Vec<String> = self
            .exefs_files
            .iter()
            .map(|e| format!("{}({}B)", e.name, e.size))
            .collect();
        writeln!(f, "ExeFS: {}", exefs_names.join(", "))?;
        writeln!(
            f,
            "RomFS: {} dirs, {} files | .cro: {} | Patch files: {}",
            self.romfs_dir_count,
            self.romfs_file_count,
            self.cro_files.len(),
            self.patch_files.len()
        )?;
        writeln!(
            f,
            "Media: {} .bcstm, {} .bcgrp, {} .moflex",
            self.bcstm_count,
            self.bcgrp_count,
            self.moflex_files.len()
        )?;
        writeln!(
            f,
            "Shaders (DVLB): {} total / {} DVLE ({} in .code, {} in /Common.szs)",
            self.total_dvlb_count(),
            self.total_dvle_count(),
            self.code_dvlbs.len(),
            self.common_szs_dvlbs.len()
        )?;
        Ok(())
    }
}

/// Open, validate, and produce a full inspection report for a decrypted `.cia`.
pub fn inspect_cia<P: AsRef<Path>>(path: P) -> Result<InspectionReport> {
    let path_ref = path.as_ref();
    let mut cia = CiaArchive::open(path_ref)?;
    let exhdr = cia.game_exheader().clone();
    let code_raw = cia.read_exefs_file(".code")?;
    let code_compressed_len = code_raw.len();
    let code = if exhdr.code_compressed {
        blz_decompress(&code_raw)?
    } else {
        code_raw
    };
    let code_sha256 = sha256_hex(&code);
    let matched_profile = match_profile(&code_sha256).map(|p| p.id);
    let code_dvlbs = scan_dvlb_headers(&code, exhdr.text.addr);

    let romfs = cia.open_romfs()?;
    let mut cro_files = Vec::new();
    let mut patch_files = Vec::new();
    let mut bcstm_count = 0usize;
    let mut bcgrp_count = 0usize;
    let mut moflex_files = Vec::new();
    let mut common_szs_entry = None;

    for file in romfs.files() {
        let lower = file.path.to_ascii_lowercase();
        if lower.ends_with(".cro") || lower.ends_with(".crr") {
            cro_files.push(file.path.clone());
        }
        if file.path.starts_with("/Patch/") {
            patch_files.push(file.path.clone());
        }
        if lower.ends_with(".bcstm") {
            bcstm_count += 1;
        } else if lower.ends_with(".bcgrp") {
            bcgrp_count += 1;
        } else if lower.ends_with(".moflex") {
            moflex_files.push(file.path.clone());
        }
        if file.path == "/Common.szs" {
            common_szs_entry = Some(file.clone());
        }
    }

    let mut common_szs_dvlbs = Vec::new();
    if let Some(entry) = common_szs_entry {
        let raw = cia.read_romfs_file(&entry)?;
        let dec = yaz0_decompress(&raw)?;
        for sarc_entry in parse_sarc(&dec)? {
            // Scan inside every entry (including CGFX containers like hash_d48371e8).
            common_szs_dvlbs.extend(scan_dvlb_headers(&sarc_entry.data, 0));
        }
    }

    Ok(InspectionReport {
        path: path_ref.display().to_string(),
        file_size: cia.file_size(),
        title_id: cia.title_id(),
        title_version: cia.title_version(),
        product_code: cia.game_ncch().product_code.clone(),
        content_count: cia.contents().len(),
        code_compressed_len,
        code_decompressed_len: code.len(),
        code_sha256,
        matched_profile,
        text: exhdr.text,
        ro: exhdr.ro,
        data: exhdr.data,
        bss_size: exhdr.bss_size,
        stack_size: exhdr.stack_size,
        save_data_size: exhdr.save_data_size,
        services: exhdr.services,
        allowed_svcs: exhdr.allowed_svcs,
        exefs_files: cia.exefs_files().to_vec(),
        romfs_dir_count: romfs.dir_count(),
        romfs_file_count: romfs.files().len(),
        cro_files,
        patch_files,
        bcstm_count,
        bcgrp_count,
        moflex_files,
        code_dvlbs,
        common_szs_dvlbs,
    })
}
