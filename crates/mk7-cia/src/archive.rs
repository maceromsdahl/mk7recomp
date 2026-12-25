use crate::{CiaError, Result};

/// Decompress a Yaz0-encoded buffer (`.szs` archives). Returns a copy if not Yaz0.
pub fn yaz0_decompress(src: &[u8]) -> Result<Vec<u8>> {
    if src.len() < 16 || &src[0..4] != b"Yaz0" {
        return Ok(src.to_vec());
    }
    let out_sz = u32::from_be_bytes([src[4], src[5], src[6], src[7]]) as usize;
    let mut dst = vec![0u8; out_sz];
    let mut si = 16usize;
    let mut di = 0usize;

    while di < out_sz {
        if si >= src.len() {
            return Err(CiaError::Yaz0("unexpected EOF reading control byte".into()));
        }
        let ctrl = src[si];
        si += 1;
        for bit in 0..8 {
            if di >= out_sz {
                break;
            }
            if (ctrl & (0x80 >> bit)) != 0 {
                if si >= src.len() {
                    return Err(CiaError::Yaz0("unexpected EOF reading literal".into()));
                }
                dst[di] = src[si];
                si += 1;
                di += 1;
            } else {
                if si + 2 > src.len() {
                    return Err(CiaError::Yaz0("unexpected EOF reading backref".into()));
                }
                let b1 = src[si];
                let b2 = src[si + 1];
                si += 2;
                let dist = (((b1 & 0x0F) as usize) << 8) | (b2 as usize);
                let mut count = (b1 >> 4) as usize;
                if count == 0 {
                    if si >= src.len() {
                        return Err(CiaError::Yaz0("unexpected EOF reading extended length".into()));
                    }
                    count = src[si] as usize + 0x12;
                    si += 1;
                } else {
                    count += 2;
                }
                if dist + 1 > di {
                    return Err(CiaError::Yaz0("backref before start of output".into()));
                }
                let mut cp = di - (dist + 1);
                for _ in 0..count {
                    if di >= out_sz {
                        break;
                    }
                    dst[di] = dst[cp];
                    di += 1;
                    cp += 1;
                }
            }
        }
    }

    Ok(dst)
}

#[derive(Debug, Clone)]
pub struct SarcEntry {
    pub name: String,
    pub name_hash: u32,
    pub data: Vec<u8>,
}

/// Parse a Nintendo SARC archive, supporting both named and hash-only entries (e.g. `Common.szs`).
pub fn parse_sarc(data: &[u8]) -> Result<Vec<SarcEntry>> {
    if data.len() < 0x14 || &data[0..4] != b"SARC" {
        return Err(CiaError::InvalidFormat("SARC"));
    }
    let bom = u16::from_le_bytes([data[6], data[7]]);
    let little = match bom {
        0xFEFF => true,
        0xFFFE => false,
        _ => return Err(CiaError::InvalidFormat("SARC BOM")),
    };
    let r16 = |off: usize| -> u16 {
        if little {
            u16::from_le_bytes([data[off], data[off + 1]])
        } else {
            u16::from_be_bytes([data[off], data[off + 1]])
        }
    };
    let r32 = |off: usize| -> u32 {
        let s = [data[off], data[off + 1], data[off + 2], data[off + 3]];
        if little {
            u32::from_le_bytes(s)
        } else {
            u32::from_be_bytes(s)
        }
    };

    let hdr_len = r16(4) as usize;
    let data_off = r32(12) as usize;
    let sfat_off = hdr_len;
    if sfat_off + 12 > data.len() || &data[sfat_off..sfat_off + 4] != b"SFAT" {
        return Err(CiaError::InvalidFormat("SFAT"));
    }
    let sfat_hdr_len = r16(sfat_off + 4) as usize;
    let node_count = r16(sfat_off + 6) as usize;
    let sfnt_off = sfat_off + sfat_hdr_len + node_count * 16;
    if sfnt_off + 8 > data.len() || &data[sfnt_off..sfnt_off + 4] != b"SFNT" {
        return Err(CiaError::InvalidFormat("SFNT"));
    }

    let mut entries = Vec::with_capacity(node_count);
    for i in 0..node_count {
        let node = sfat_off + sfat_hdr_len + i * 16;
        let name_hash = r32(node);
        let name_attr = r32(node + 4);
        let start = r32(node + 8) as usize;
        let end = r32(node + 12) as usize;
        let name = if (name_attr & 0x0100_0000) != 0 {
            let noff = sfnt_off + 8 + ((name_attr & 0x00FF_FFFF) as usize) * 4;
            if noff >= data.len() {
                return Err(CiaError::InvalidFormat("SARC name offset"));
            }
            let nend = data[noff..]
                .iter()
                .position(|&b| b == 0)
                .map(|p| noff + p)
                .unwrap_or(data.len());
            String::from_utf8_lossy(&data[noff..nend]).into_owned()
        } else {
            format!("hash_{name_hash:08x}")
        };
        let slice_start = data_off + start;
        let slice_end = data_off + end;
        if slice_start > slice_end || slice_end > data.len() {
            return Err(CiaError::InvalidFormat("SARC entry slice"));
        }
        entries.push(SarcEntry {
            name,
            name_hash,
            data: data[slice_start..slice_end].to_vec(),
        });
    }

    Ok(entries)
}

#[derive(Debug, Clone)]
pub struct DvlbInfo {
    pub offset: u32,
    pub dvle_count: u32,
    pub code_words: u32,
    pub op_desc_count: u32,
}

/// Scan a byte buffer for valid PICA200 `DVLB` shader container headers.
pub fn scan_dvlb_headers(bytes: &[u8], base_addr: u32) -> Vec<DvlbInfo> {
    let mut found = Vec::new();
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        if &bytes[i..i + 4] == b"DVLB" {
            let dvle_count =
                u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]]);
            if (1..=64).contains(&dvle_count) {
                let dvlp_off = i + 8 + (dvle_count as usize) * 4;
                if dvlp_off + 0x1C <= bytes.len() && &bytes[dvlp_off..dvlp_off + 4] == b"DVLP" {
                    let code_words = u32::from_le_bytes([
                        bytes[dvlp_off + 0x0C],
                        bytes[dvlp_off + 0x0D],
                        bytes[dvlp_off + 0x0E],
                        bytes[dvlp_off + 0x0F],
                    ]);
                    let op_desc_count = u32::from_le_bytes([
                        bytes[dvlp_off + 0x14],
                        bytes[dvlp_off + 0x15],
                        bytes[dvlp_off + 0x16],
                        bytes[dvlp_off + 0x17],
                    ]);
                    found.push(DvlbInfo {
                        offset: base_addr.wrapping_add(i as u32),
                        dvle_count,
                        code_words,
                        op_desc_count,
                    });
                }
            }
        }
        i += 4;
    }
    found
}
