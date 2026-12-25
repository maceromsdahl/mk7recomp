use crate::{CiaError, Result};

/// Decompress Nintendo 3DS backward BLZ (used for ExeFS `.code`).
pub fn blz_decompress(compressed: &[u8]) -> Result<Vec<u8>> {
    if compressed.len() < 8 {
        return Err(CiaError::Blz("input shorter than 8-byte footer".into()));
    }
    let end = compressed.len();
    let hdr_val = u32::from_le_bytes([
        compressed[end - 8],
        compressed[end - 7],
        compressed[end - 6],
        compressed[end - 5],
    ]);
    let extra = u32::from_le_bytes([
        compressed[end - 4],
        compressed[end - 3],
        compressed[end - 2],
        compressed[end - 1],
    ]) as usize;
    let top_sz = (hdr_val >> 24) as usize;
    let comp_sz = (hdr_val & 0x00FF_FFFF) as usize;

    if comp_sz > end || top_sz > comp_sz {
        return Err(CiaError::Blz(format!(
            "invalid footer sizes: comp_sz=0x{comp_sz:x}, top_sz=0x{top_sz:x}, len=0x{end:x}"
        )));
    }

    let out_len = end
        .checked_add(extra)
        .ok_or_else(|| CiaError::Blz("decompressed size overflow".into()))?;
    let mut buf = vec![0u8; out_len];
    buf[..end].copy_from_slice(compressed);

    let mut idx = end - top_sz;
    let end_idx = end - comp_sz;
    let mut out_idx = out_len;
    let mut mask = 0u8;
    let mut flags = 0u8;

    while idx > end_idx {
        if mask == 0 {
            if idx == 0 {
                return Err(CiaError::Blz("unexpected start of buffer reading flags".into()));
            }
            idx -= 1;
            flags = buf[idx];
            mask = 0x80;
        }
        if (flags & mask) != 0 {
            if idx < 2 {
                return Err(CiaError::Blz("unexpected start of buffer reading backref".into()));
            }
            idx -= 1;
            let b1 = buf[idx];
            idx -= 1;
            let b2 = buf[idx];
            let length = ((b1 >> 4) as usize) + 3;
            let disp = ((((b1 & 0x0F) as usize) << 8) | (b2 as usize)) + 3;
            for _ in 0..length {
                if out_idx == 0 || out_idx - 1 + disp >= buf.len() {
                    return Err(CiaError::Blz("backref out of bounds".into()));
                }
                out_idx -= 1;
                buf[out_idx] = buf[out_idx + disp];
            }
        } else {
            if idx == 0 || out_idx == 0 {
                return Err(CiaError::Blz("literal copy out of bounds".into()));
            }
            idx -= 1;
            out_idx -= 1;
            buf[out_idx] = buf[idx];
        }
        mask >>= 1;
    }

    Ok(buf)
}
