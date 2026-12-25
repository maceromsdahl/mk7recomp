//! PICA200 `DVLB` / `DVLP` / `DVLE` shader binary parser.

use crate::{PicaError, Result};

fn r_u16(b: &[u8], off: usize) -> Result<u16> {
    let s = b.get(off..off + 2).ok_or(PicaError::InvalidShader("truncated u16"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn r_u32(b: &[u8], off: usize) -> Result<u32> {
    let s = b.get(off..off + 4).ok_or(PicaError::InvalidShader("truncated u32"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Convert PICA200 24-bit floating point (1 sign, 7 exp bias 63, 16 mantissa) to IEEE `f32`.
pub fn float24_to_f32(raw: u32) -> f32 {
    let mant = raw & 0xFFFF;
    let exp = (raw >> 16) & 0x7F;
    let sign = (raw >> 23) & 1;
    if exp == 0 {
        if mant == 0 {
            return if sign != 0 { -0.0 } else { 0.0 };
        }
        // Subnormal fallback
        let v = (mant as f32) * 2.0f32.powi(-78);
        return if sign != 0 { -v } else { v };
    }
    if exp == 0x7F {
        return if mant != 0 {
            f32::NAN
        } else if sign != 0 {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    let f32_exp = (exp as i32) - 63 + 127;
    let bits = (sign << 31) | ((f32_exp as u32) << 23) | (mant << 7);
    f32::from_bits(bits)
}

#[derive(Debug, Clone)]
pub struct DvleConst {
    pub const_type: u16, // 0=bool, 1=uvec4, 2=fvec4
    pub reg_id: u16,
    pub value: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct DvleEntry {
    pub index: usize,
    pub is_geometry: bool,
    pub main_offset: u32,
    pub endmain_offset: u32,
    pub constants: Vec<DvleConst>,
    pub output_mask: u32,
}

#[derive(Debug, Clone)]
pub struct DvlbShader {
    pub label: String,
    pub code: Vec<u32>,
    pub op_descs: Vec<u32>,
    pub entries: Vec<DvleEntry>,
}

impl DvlbShader {
    /// Parse a single `DVLB` container starting at byte offset `0` of `bytes`.
    pub fn parse(label: impl Into<String>, bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 || &bytes[0..4] != b"DVLB" {
            return Err(PicaError::InvalidShader("missing DVLB magic"));
        }
        let dvle_count = r_u32(bytes, 4)? as usize;
        if dvle_count == 0 || dvle_count > 64 {
            return Err(PicaError::InvalidShader("invalid DVLE count"));
        }
        let dvlp_off = 8 + dvle_count * 4;
        if dvlp_off + 0x1C > bytes.len() || &bytes[dvlp_off..dvlp_off + 4] != b"DVLP" {
            return Err(PicaError::InvalidShader("missing DVLP header"));
        }

        let code_rel = r_u32(bytes, dvlp_off + 0x08)? as usize;
        let code_words = r_u32(bytes, dvlp_off + 0x0C)? as usize;
        let op_rel = r_u32(bytes, dvlp_off + 0x10)? as usize;
        let op_count = r_u32(bytes, dvlp_off + 0x14)? as usize;

        let mut code = Vec::with_capacity(code_words);
        for i in 0..code_words {
            code.push(r_u32(bytes, dvlp_off + code_rel + i * 4)?);
        }

        let mut op_descs = Vec::with_capacity(op_count);
        for i in 0..op_count {
            let entry_off = dvlp_off + op_rel + i * 8;
            op_descs.push(r_u32(bytes, entry_off)?);
        }

        let mut entries = Vec::with_capacity(dvle_count);
        for ei in 0..dvle_count {
            let dvle_off = r_u32(bytes, 8 + ei * 4)? as usize;
            if dvle_off + 0x40 > bytes.len() || &bytes[dvle_off..dvle_off + 4] != b"DVLE" {
                return Err(PicaError::InvalidShader("missing DVLE header"));
            }
            let shader_type = bytes[dvle_off + 0x06];
            let main_offset = r_u32(bytes, dvle_off + 0x08)?;
            let endmain_offset = r_u32(bytes, dvle_off + 0x0C)?;
            let const_rel = r_u32(bytes, dvle_off + 0x18)? as usize;
            let const_count = r_u32(bytes, dvle_off + 0x1C)? as usize;

            let mut constants = Vec::with_capacity(const_count);
            for ci in 0..const_count {
                let coff = dvle_off + const_rel + ci * 20;
                if coff + 20 > bytes.len() {
                    break;
                }
                let const_type = r_u16(bytes, coff)?;
                let reg_id = r_u16(bytes, coff + 2)?;
                let mut value = [0.0f32; 4];
                if const_type == 2 {
                    for k in 0..4 {
                        value[k] = float24_to_f32(r_u32(bytes, coff + 4 + k * 4)?);
                    }
                } else {
                    for k in 0..4 {
                        value[k] = r_u32(bytes, coff + 4 + k * 4)? as f32;
                    }
                }
                constants.push(DvleConst {
                    const_type,
                    reg_id,
                    value,
                });
            }

            let out_rel = r_u32(bytes, dvle_off + 0x28)? as usize;
            let out_count = r_u32(bytes, dvle_off + 0x2C)? as usize;
            let mut output_mask = 0u32;
            for oi in 0..out_count {
                let ooff = dvle_off + out_rel + oi * 8;
                if ooff + 8 <= bytes.len() {
                    let reg = r_u16(bytes, ooff + 2)? & 0xF;
                    output_mask |= 1 << reg;
                }
            }

            entries.push(DvleEntry {
                index: ei,
                is_geometry: shader_type != 0,
                main_offset,
                endmain_offset,
                constants,
                output_mask,
            });
        }

        Ok(Self {
            label: label.into(),
            code,
            op_descs,
            entries,
        })
    }

    /// Scan an arbitrary byte buffer (e.g., `.code` or a `CGFX` archive entry) and parse every valid `DVLB`.
    pub fn scan_and_parse(label_prefix: &str, bytes: &[u8]) -> Vec<Self> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i + 8 <= bytes.len() {
            if &bytes[i..i + 4] == b"DVLB" {
                if let Ok(sh) = Self::parse(format!("{label_prefix}@0x{i:x}"), &bytes[i..]) {
                    out.push(sh);
                }
            }
            i += 4;
        }
        out
    }
}
