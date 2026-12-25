//! PICA200 Morton-swizzled texture decoder (incl. ETC1 / ETC1A4, RGBA8, RGB8, RGB565, RGBA5551, RGBA4444, IA8, I8).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TextureFormat {
    Rgba8 = 0,
    Rgb8 = 1,
    Rgba5551 = 2,
    Rgb565 = 3,
    Rgba4 = 4,
    Ia8 = 5,
    Hilo8 = 6,
    I8 = 7,
    A8 = 8,
    Ia4 = 9,
    I4 = 10,
    A4 = 11,
    Etc1 = 12,
    Etc1A4 = 13,
}

/// PICA200 8x8 tile Morton/Z-order index.
#[inline]
pub fn morton_index(x: usize, y: usize) -> usize {
    let lx = x & 7;
    let ly = y & 7;
    const TABLE: [u8; 8] = [0, 1, 4, 5, 16, 17, 20, 21];
    (TABLE[lx] as usize) | ((TABLE[ly] as usize) << 1)
}

#[inline]
fn expand_5_to_8(v: u8) -> u8 {
    (v << 3) | (v >> 2)
}

#[inline]
fn expand_6_to_8(v: u8) -> u8 {
    (v << 2) | (v >> 4)
}

#[inline]
fn expand_4_to_8(v: u8) -> u8 {
    (v << 4) | v
}

/// Decode a PICA200 tiled texture into tightly-packed RGBA8 bytes (`width * height * 4`).
pub fn decode_texture_rgba8(data: &[u8], width: usize, height: usize, fmt: TextureFormat) -> Vec<u8> {
    let mut out = vec![0u8; width * height * 4];
    if width == 0 || height == 0 {
        return out;
    }

    match fmt {
        TextureFormat::Etc1 | TextureFormat::Etc1A4 => {
            decode_etc1(data, width, height, fmt == TextureFormat::Etc1A4, &mut out);
        }
        _ => {
            let tiles_x = width.div_ceil(8);
            for y in 0..height {
                for x in 0..width {
                    let tile_idx = (y / 8) * tiles_x + (x / 8);
                    let px_idx = tile_idx * 64 + morton_index(x, y);
                    let dst = (y * width + x) * 4;
                    let rgba = match fmt {
                        TextureFormat::Rgba8 => {
                            let o = px_idx * 4;
                            if o + 4 <= data.len() {
                                [data[o + 3], data[o + 2], data[o + 1], data[o]]
                            } else {
                                [0, 0, 0, 255]
                            }
                        }
                        TextureFormat::Rgb8 => {
                            let o = px_idx * 3;
                            if o + 3 <= data.len() {
                                [data[o + 2], data[o + 1], data[o], 255]
                            } else {
                                [0, 0, 0, 255]
                            }
                        }
                        TextureFormat::Rgb565 => {
                            let o = px_idx * 2;
                            if o + 2 <= data.len() {
                                let v = u16::from_le_bytes([data[o], data[o + 1]]);
                                [
                                    expand_5_to_8(((v >> 11) & 0x1F) as u8),
                                    expand_6_to_8(((v >> 5) & 0x3F) as u8),
                                    expand_5_to_8((v & 0x1F) as u8),
                                    255,
                                ]
                            } else {
                                [0, 0, 0, 255]
                            }
                        }
                        TextureFormat::Rgba5551 => {
                            let o = px_idx * 2;
                            if o + 2 <= data.len() {
                                let v = u16::from_le_bytes([data[o], data[o + 1]]);
                                [
                                    expand_5_to_8(((v >> 11) & 0x1F) as u8),
                                    expand_5_to_8(((v >> 6) & 0x1F) as u8),
                                    expand_5_to_8(((v >> 1) & 0x1F) as u8),
                                    if (v & 1) != 0 { 255 } else { 0 },
                                ]
                            } else {
                                [0, 0, 0, 0]
                            }
                        }
                        TextureFormat::Rgba4 => {
                            let o = px_idx * 2;
                            if o + 2 <= data.len() {
                                let v = u16::from_le_bytes([data[o], data[o + 1]]);
                                [
                                    expand_4_to_8(((v >> 12) & 0xF) as u8),
                                    expand_4_to_8(((v >> 8) & 0xF) as u8),
                                    expand_4_to_8(((v >> 4) & 0xF) as u8),
                                    expand_4_to_8((v & 0xF) as u8),
                                ]
                            } else {
                                [0, 0, 0, 0]
                            }
                        }
                        TextureFormat::Ia8 => {
                            let o = px_idx * 2;
                            if o + 2 <= data.len() {
                                let i = data[o + 1];
                                [i, i, i, data[o]]
                            } else {
                                [0, 0, 0, 0]
                            }
                        }
                        TextureFormat::I8 => {
                            let i = *data.get(px_idx).unwrap_or(&0);
                            [i, i, i, 255]
                        }
                        TextureFormat::A8 => {
                            let a = *data.get(px_idx).unwrap_or(&0);
                            [255, 255, 255, a]
                        }
                        TextureFormat::Hilo8 => {
                            let o = px_idx * 2;
                            if o + 2 <= data.len() {
                                [data[o + 1], data[o], 0, 255]
                            } else {
                                [0, 0, 0, 255]
                            }
                        }
                        TextureFormat::Ia4 => {
                            let b = *data.get(px_idx).unwrap_or(&0);
                            let i = expand_4_to_8((b >> 4) & 0xF);
                            let a = expand_4_to_8(b & 0xF);
                            [i, i, i, a]
                        }
                        TextureFormat::I4 => {
                            let byte = *data.get(px_idx / 2).unwrap_or(&0);
                            let nib = if (px_idx & 1) == 0 { byte & 0xF } else { (byte >> 4) & 0xF };
                            let i = expand_4_to_8(nib);
                            [i, i, i, 255]
                        }
                        TextureFormat::A4 => {
                            let byte = *data.get(px_idx / 2).unwrap_or(&0);
                            let nib = if (px_idx & 1) == 0 { byte & 0xF } else { (byte >> 4) & 0xF };
                            let a = expand_4_to_8(nib);
                            [255, 255, 255, a]
                        }
                        TextureFormat::Etc1 | TextureFormat::Etc1A4 => unreachable!(),
                    };
                    out[dst..dst + 4].copy_from_slice(&rgba);
                }
            }
        }
    }

    out
}

const ETC1_MOD_TABLE: [[i32; 4]; 8] = [
    [2, 8, -2, -8],
    [5, 17, -5, -17],
    [9, 29, -9, -29],
    [13, 42, -13, -42],
    [18, 60, -18, -60],
    [24, 80, -24, -80],
    [33, 106, -33, -106],
    [47, 183, -47, -183],
];

fn decode_etc1(data: &[u8], width: usize, height: usize, has_alpha: bool, out: &mut [u8]) {
    let tiles_x = width.div_ceil(8);
    let tiles_y = height.div_ceil(8);
    let block_stride = if has_alpha { 16 } else { 8 };
    let mut off = 0usize;

    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            for sy in 0..2 {
                for sx in 0..2 {
                    if off + block_stride > data.len() {
                        return;
                    }
                    let alpha_u64 = if has_alpha {
                        let a = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
                        off += 8;
                        a
                    } else {
                        u64::MAX
                    };
                    let block = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
                    off += 8;

                    let diff = ((block >> 33) & 1) != 0;
                    let flip = ((block >> 32) & 1) != 0;
                    let cw1 = ((block >> 37) & 7) as usize;
                    let cw2 = ((block >> 34) & 7) as usize;

                    let (r1, g1, b1, r2, g2, b2) = if diff {
                        let r1 = ((block >> 59) & 0x1F) as i32;
                        let g1 = ((block >> 51) & 0x1F) as i32;
                        let b1 = ((block >> 43) & 0x1F) as i32;
                        let dr = ((((block >> 56) & 7) as i8) << 5 >> 5) as i32;
                        let dg = ((((block >> 48) & 7) as i8) << 5 >> 5) as i32;
                        let db = ((((block >> 40) & 7) as i8) << 5 >> 5) as i32;
                        (
                            expand_5_to_8(r1 as u8) as i32,
                            expand_5_to_8(g1 as u8) as i32,
                            expand_5_to_8(b1 as u8) as i32,
                            expand_5_to_8((r1 + dr).clamp(0, 31) as u8) as i32,
                            expand_5_to_8((g1 + dg).clamp(0, 31) as u8) as i32,
                            expand_5_to_8((b1 + db).clamp(0, 31) as u8) as i32,
                        )
                    } else {
                        (
                            expand_4_to_8(((block >> 60) & 0xF) as u8) as i32,
                            expand_4_to_8(((block >> 52) & 0xF) as u8) as i32,
                            expand_4_to_8(((block >> 44) & 0xF) as u8) as i32,
                            expand_4_to_8(((block >> 56) & 0xF) as u8) as i32,
                            expand_4_to_8(((block >> 48) & 0xF) as u8) as i32,
                            expand_4_to_8(((block >> 40) & 0xF) as u8) as i32,
                        )
                    };

                    for py in 0..4 {
                        for px in 0..4 {
                            let gx = tx * 8 + sx * 4 + px;
                            let gy = ty * 8 + sy * 4 + py;
                            if gx >= width || gy >= height {
                                continue;
                            }
                            let bit_idx = px * 4 + py;
                            let msb = ((block >> (bit_idx + 16)) & 1) as usize;
                            let lsb = ((block >> bit_idx) & 1) as usize;
                            let mod_idx = match (msb, lsb) {
                                (0, 0) => 0,
                                (0, 1) => 1,
                                (1, 0) => 2,
                                _ => 3,
                            };
                            let sub2 = if flip { py >= 2 } else { px >= 2 };
                            let (br, bg, bb, cw) = if sub2 {
                                (r2, g2, b2, cw2)
                            } else {
                                (r1, g1, b1, cw1)
                            };
                            let d = ETC1_MOD_TABLE[cw][mod_idx];
                            let a = if has_alpha {
                                expand_4_to_8(((alpha_u64 >> (bit_idx * 4)) & 0xF) as u8)
                            } else {
                                255
                            };
                            let o = (gy * width + gx) * 4;
                            out[o] = (br + d).clamp(0, 255) as u8;
                            out[o + 1] = (bg + d).clamp(0, 255) as u8;
                            out[o + 2] = (bb + d).clamp(0, 255) as u8;
                            out[o + 3] = a;
                        }
                    }
                }
            }
        }
    }
}
