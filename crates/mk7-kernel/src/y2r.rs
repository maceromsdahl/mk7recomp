/// Pure-Rust Y2R (YUV420 / YUV422 planar -> RGBA8 / RGB565) converter for `y2r:u`
/// used by Mario Kart 7's recompiled Mobiclip `.moflex` video decoder.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputFormat {
    Yuv422Indiv8 = 0,
    Yuv420Indiv8 = 1,
    Yuv422Indiv16 = 2,
    Yuv420Indiv16 = 3,
    Yuv422Batch = 4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Rgba8 = 0,
    Rgb8 = 1,
    Rgb5a1 = 2,
    Rgb565 = 3,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Y2rState {
    pub input_format: u32,
    pub output_format: u32,
    pub rotation: u32,
    pub block_alignment: u32,
    pub input_line_width: u32,
    pub input_lines: u32,
    pub alpha: u8,
    pub busy: bool,
    pub transfer_end_event: u32,
    pub src_y_addr: u32,
    pub src_y_size: u32,
    pub src_y_gap: u32,
    pub src_u_addr: u32,
    pub src_u_size: u32,
    pub src_u_gap: u32,
    pub src_v_addr: u32,
    pub src_v_size: u32,
    pub src_v_gap: u32,
    pub dst_addr: u32,
    pub dst_size: u32,
    pub dst_unit: u32,
    pub dst_gap: u32,
}

/// PICA200 8x8 tile Morton/Z-order index.
#[inline]
pub fn morton_index(x: usize, y: usize) -> usize {
    const TABLE: [u8; 8] = [0, 1, 4, 5, 16, 17, 20, 21];
    (TABLE[x & 7] as usize) | ((TABLE[y & 7] as usize) << 1)
}

/// Convert YUV420 planar (BT.601 studio swing) with optional per-row source strides
/// (`src_y_gap`/`src_u_gap`/`src_v_gap`) into RGB565 (little-endian), supporting both
/// linear (`block_align == 0`) and PICA200 8x8 Morton-tiled (`block_align == 1`) output
/// with optional `dst_unit`/`dst_gap` row padding.
#[allow(clippy::too_many_arguments)]
pub fn yuv420_to_rgb565_ex(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: usize,
    height: usize,
    y_stride: usize,
    u_stride: usize,
    v_stride: usize,
    block_align: u32,
    dst_unit: usize,
    dst_gap: usize,
    out: &mut [u8],
) {
    let tiled = block_align != 0 && width.is_multiple_of(8) && height.is_multiple_of(8);
    let tile_row_bytes = (width / 8) * 64 * 2;
    let row_stride = if dst_unit > 0 && dst_gap > 0 {
        dst_unit + dst_gap
    } else {
        tile_row_bytes + dst_gap
    };
    for row in 0..height {
        let crow = row / 2;
        let ty = row / 8;
        let ly = row & 7;
        for col in 0..width {
            let y = *y_plane.get(row * y_stride + col).unwrap_or(&16) as i32 - 16;
            let u = *u_plane.get(crow * u_stride + (col / 2)).unwrap_or(&128) as i32 - 128;
            let v = *v_plane.get(crow * v_stride + (col / 2)).unwrap_or(&128) as i32 - 128;
            let c = 298 * y;
            let r = clamp_u8((c + 409 * v + 128) >> 8) as u16;
            let g = clamp_u8((c - 100 * u - 208 * v + 128) >> 8) as u16;
            let b = clamp_u8((c + 516 * u + 128) >> 8) as u16;
            let px = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
            let o = if tiled {
                let tx = col / 8;
                let lx = col & 7;
                if dst_gap > 0 && dst_unit > 0 && dst_unit != tile_row_bytes {
                    let lin = (ty * (width / 8) + tx) * 128 + morton_index(lx, ly) * 2;
                    (lin / dst_unit) * (dst_unit + dst_gap) + (lin % dst_unit)
                } else {
                    ty * row_stride + tx * 128 + morton_index(lx, ly) * 2
                }
            } else {
                (row * width + col) * 2
            };
            if o + 2 <= out.len() {
                out[o..o + 2].copy_from_slice(&px.to_le_bytes());
            }
        }
    }
}

/// Convert YUV420 planar (BT.601 studio swing) into RGB565 pixels (little-endian).
pub fn yuv420_to_rgb565(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: usize,
    height: usize,
    out: &mut [u8],
) {
    let cw = width / 2;
    for row in 0..height {
        let crow = row / 2;
        for col in 0..width {
            let y_idx = row * width + col;
            let c_idx = crow * cw + (col / 2);
            let y = *y_plane.get(y_idx).unwrap_or(&16) as i32 - 16;
            let u = *u_plane.get(c_idx).unwrap_or(&128) as i32 - 128;
            let v = *v_plane.get(c_idx).unwrap_or(&128) as i32 - 128;
            let c = 298 * y;
            let r = clamp_u8((c + 409 * v + 128) >> 8) as u16;
            let g = clamp_u8((c - 100 * u - 208 * v + 128) >> 8) as u16;
            let b = clamp_u8((c + 516 * u + 128) >> 8) as u16;
            let px = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
            let o = (row * width + col) * 2;
            if o + 2 <= out.len() {
                out[o..o + 2].copy_from_slice(&px.to_le_bytes());
            }
        }
    }
}

#[inline]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Convert YUV420 planar (BT.601 studio swing) into tightly-packed RGBA8 pixels.
pub fn yuv420_to_rgba8(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: usize,
    height: usize,
    alpha: u8,
    out: &mut [u8],
) {
    let cw = width / 2;
    for row in 0..height {
        let crow = row / 2;
        for col in 0..width {
            let y_idx = row * width + col;
            let c_idx = crow * cw + (col / 2);
            let y = *y_plane.get(y_idx).unwrap_or(&16) as i32 - 16;
            let u = *u_plane.get(c_idx).unwrap_or(&128) as i32 - 128;
            let v = *v_plane.get(c_idx).unwrap_or(&128) as i32 - 128;

            let c = 298 * y;
            let r = clamp_u8((c + 409 * v + 128) >> 8);
            let g = clamp_u8((c - 100 * u - 208 * v + 128) >> 8);
            let b = clamp_u8((c + 516 * u + 128) >> 8);

            let o = (row * width + col) * 4;
            if o + 4 <= out.len() {
                out[o] = r;
                out[o + 1] = g;
                out[o + 2] = b;
                out[o + 3] = alpha;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuv420_to_rgb565_white_and_black() {
        let mut out = [0u8; 4 * 2];
        yuv420_to_rgb565(&[235, 235, 16, 16], &[128], &[128], 2, 2, &mut out);
        let p0 = u16::from_le_bytes([out[0], out[1]]);
        let p2 = u16::from_le_bytes([out[4], out[5]]);
        assert_eq!(p0, 0xFFFF);
        assert_eq!(p2, 0x0000);
    }

    #[test]
    fn yuv420_to_rgb565_tiled_with_gap() {
        // 16x8 image (2 tiles wide) with a 128-byte gap after each 256-byte tile row.
        let y = vec![235u8; 16 * 8];
        let u = vec![128u8; 8 * 4];
        let v = vec![128u8; 8 * 4];
        let mut out = vec![0xAAu8; 256 + 128];
        yuv420_to_rgb565_ex(&y, &u, &v, 16, 8, 16, 8, 8, 1, 256, 128, &mut out);
        assert_eq!(u16::from_le_bytes([out[0], out[1]]), 0xFFFF);
        assert_eq!(u16::from_le_bytes([out[254], out[255]]), 0xFFFF);
        assert_eq!(out[256], 0xAA); // gap untouched
    }
}
