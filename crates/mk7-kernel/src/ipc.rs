//! Helpers for reading/writing 3DS IPC command buffers at `tls + 0x80`.

pub const IPC_CMD_BUF_OFFSET: u32 = 0x80;
pub const IPC_STATIC_BUF_OFFSET: u32 = 0x180;

#[inline]
pub fn make_ipc_header(cmd_id: u16, normal_params: usize, translate_params: usize) -> u32 {
    ((cmd_id as u32) << 16)
        | (((normal_params as u32) & 0x3F) << 6)
        | ((translate_params as u32) & 0x3F)
}

#[inline]
pub fn ipc_cmd_id(header: u32) -> u16 {
    (header >> 16) as u16
}

#[inline]
pub fn ipc_normal_params(header: u32) -> usize {
    ((header >> 6) & 0x3F) as usize
}

#[inline]
pub fn ipc_translate_params(header: u32) -> usize {
    (header & 0x3F) as usize
}

#[inline]
pub fn ipc_desc_copy_handles(count: u32) -> u32 {
    (count.saturating_sub(1)) << 26
}

#[inline]
pub fn ipc_desc_move_handles(count: u32) -> u32 {
    0x10 | ((count.saturating_sub(1)) << 26)
}

#[inline]
pub fn ipc_desc_static_buffer(size: usize, id: u8) -> u32 {
    ((size as u32) << 14) | (((id as u32) & 0xF) << 10) | 0x02
}

#[inline]
pub fn ipc_desc_pxi_buffer(size: usize, idx: u8, read_only: bool) -> u32 {
    ((size as u32) << 8) | (((idx as u32) & 0xF) << 4) | if read_only { 0x04 } else { 0x06 }
}

/// Safe wrapper over raw guest memory for reading/writing IPC command words.
pub struct CmdBuf {
    pub words: [u32; 64],
    /// Static receive buffer table stored at `tls + 0x180` (up to 16 `(desc, ptr)` pairs).
    pub static_bufs: [(u32, u32); 16],
}

impl CmdBuf {
    /// # Safety
    /// `mem_base + tls + 0x80` must be mapped RW for at least 384 bytes (`tls + 0x200`).
    pub unsafe fn read_from(mem_base: *mut u8, tls: u32) -> Self {
        let mut words = [0u32; 64];
        let base = mem_base.add((tls + IPC_CMD_BUF_OFFSET) as usize) as *const u32;
        for (i, w) in words.iter_mut().enumerate() {
            *w = std::ptr::read_unaligned(base.add(i));
        }
        let mut static_bufs = [(0u32, 0u32); 16];
        let sbase = mem_base.add((tls + IPC_STATIC_BUF_OFFSET) as usize) as *const u32;
        for (i, pair) in static_bufs.iter_mut().enumerate() {
            *pair = (
                std::ptr::read_unaligned(sbase.add(i * 2)),
                std::ptr::read_unaligned(sbase.add(i * 2 + 1)),
            );
        }
        Self { words, static_bufs }
    }

    /// Return the guest pointer of static receive buffer `idx` (`tls + 0x180 + idx * 8`).
    pub fn static_buf_ptr(&self, idx: usize) -> u32 {
        self.static_bufs.get(idx).map(|p| p.1).unwrap_or(0)
    }

    /// # Safety
    /// `mem_base + tls + 0x80` must be mapped RW for at least 256 bytes.
    pub unsafe fn write_to(&self, mem_base: *mut u8, tls: u32, word_count: usize) {
        let base = mem_base.add((tls + IPC_CMD_BUF_OFFSET) as usize) as *mut u32;
        for (i, &w) in self.words.iter().take(word_count.min(64)).enumerate() {
            std::ptr::write_unaligned(base.add(i), w);
        }
    }

    pub fn header(&self) -> u32 {
        self.words[0]
    }

    pub fn set_response(&mut self, cmd_id: u16, result: u32, extra: &[u32]) -> usize {
        self.words[0] = make_ipc_header(cmd_id, 1 + extra.len(), 0);
        self.words[1] = result;
        for (i, &v) in extra.iter().enumerate() {
            self.words[2 + i] = v;
        }
        2 + extra.len()
    }

    pub fn set_response_with_translate(
        &mut self,
        cmd_id: u16,
        result: u32,
        normal: &[u32],
        translate: &[u32],
    ) -> usize {
        self.words[0] = make_ipc_header(cmd_id, 1 + normal.len(), translate.len());
        self.words[1] = result;
        let mut idx = 2;
        for &v in normal {
            self.words[idx] = v;
            idx += 1;
        }
        for &v in translate {
            self.words[idx] = v;
            idx += 1;
        }
        idx
    }

    /// Extract up to 8-byte ASCII service name packed in `(word1, word2)` with length in `word3`.
    pub fn read_service_name(&self) -> String {
        let mut bytes = [0u8; 8];
        bytes[0..4].copy_from_slice(&self.words[1].to_le_bytes());
        bytes[4..8].copy_from_slice(&self.words[2].to_le_bytes());
        let len = (self.words[3] as usize).min(8);
        String::from_utf8_lossy(&bytes[..len]).into_owned()
    }
}
