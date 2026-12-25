//! 3DS `hid:USER` shared-memory layout writer (Pad, Circle Pad, Touch Screen, Accel/Gyro).

/// 3DS button bitmask constants matching `hid:USER`.
pub mod buttons {
    pub const A: u32 = 1 << 0;
    pub const B: u32 = 1 << 1;
    pub const SELECT: u32 = 1 << 2;
    pub const START: u32 = 1 << 3;
    pub const RIGHT: u32 = 1 << 4;
    pub const LEFT: u32 = 1 << 5;
    pub const UP: u32 = 1 << 6;
    pub const DOWN: u32 = 1 << 7;
    pub const R: u32 = 1 << 8;
    pub const L: u32 = 1 << 9;
    pub const X: u32 = 1 << 10;
    pub const Y: u32 = 1 << 11;
    pub const CPAD_RIGHT: u32 = 1 << 28;
    pub const CPAD_LEFT: u32 = 1 << 29;
    pub const CPAD_UP: u32 = 1 << 30;
    pub const CPAD_DOWN: u32 = 1 << 31;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HidInputState {
    pub held: u32,
    /// Latch of button bits pressed since the last `write_to_shared_mem` tick so brief taps are never dropped.
    pub pending_press: u32,
    pub prev_held: u32,
    pub circle_x: i16,
    pub circle_y: i16,
    pub touch_x: u16,
    pub touch_y: u16,
    pub touch_down: bool,
    pub pending_touch: bool,
    pub entry_index: u32,
}

impl HidInputState {
    /// Record a live button mask and latch newly pressed edges.
    pub fn set_buttons(&mut self, held: u32) {
        self.pending_press |= held & !self.held;
        self.held = held;
    }

    /// Write the latest input sample into guest `hid:USER` shared memory (`0x1000_2000`).
    ///
    /// # Safety
    /// `mem_base + hid_shm_addr` must be mapped RW for at least `0x200` bytes.
    pub unsafe fn write_to_shared_mem(&mut self, mem_base: *mut u8, hid_shm_addr: u32, tick: u64) {
        let base = mem_base.add(hid_shm_addr as usize);
        let idx = self.entry_index & 7;
        // Include any brief tap latched since the previous VBlank tick.
        let mut cur_held = self.held | self.pending_press;
        // Mirror analog Circle Pad direction into 3DS `CPAD_*` digital bits (28..31).
        if self.circle_x > 40 {
            cur_held |= buttons::CPAD_RIGHT;
        } else if self.circle_x < -40 {
            cur_held |= buttons::CPAD_LEFT;
        }
        if self.circle_y > 40 {
            cur_held |= buttons::CPAD_UP;
        } else if self.circle_y < -40 {
            cur_held |= buttons::CPAD_DOWN;
        }
        let pressed = (cur_held & !self.prev_held) | self.pending_press;
        let released = !cur_held & self.prev_held;
        self.prev_held = cur_held;
        self.pending_press = 0;

        let touch_active = self.touch_down || self.pending_touch;
        self.pending_touch = false;

        // Pad header (offset 0x00)
        std::ptr::write_unaligned(base.add(0x00) as *mut u64, tick);
        std::ptr::write_unaligned(base.add(0x08) as *mut u64, tick);
        std::ptr::write_unaligned(base.add(0x10) as *mut u32, idx);
        std::ptr::write_unaligned(base.add(0x1C) as *mut u32, cur_held);
        std::ptr::write_unaligned(base.add(0x20) as *mut i16, self.circle_x);
        std::ptr::write_unaligned(base.add(0x22) as *mut i16, self.circle_y);

        // Pad ring entry (offset 0x28 + idx * 0x10)
        let pe = base.add(0x28 + (idx as usize) * 0x10);
        std::ptr::write_unaligned(pe as *mut u32, cur_held);
        std::ptr::write_unaligned(pe.add(4) as *mut u32, pressed);
        std::ptr::write_unaligned(pe.add(8) as *mut u32, released);
        std::ptr::write_unaligned(pe.add(12) as *mut i16, self.circle_x);
        std::ptr::write_unaligned(pe.add(14) as *mut i16, self.circle_y);

        // Touch header (offset 0xA8), raw entry (0xC0), and 8 converted entries (0xC8 + idx * 8).
        let tx = if touch_active { self.touch_x.min(319) } else { 0 };
        let ty = if touch_active { self.touch_y.min(239) } else { 0 };
        let tflag = u32::from(touch_active);
        std::ptr::write_unaligned(base.add(0xA8) as *mut u64, tick);
        std::ptr::write_unaligned(base.add(0xB0) as *mut u64, tick);
        std::ptr::write_unaligned(base.add(0xB8) as *mut u32, idx);
        // Raw touch entry at 0xC0
        std::ptr::write_unaligned(base.add(0xC0) as *mut u16, tx);
        std::ptr::write_unaligned(base.add(0xC2) as *mut u16, ty);
        std::ptr::write_unaligned(base.add(0xC4) as *mut u32, tflag);
        // Calibrated touch entry array starts at 0xC8 (3dbrew: 0xA8 + 0x20).
        let te = base.add(0xC8 + (idx as usize) * 8);
        std::ptr::write_unaligned(te as *mut u16, tx);
        std::ptr::write_unaligned(te.add(2) as *mut u16, ty);
        std::ptr::write_unaligned(te.add(4) as *mut u32, tflag);

        self.entry_index = self.entry_index.wrapping_add(1);
    }
}
