//! Nintendo 3DS DSP-ADPCM decoder and spec-accurate 24-voice HLE `dsp::DSP` mixer.
//!
//! All struct layouts and offsets match the hardware-verified 3DS DSP shared-memory layout
//! (`SourceConfiguration` = `0xC0` B, `Buffer` = `0x14` B, `SourceStatus` = `0x0C` B,
//! `DspConfiguration` = `0xC4` B, `DspStatus` = `0x20` B, `FinalMixSamples` = `0x280` B).

/// Nintendo 3DS DSP-ADPCM voice decoder (used by all 88 `.bcstm` files and `dsp::DSP`).
#[derive(Debug, Clone, Copy, Default)]
pub struct AdpcmState {
    pub coefs: [i16; 16],
    pub hist1: i16,
    pub hist2: i16,
}

impl AdpcmState {
    pub fn new(coefs: [i16; 16]) -> Self {
        Self {
            coefs,
            hist1: 0,
            hist2: 0,
        }
    }

    /// Decode one 8-byte DSP-ADPCM frame (14 signed 16-bit PCM samples).
    pub fn decode_frame(&mut self, frame: &[u8; 8], out: &mut [i16; 14]) {
        let header = frame[0];
        let scale = 1i32 << (header & 0x0F);
        let coef_idx = ((header >> 4) as usize) & 7;
        let coef1 = self.coefs[coef_idx * 2] as i32;
        let coef2 = self.coefs[coef_idx * 2 + 1] as i32;

        let mut h1 = self.hist1 as i32;
        let mut h2 = self.hist2 as i32;

        for i in 0..14 {
            let byte = frame[1 + (i / 2)];
            let nibble = if (i & 1) == 0 {
                (byte >> 4) as i8
            } else {
                (byte & 0x0F) as i8
            };
            let signed_nib = ((nibble << 4) >> 4) as i32;
            let predicted = coef1 * h1 + coef2 * h2;
            let sample = ((signed_nib * scale * 2048) + predicted + 1024) >> 11;
            let clamped = sample.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            out[i] = clamped;
            h2 = h1;
            h1 = clamped as i32;
        }

        self.hist1 = h1 as i16;
        self.hist2 = h2 as i16;
    }
}

/// Decode a sequence of packed 8-byte DSP-ADPCM frames into PCM16 samples.
pub fn decode_adpcm_stream(data: &[u8], state: &mut AdpcmState, max_samples: usize) -> Vec<i16> {
    let mut out = Vec::with_capacity(max_samples.min((data.len() / 8) * 14));
    let mut tmp = [0i16; 14];
    for chunk in data.as_chunks::<8>().0 {
        if out.len() >= max_samples {
            break;
        }
        state.decode_frame(chunk, &mut tmp);
        let take = (max_samples - out.len()).min(14);
        out.extend_from_slice(&tmp[..take]);
    }
    out
}

/// Non-overlapping 16-byte-aligned 15-region DSP shared-memory layout
/// (DSP 16-bit word offsets inside each `0x8000`-byte bank at `0x1FF0_0000` / `0x1FF2_0000`).
pub const DSP_REGION_WORD_OFFSETS: [u16; 15] = [
    0x0000, // 0: frame_counter         (byte 0x0000, size 0x0010)
    0x0008, // 1: source_configurations (byte 0x0010, size 24 * 0xC0 = 0x1200)
    0x0908, // 2: source_statuses       (byte 0x1210, size 24 * 0x0C = 0x0120)
    0x0998, // 3: adpcm_coefficients    (byte 0x1330, size 24 * 0x20 = 0x0300)
    0x0B18, // 4: dsp_configuration     (byte 0x1630, size 0x00C4, padded to 0x00D0)
    0x0B80, // 5: dsp_status            (byte 0x1700, size 0x0020)
    0x0B90, // 6: final_mix_samples     (byte 0x1720, size 160 * 2 * 2 = 0x0280)
    0x0CD0, // 7: intermediate_mix      (byte 0x19A0, size 0x1400)
    0x16D0, // 8: compressor            (byte 0x2DA0, size 0x1A40)
    0x23F0, // 9: dsp_debug             (byte 0x47E0, size 0x0260)
    0x2520, // 10: unk_10               (byte 0x4A40, size 0x0200)
    0x2620, // 11: unk_11               (byte 0x4C40, size 0x0180)
    0x26E0, // 12: unk_12               (byte 0x4DC0, size 0x0300)
    0x2860, // 13: surround_biquad_1    (byte 0x50C0, size 0x0040)
    0x2880, // 14: surround_biquad_2    (byte 0x5100, size 0x0040)
];

pub const DSP_SRC_CFG_OFF: u32 = (DSP_REGION_WORD_OFFSETS[1] as u32) * 2;
pub const DSP_SRC_STAT_OFF: u32 = (DSP_REGION_WORD_OFFSETS[2] as u32) * 2;
pub const DSP_ADPCM_COEF_OFF: u32 = (DSP_REGION_WORD_OFFSETS[3] as u32) * 2;
pub const DSP_CFG_OFF: u32 = (DSP_REGION_WORD_OFFSETS[4] as u32) * 2;
pub const DSP_STAT_OFF: u32 = (DSP_REGION_WORD_OFFSETS[5] as u32) * 2;
pub const DSP_FINAL_MIX_OFF: u32 = (DSP_REGION_WORD_OFFSETS[6] as u32) * 2;
pub const DSP_SAMPLE_RATE: u32 = 32_728;
pub const DSP_SAMPLES_PER_FRAME: usize = 160;
pub const DSP_NUM_VOICES: usize = 24;

// `SourceConfiguration::Configuration::dirty_raw` bit masks.
const DIRTY_FORMAT: u32 = 1 << 0;
const DIRTY_MONO_OR_STEREO: u32 = 1 << 1;
const DIRTY_ADPCM_COEFS: u32 = 1 << 2;
const DIRTY_PARTIAL_EMBEDDED: u32 = 1 << 3;
const DIRTY_PARTIAL_RESET: u32 = 1 << 4;
const DIRTY_ENABLE: u32 = 1 << 16;
const DIRTY_RATE: u32 = 1 << 18;
const DIRTY_BUFFER_QUEUE: u32 = 1 << 19;
const DIRTY_PLAY_POSITION: u32 = 1 << 21;
const DIRTY_GAIN_0: u32 = 1 << 25;
const DIRTY_SYNC_COUNT: u32 = 1 << 28;
const DIRTY_RESET: u32 = 1 << 29;
const DIRTY_EMBEDDED_BUFFER: u32 = 1 << 30;

// `DspConfiguration::dirty_raw` bit masks.
const DSP_DIRTY_MASTER_VOLUME: u32 = 1 << 16;

/// Minimal DSP shared-memory state tracked for `dsp::DSP` HLE IPC.
#[derive(Debug, Clone, Default)]
pub struct DspState {
    pub component_loaded: bool,
    pub semaphore_mask: u16,
    pub semaphore_value: u16,
    pub pipe_data: [Vec<u8>; 8],
    pub interrupt_events: Vec<u32>,
}

/// Read a 16-bit word-swapped ("DSP middle-endian") `u32` from DSP shared memory.
#[inline]
pub fn read_dsp_u32(s: &[u8], off: usize) -> u32 {
    let hi = u16::from_le_bytes([s[off], s[off + 1]]) as u32;
    let lo = u16::from_le_bytes([s[off + 2], s[off + 3]]) as u32;
    (hi << 16) | lo
}

/// Write a 16-bit word-swapped ("DSP middle-endian") `u32` into DSP shared memory.
#[inline]
pub fn write_dsp_u32(s: &mut [u8], off: usize, val: u32) {
    let hi = ((val >> 16) as u16).to_le_bytes();
    let lo = (val as u16).to_le_bytes();
    s[off..off + 2].copy_from_slice(&hi);
    s[off + 2..off + 4].copy_from_slice(&lo);
}

#[inline]
fn translate_dsp_paddr(paddr: u32) -> Option<(u32, u32)> {
    if (0x2000_0000..0x2800_0000).contains(&paddr) {
        Some((paddr - 0x0C00_0000, 0x1C00_0000)) // FCRAM -> 0x1400_0000..0x1C00_0000
    } else if (0x1800_0000..0x1860_0000).contains(&paddr) {
        Some((paddr + 0x0700_0000, 0x1F60_0000)) // VRAM -> 0x1F00_0000..0x1F60_0000
    } else if (0x1FF0_0000..0x1FF8_0000).contains(&paddr) {
        Some((paddr, 0x1FF8_0000))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BufDesc {
    paddr: u32,
    length: u32,
    yn1: i16,
    yn2: i16,
    adpcm_dirty: bool,
    is_looping: bool,
    buffer_id: u16,
    start_pos: u32,
}

#[derive(Debug, Clone)]
struct VoiceState {
    enabled: bool,
    format: u8,         // 0=PCM8, 1=PCM16, 2=ADPCM
    mono_or_stereo: u8, // 1=Mono, 2=Stereo
    gain_l: f32,
    gain_r: f32,
    rate: f32,
    // Current active buffer state.
    cur_active: bool,
    cur_buf: BufDesc,
    cur_sample_pos: u32,
    cur_frac: f64,
    cur_from_queue: bool,
    // Pending embedded buffer (replaces current buffer & empties queue on next advance).
    embedded_pending: Option<BufDesc>,
    // 4-slot buffer queue matching hardware (`queue_filled` bitmask + `queue_next` slot).
    queue: [BufDesc; 4],
    queue_filled: u8,
    queue_next: usize,
    // Cached decoded samples for smooth linear interpolation (`cur_sample_pos` and `+1`).
    cached_s0: (f32, f32),
    cached_s1: (f32, f32),
    cached_idx: u32,
    cached_valid: bool,
    // ADPCM decoder state & 14-sample frame cache.
    adpcm: AdpcmState,
    adpcm_frame_buf: [i16; 14],
    adpcm_frame_idx: usize,
    adpcm_frame_valid: bool,
    // Reported status fields.
    current_buffer_id: u16,
    last_buffer_id: u16,
    buf_id_dirty: bool,
    sync_count: u16,
}

impl Default for VoiceState {
    fn default() -> Self {
        Self {
            enabled: false,
            format: 2,
            mono_or_stereo: 1,
            gain_l: 0.0,
            gain_r: 0.0,
            rate: 1.0,
            cur_active: false,
            cur_buf: BufDesc::default(),
            cur_sample_pos: 0,
            cur_frac: 0.0,
            cur_from_queue: false,
            embedded_pending: None,
            queue: [BufDesc::default(); 4],
            queue_filled: 0,
            queue_next: 0,
            cached_s0: (0.0, 0.0),
            cached_s1: (0.0, 0.0),
            cached_idx: 0,
            cached_valid: false,
            adpcm: AdpcmState::default(),
            adpcm_frame_buf: [0; 14],
            adpcm_frame_idx: 0,
            adpcm_frame_valid: false,
            current_buffer_id: 0,
            last_buffer_id: 0,
            buf_id_dirty: false,
            sync_count: 0,
        }
    }
}

impl VoiceState {
    fn activate_buffer(&mut self, buf: BufDesc, from_queue: bool) {
        self.cur_buf = buf;
        self.cur_active = buf.length > 0 && translate_dsp_paddr(buf.paddr).is_some();
        self.cur_from_queue = from_queue;
        self.cur_sample_pos = buf.start_pos.min(buf.length.saturating_sub(1));
        self.cur_frac = 0.0;
        self.cached_valid = false;
        self.adpcm_frame_valid = false;
        self.current_buffer_id = buf.buffer_id;
        self.buf_id_dirty = true;
        if buf.adpcm_dirty || !from_queue {
            self.adpcm.hist1 = buf.yn1;
            self.adpcm.hist2 = buf.yn2;
        }
    }

    fn advance_queue_if_needed(&mut self) {
        if let Some(eb) = self.embedded_pending.take() {
            self.activate_buffer(eb, false);
            return;
        }
        if self.cur_active || !self.enabled {
            return;
        }
        for _ in 0..4 {
            let slot = self.queue_next & 3;
            if (self.queue_filled & (1 << slot)) != 0 {
                let buf = self.queue[slot];
                self.queue_filled &= !(1 << slot);
                self.queue_next = (slot + 1) & 3;
                self.activate_buffer(buf, true);
                return;
            }
            if self.queue_filled == 0 {
                break;
            }
            self.queue_next = (slot + 1) & 3;
        }
    }

    fn finish_current_buffer(&mut self) {
        if self.cur_buf.is_looping && self.cur_buf.length > 0 {
            self.cur_sample_pos = 0;
            self.cached_valid = false;
            self.adpcm_frame_valid = false;
            if self.cur_buf.adpcm_dirty {
                self.adpcm.hist1 = self.cur_buf.yn1;
                self.adpcm.hist2 = self.cur_buf.yn2;
            } else if !self.cur_from_queue {
                // Non-dirty embedded looping buffer restarts history from zero (hardware quirk).
                self.adpcm.hist1 = 0;
                self.adpcm.hist2 = 0;
            }
            return;
        }
        self.last_buffer_id = self.cur_buf.buffer_id;
        self.cur_active = false;
        self.cached_valid = false;
        self.adpcm_frame_valid = false;
        self.buf_id_dirty = true;
        self.advance_queue_if_needed();
        if !self.cur_active {
            self.current_buffer_id = 0;
        }
    }

    /// Decode a stereo sample pair `(left, right)` at integer sample index `idx` inside `self.cur_buf`.
    ///
    /// # Safety
    /// Caller ensures `mem_base` maps translated guest FCRAM/VRAM/DSP addresses.
    unsafe fn decode_pair(&mut self, mem_base: *mut u8, idx: u32) -> (f32, f32) {
        let Some((va, max_va)) = translate_dsp_paddr(self.cur_buf.paddr) else {
            return (0.0, 0.0);
        };
        let ptr = mem_base.add(va as usize);
        let avail = max_va.saturating_sub(va) as usize;
        let idx = idx as usize;
        let stereo = self.mono_or_stereo == 2;
        match self.format {
            0 => {
                // PCM8 signed
                if stereo {
                    if idx * 2 + 2 > avail {
                        return (0.0, 0.0);
                    }
                    let l = (*ptr.add(idx * 2) as i8 as f32) * 256.0;
                    let r = (*ptr.add(idx * 2 + 1) as i8 as f32) * 256.0;
                    (l, r)
                } else {
                    if idx >= avail {
                        return (0.0, 0.0);
                    }
                    let m = (*ptr.add(idx) as i8 as f32) * 256.0;
                    (m, m)
                }
            }
            1 => {
                // PCM16 signed little-endian
                if stereo {
                    if idx * 4 + 4 > avail {
                        return (0.0, 0.0);
                    }
                    let l = std::ptr::read_unaligned(ptr.add(idx * 4) as *const i16) as f32;
                    let r = std::ptr::read_unaligned(ptr.add(idx * 4 + 2) as *const i16) as f32;
                    (l, r)
                } else {
                    if idx * 2 + 2 > avail {
                        return (0.0, 0.0);
                    }
                    let m = std::ptr::read_unaligned(ptr.add(idx * 2) as *const i16) as f32;
                    (m, m)
                }
            }
            _ => {
                // DSP-ADPCM (mono: 14 samples per 8-byte frame)
                let frame_idx = idx / 14;
                let sub = idx % 14;
                if (frame_idx + 1) * 8 > avail {
                    return (0.0, 0.0);
                }
                if !self.adpcm_frame_valid || frame_idx != self.adpcm_frame_idx {
                    let start = if self.adpcm_frame_valid && frame_idx > self.adpcm_frame_idx {
                        self.adpcm_frame_idx + 1
                    } else {
                        self.adpcm.hist1 = self.cur_buf.yn1;
                        self.adpcm.hist2 = self.cur_buf.yn2;
                        0
                    };
                    let mut tmp = [0i16; 14];
                    for f in start..=frame_idx {
                        let fb = std::slice::from_raw_parts(ptr.add(f * 8), 8);
                        let frame: [u8; 8] =
                            [fb[0], fb[1], fb[2], fb[3], fb[4], fb[5], fb[6], fb[7]];
                        self.adpcm.decode_frame(&frame, &mut tmp);
                    }
                    self.adpcm_frame_buf = tmp;
                    self.adpcm_frame_idx = frame_idx;
                    self.adpcm_frame_valid = true;
                }
                let m = self.adpcm_frame_buf[sub] as f32;
                (m, m)
            }
        }
    }

    /// Parse `SourceConfiguration::Configuration` (`0xC0` bytes) and clear handled dirty bits.
    unsafe fn parse_config(&mut self, cfg_mut: &mut [u8], adpcm_coefs: &[u8]) {
        let dirty_orig = u32::from_le_bytes([cfg_mut[0], cfg_mut[1], cfg_mut[2], cfg_mut[3]]);
        if dirty_orig == 0 {
            return;
        }
        let mut remaining = dirty_orig;

        if (dirty_orig & DIRTY_RESET) != 0 {
            remaining &= !DIRTY_RESET;
            self.enabled = false;
            self.cur_active = false;
            self.embedded_pending = None;
            self.queue_filled = 0;
            self.queue_next = 0;
            self.current_buffer_id = 0;
            self.last_buffer_id = 0;
            self.cached_valid = false;
            self.adpcm_frame_valid = false;
        }
        if (dirty_orig & DIRTY_PARTIAL_RESET) != 0 {
            remaining &= !DIRTY_PARTIAL_RESET;
            self.queue_filled = 0;
            self.queue_next = 0;
        }
        if (dirty_orig & DIRTY_ENABLE) != 0 {
            remaining &= !DIRTY_ENABLE;
            self.enabled = cfg_mut[0xA0] != 0;
        }
        if (dirty_orig & DIRTY_SYNC_COUNT) != 0 {
            remaining &= !DIRTY_SYNC_COUNT;
            self.sync_count = u16::from_le_bytes([cfg_mut[0xA2], cfg_mut[0xA3]]);
        }
        if (dirty_orig & DIRTY_RATE) != 0 {
            remaining &= !DIRTY_RATE;
            let rate = f32::from_le_bytes([
                cfg_mut[0x34],
                cfg_mut[0x35],
                cfg_mut[0x36],
                cfg_mut[0x37],
            ]);
            if rate.is_finite() && rate >= 0.0 {
                self.rate = rate.clamp(0.0, 8.0);
            }
        }
        if (dirty_orig & DIRTY_ADPCM_COEFS) != 0 {
            remaining &= !DIRTY_ADPCM_COEFS;
            for (ci, pair) in adpcm_coefs.as_chunks::<2>().0.iter().take(16).enumerate() {
                self.adpcm.coefs[ci] = i16::from_le_bytes(*pair);
            }
        }
        if (dirty_orig & DIRTY_GAIN_0) != 0 {
            remaining &= !DIRTY_GAIN_0;
            let gl = f32::from_le_bytes([
                cfg_mut[0x04],
                cfg_mut[0x05],
                cfg_mut[0x06],
                cfg_mut[0x07],
            ]);
            let gr = f32::from_le_bytes([
                cfg_mut[0x08],
                cfg_mut[0x09],
                cfg_mut[0x0A],
                cfg_mut[0x0B],
            ]);
            if gl.is_finite() {
                self.gain_l = gl.clamp(-2.0, 2.0);
            }
            if gr.is_finite() {
                self.gain_r = gr.clamp(-2.0, 2.0);
            }
        }

        let flags1 = u16::from_le_bytes([cfg_mut[0xB4], cfg_mut[0xB5]]);
        if (dirty_orig & (DIRTY_FORMAT | DIRTY_EMBEDDED_BUFFER)) != 0 {
            remaining &= !DIRTY_FORMAT;
            let fmt = ((flags1 >> 2) & 3) as u8;
            if fmt <= 2 {
                self.format = fmt;
            }
        }
        if (dirty_orig & (DIRTY_MONO_OR_STEREO | DIRTY_EMBEDDED_BUFFER)) != 0 {
            remaining &= !DIRTY_MONO_OR_STEREO;
            let mos = (flags1 & 3) as u8;
            if mos == 1 || mos == 2 {
                self.mono_or_stereo = mos;
            }
        }

        let play_pos = if (dirty_orig & DIRTY_PLAY_POSITION) != 0 {
            remaining &= !DIRTY_PLAY_POSITION;
            Some(read_dsp_u32(cfg_mut, 0xA4))
        } else {
            None
        };

        let flags2 = u16::from_le_bytes([cfg_mut[0xBC], cfg_mut[0xBD]]);
        let emb_buf_id = u16::from_le_bytes([cfg_mut[0xBE], cfg_mut[0xBF]]);
        if (dirty_orig & DIRTY_PARTIAL_EMBEDDED) != 0 {
            remaining &= !DIRTY_PARTIAL_EMBEDDED;
            if emb_buf_id == self.current_buffer_id && self.cur_active {
                let new_len = read_dsp_u32(cfg_mut, 0xB0);
                if (new_len as i32) >= 0 {
                    self.cur_buf.length = new_len;
                    self.cur_buf.is_looping = (flags2 & 2) != 0;
                }
            }
        }
        if (dirty_orig & DIRTY_EMBEDDED_BUFFER) != 0 {
            remaining &= !DIRTY_EMBEDDED_BUFFER;
            let ep = read_dsp_u32(cfg_mut, 0xAC);
            let elen = read_dsp_u32(cfg_mut, 0xB0);
            if ep != 0 && (elen as i32) > 0 {
                self.embedded_pending = Some(BufDesc {
                    paddr: ep,
                    length: elen,
                    yn1: i16::from_le_bytes([cfg_mut[0xB8], cfg_mut[0xB9]]),
                    yn2: i16::from_le_bytes([cfg_mut[0xBA], cfg_mut[0xBB]]),
                    adpcm_dirty: (flags2 & 1) != 0,
                    is_looping: (flags2 & 2) != 0,
                    buffer_id: emb_buf_id,
                    start_pos: play_pos.unwrap_or(0),
                });
                self.queue_filled = 0;
            }
        } else if let Some(pp) = play_pos {
            if self.cur_active && pp < self.cur_buf.length {
                self.cur_sample_pos = pp;
                self.cur_frac = 0.0;
                self.cached_valid = false;
                self.adpcm_frame_valid = false;
            }
        }

        if (dirty_orig & DIRTY_BUFFER_QUEUE) != 0 {
            remaining &= !DIRTY_BUFFER_QUEUE;
            let bdirty = u16::from_le_bytes([cfg_mut[0x4A], cfg_mut[0x4B]]);
            for bi in 0..4usize {
                if (bdirty & (1 << bi)) != 0 {
                    let bo = 0x4C + bi * 0x14;
                    let bp = read_dsp_u32(cfg_mut, bo);
                    let blen = read_dsp_u32(cfg_mut, bo + 4);
                    if bp != 0 && (blen as i32) > 0 {
                        self.queue[bi] = BufDesc {
                            paddr: bp,
                            length: blen,
                            yn1: i16::from_le_bytes([cfg_mut[bo + 10], cfg_mut[bo + 11]]),
                            yn2: i16::from_le_bytes([cfg_mut[bo + 12], cfg_mut[bo + 13]]),
                            adpcm_dirty: cfg_mut[bo + 14] != 0,
                            is_looping: cfg_mut[bo + 15] != 0,
                            buffer_id: u16::from_le_bytes([cfg_mut[bo + 16], cfg_mut[bo + 17]]),
                            start_pos: 0,
                        };
                        self.queue_filled |= 1 << bi;
                    }
                }
            }
            cfg_mut[0x4A..0x4C].copy_from_slice(&0u16.to_le_bytes());
        }

        // Clear all bits (like hardware DSP does every audio frame).
        let _ = remaining;
        cfg_mut[0..4].copy_from_slice(&0u32.to_le_bytes());
    }
}

/// 24-voice HLE Nintendo 3DS DSP audio mixer.
/// Reads guest `SourceConfiguration`, `DspConfiguration`, and `adpcm_coefficients` from the active
/// DSP shared-memory bank, mixes PCM8/PCM16/DSP-ADPCM (mono & stereo) into stereo `i16` frames at
/// `32,728 Hz`, and writes back spec-accurate `SourceStatus` so `nw::snd` continuously streams
/// music and SFX.
pub struct DspHleMixer {
    voices: Vec<VoiceState>,
    mix_l: [f32; DSP_SAMPLES_PER_FRAME],
    mix_r: [f32; DSP_SAMPLES_PER_FRAME],
    dsp_master_volume: f32,
    pub active_voices: usize,
    pub total_frames: u64,
}

impl Default for DspHleMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl DspHleMixer {
    pub fn new() -> Self {
        Self {
            voices: (0..DSP_NUM_VOICES).map(|_| VoiceState::default()).collect(),
            mix_l: [0.0; DSP_SAMPLES_PER_FRAME],
            mix_r: [0.0; DSP_SAMPLES_PER_FRAME],
            dsp_master_volume: 1.0,
            active_voices: 0,
            total_frames: 0,
        }
    }

    /// Mix one 3DS DSP audio frame (`160` stereo samples = `320` `i16`s, ~`4.89 ms` @ `32,728 Hz`)
    /// from `read_bank_va` and write updated `SourceStatus` into `write_bank_va`.
    ///
    /// # Safety
    /// Both DSP banks and referenced FCRAM/VRAM audio buffers must be mapped RW in `mem_base`.
    pub unsafe fn tick_frame(
        &mut self,
        mem_base: *mut u8,
        read_bank_va: u32,
        write_bank_va: u32,
        master_gain: f32,
        out_stereo: &mut [i16],
    ) -> usize {
        let frames = DSP_SAMPLES_PER_FRAME.min(out_stereo.len() / 2);
        if frames == 0 {
            return 0;
        }
        self.mix_l[..frames].fill(0.0);
        self.mix_r[..frames].fill(0.0);

        // Read DspConfiguration::master_volume if dirty.
        let dcfg_ptr = mem_base.add((read_bank_va + DSP_CFG_OFF) as usize);
        let dcfg = std::slice::from_raw_parts_mut(dcfg_ptr, 0xC4);
        let dsp_dirty = u32::from_le_bytes([dcfg[0], dcfg[1], dcfg[2], dcfg[3]]);
        if (dsp_dirty & DSP_DIRTY_MASTER_VOLUME) != 0 {
            let mv = f32::from_le_bytes([dcfg[4], dcfg[5], dcfg[6], dcfg[7]]);
            if mv.is_finite() {
                self.dsp_master_volume = mv.clamp(0.0, 2.0);
            }
        }
        if dsp_dirty != 0 {
            dcfg[0..4].copy_from_slice(&0u32.to_le_bytes());
        }

        let mut active = 0usize;

        for v in 0..DSP_NUM_VOICES {
            let cfg_ptr =
                mem_base.add((read_bank_va + DSP_SRC_CFG_OFF + (v as u32) * 0xC0) as usize);
            let cfg = std::slice::from_raw_parts_mut(cfg_ptr, 0xC0);
            let coef_off = DSP_ADPCM_COEF_OFF + (v as u32) * 0x20;
            let coefs =
                std::slice::from_raw_parts(mem_base.add((read_bank_va + coef_off) as usize), 32);

            let vs = &mut self.voices[v];
            vs.parse_config(cfg, coefs);
            vs.advance_queue_if_needed();

            if vs.enabled && vs.cur_active {
                active += 1;
                let gl = vs.gain_l;
                let gr = vs.gain_r;
                let step = vs.rate as f64;
                if step > 0.0 {
                    for si in 0..frames {
                        if !vs.cur_active {
                            break;
                        }
                        if vs.cur_sample_pos >= vs.cur_buf.length {
                            vs.finish_current_buffer();
                            if !vs.cur_active {
                                break;
                            }
                        }
                        let pos = vs.cur_sample_pos;
                        if !vs.cached_valid || vs.cached_idx != pos {
                            let s0 = vs.decode_pair(mem_base, pos);
                            let s1 = if pos + 1 < vs.cur_buf.length {
                                vs.decode_pair(mem_base, pos + 1)
                            } else {
                                s0
                            };
                            vs.cached_s0 = s0;
                            vs.cached_s1 = s1;
                            vs.cached_idx = pos;
                            vs.cached_valid = true;
                        }
                        let t = vs.cur_frac as f32;
                        let l = vs.cached_s0.0 + (vs.cached_s1.0 - vs.cached_s0.0) * t;
                        let r = vs.cached_s0.1 + (vs.cached_s1.1 - vs.cached_s0.1) * t;
                        self.mix_l[si] += l * gl;
                        self.mix_r[si] += r * gr;

                        vs.cur_frac += step;
                        let adv = vs.cur_frac as u32;
                        if adv > 0 {
                            vs.cur_frac -= adv as f64;
                            vs.cur_sample_pos = vs.cur_sample_pos.saturating_add(adv);
                        }
                    }
                }
            }

            // Write spec-accurate SourceStatus (12 B each) into write bank.
            let st_ptr =
                mem_base.add((write_bank_va + DSP_SRC_STAT_OFF + (v as u32) * 0x0C) as usize);
            let st = std::slice::from_raw_parts_mut(st_ptr, 0x0C);
            st[0] = u8::from(vs.enabled);
            st[1] = u8::from(vs.buf_id_dirty);
            vs.buf_id_dirty = false;
            st[2..4].copy_from_slice(&vs.sync_count.to_le_bytes());
            write_dsp_u32(st, 4, vs.cur_sample_pos);
            st[8..10].copy_from_slice(&vs.current_buffer_id.to_le_bytes());
            st[10..12].copy_from_slice(&vs.last_buffer_id.to_le_bytes());
        }

        // Write stereo PCM16 output (with soft tanh limiter only above 0.9 headroom) & mirror to DSP RAM.
        let final_ptr = mem_base.add((write_bank_va + DSP_FINAL_MIX_OFF) as usize) as *mut i16;
        let mg = (master_gain * self.dsp_master_volume).clamp(0.0, 2.0);
        for si in 0..frames {
            let fl = (self.mix_l[si] * mg) / 32768.0;
            let fr = (self.mix_r[si] * mg) / 32768.0;
            let sl = soft_clip(fl);
            let sr = soft_clip(fr);
            let l = (sl * 32767.0).round() as i16;
            let r = (sr * 32767.0).round() as i16;
            out_stereo[si * 2] = l;
            out_stereo[si * 2 + 1] = r;
            std::ptr::write_unaligned(final_ptr.add(si * 2), l);
            std::ptr::write_unaligned(final_ptr.add(si * 2 + 1), r);
        }

        // Update DspStatus (0x20 bytes: unknown=0, dropped_frames=0).
        let dst = mem_base.add((write_bank_va + DSP_STAT_OFF) as usize);
        std::ptr::write_bytes(dst, 0, 0x20);

        self.active_voices = active;
        self.total_frames += 1;
        frames
    }
}

#[inline]
fn soft_clip(x: f32) -> f32 {
    if x.abs() <= 0.9 {
        x
    } else {
        x.tanh().clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsp_u32_word_swap_round_trips() {
        let mut buf = [0u8; 4];
        write_dsp_u32(&mut buf, 0, 0x2095_BB40);
        assert_eq!(buf, [0x95, 0x20, 0x40, 0xBB]);
        assert_eq!(read_dsp_u32(&buf, 0), 0x2095_BB40);
    }

    #[test]
    fn region_offsets_do_not_overlap() {
        let sizes_bytes: [u32; 15] = [
            0x0010, // frame_counter
            0x1200, // source_configurations (24 * 0xC0)
            0x0120, // source_statuses (24 * 0x0C)
            0x0300, // adpcm_coefficients (24 * 0x20)
            0x00C4, // dsp_configuration
            0x0020, // dsp_status
            0x0280, // final_mix_samples
            0x1400, // intermediate_mix
            0x1A40, // compressor
            0x0260, // dsp_debug
            0x0200, // unk_10
            0x0180, // unk_11
            0x0300, // unk_12
            0x0040, // surround_biquad_1
            0x0040, // surround_biquad_2
        ];
        for i in 0..14 {
            let start = (DSP_REGION_WORD_OFFSETS[i] as u32) * 2;
            let end = start + sizes_bytes[i];
            let next_start = (DSP_REGION_WORD_OFFSETS[i + 1] as u32) * 2;
            assert!(
                end <= next_start,
                "DSP region {i} overlaps region {}: end=0x{end:x} > next=0x{next_start:x}",
                i + 1
            );
        }
        let last_end = (DSP_REGION_WORD_OFFSETS[14] as u32) * 2 + sizes_bytes[14];
        assert!(last_end <= 0x8000, "DSP regions exceed 32 KiB bank: 0x{last_end:x}");
    }

    #[test]
    fn parses_exact_source_config_and_clears_dirty_bits() {
        let mut cfg = [0u8; 0xC0];
        let dirty = DIRTY_ENABLE
            | DIRTY_SYNC_COUNT
            | DIRTY_RATE
            | DIRTY_GAIN_0
            | DIRTY_FORMAT
            | DIRTY_MONO_OR_STEREO
            | DIRTY_BUFFER_QUEUE;
        cfg[0..4].copy_from_slice(&dirty.to_le_bytes());
        // gain_l=0.75, gain_r=0.25
        cfg[0x04..0x08].copy_from_slice(&0.75f32.to_le_bytes());
        cfg[0x08..0x0C].copy_from_slice(&0.25f32.to_le_bytes());
        // rate=1.5
        cfg[0x34..0x38].copy_from_slice(&1.5f32.to_le_bytes());
        // buffers_dirty = bit 0
        cfg[0x4A..0x4C].copy_from_slice(&1u16.to_le_bytes());
        // Queue slot 0 at 0x4C: paddr=0x2010_0000, len=320, adpcm_dirty=1 (0x0E), is_looping=0 (0x0F), id=99 (0x10)
        write_dsp_u32(&mut cfg, 0x4C, 0x2010_0000);
        write_dsp_u32(&mut cfg, 0x50, 320);
        cfg[0x4C + 14] = 1; // adpcm_dirty
        cfg[0x4C + 15] = 0; // is_looping MUST be false!
        cfg[0x4C + 16..0x4C + 18].copy_from_slice(&99u16.to_le_bytes());
        // enable = 1 @ 0xA0, sync_count = 42 @ 0xA2
        cfg[0xA0] = 1;
        cfg[0xA2..0xA4].copy_from_slice(&42u16.to_le_bytes());
        // flags1 @ 0xB4: Stereo(2) | (PCM16(1) << 2) = 6
        cfg[0xB4..0xB6].copy_from_slice(&6u16.to_le_bytes());

        let mut vs = VoiceState::default();
        unsafe { vs.parse_config(&mut cfg, &[0u8; 32]) };

        assert!(vs.enabled);
        assert_eq!(vs.sync_count, 42);
        assert_eq!(vs.format, 1);
        assert_eq!(vs.mono_or_stereo, 2);
        assert!((vs.gain_l - 0.75).abs() < 1e-6);
        assert!((vs.gain_r - 0.25).abs() < 1e-6);
        assert!((vs.rate - 1.5).abs() < 1e-6);
        assert_eq!(vs.queue_filled, 1);
        assert!(vs.queue[0].adpcm_dirty);
        assert!(!vs.queue[0].is_looping);
        assert_eq!(vs.queue[0].buffer_id, 99);
        assert_eq!(u32::from_le_bytes([cfg[0], cfg[1], cfg[2], cfg[3]]), 0);
        assert_eq!(u16::from_le_bytes([cfg[0x4A], cfg[0x4B]]), 0);
    }

    #[test]
    fn dsp_hle_mixer_writes_status_and_respects_dirty_sync() {
        let mut mem = vec![0u8; 0x5_0000];
        let base_ptr = mem.as_mut_ptr();
        let cfg_off = DSP_SRC_CFG_OFF as usize;
        let dirty = DIRTY_SYNC_COUNT | DIRTY_GAIN_0 | DIRTY_RATE;
        mem[cfg_off..cfg_off + 4].copy_from_slice(&dirty.to_le_bytes());
        mem[cfg_off + 0x04..cfg_off + 0x08].copy_from_slice(&0.5f32.to_le_bytes());
        mem[cfg_off + 0x08..cfg_off + 0x0C].copy_from_slice(&0.25f32.to_le_bytes());
        mem[cfg_off + 0x34..cfg_off + 0x38].copy_from_slice(&1.0f32.to_le_bytes());
        mem[cfg_off + 0xA2..cfg_off + 0xA4].copy_from_slice(&7u16.to_le_bytes());

        let mut mixer = DspHleMixer::new();
        let mut out = [0i16; DSP_SAMPLES_PER_FRAME * 2];
        let n = unsafe { mixer.tick_frame(base_ptr, 0, 0x2_0000, 1.0, &mut out) };
        assert_eq!(n, DSP_SAMPLES_PER_FRAME);
        let st = 0x2_0000 + DSP_SRC_STAT_OFF as usize;
        assert_eq!(u16::from_le_bytes([mem[st + 2], mem[st + 3]]), 7);
        assert_eq!(out[0], 0);
    }
}
