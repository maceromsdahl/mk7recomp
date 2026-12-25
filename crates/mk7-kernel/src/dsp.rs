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
    for chunk in data.chunks_exact(8) {
        if out.len() >= max_samples {
            break;
        }
        let frame: [u8; 8] = [
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ];
        state.decode_frame(&frame, &mut tmp);
        let take = (max_samples - out.len()).min(14);
        out.extend_from_slice(&tmp[..take]);
    }
    out
}

/// Minimal DSP shared-memory state tracked for `dsp::DSP` HLE IPC.
#[derive(Debug, Clone, Default)]
pub struct DspState {
    pub component_loaded: bool,
    pub semaphore_mask: u16,
    pub semaphore_value: u16,
    pub pipe_data: [Vec<u8>; 8],
    pub interrupt_events: Vec<u32>,
}
