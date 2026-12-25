//! SDL2 stereo PCM16 audio output queue for the HLE `dsp::DSP` mixer.

use sdl2::audio::{AudioQueue, AudioSpecDesired};

pub const AUDIO_SAMPLE_RATE: i32 = 32_728;
pub const AUDIO_CHANNELS: u8 = 2;
/// Cap buffered audio to ~120 ms so latency never drifts behind live gameplay.
const MAX_QUEUED_BYTES: u32 = (AUDIO_SAMPLE_RATE as u32) * (AUDIO_CHANNELS as u32) * 2 * 12 / 100;

pub struct SdlAudioOut {
    queue: Option<AudioQueue<i16>>,
}

// SDL2 AudioQueue is safe to hold behind a mutex / on the dedicated audio/window thread.
unsafe impl Send for SdlAudioOut {}

impl SdlAudioOut {
    /// Open the default Linux audio device (PipeWire/Pulse/ALSA) at `32,728 Hz` stereo `i16`.
    /// Falls back gracefully to a silent stub if no audio device is available.
    pub fn open(sdl: &sdl2::Sdl) -> Self {
        let Ok(audio) = sdl.audio() else {
            eprintln!("[audio] SDL2 audio subsystem unavailable; running muted");
            return Self { queue: None };
        };
        let desired = AudioSpecDesired {
            freq: Some(AUDIO_SAMPLE_RATE),
            channels: Some(AUDIO_CHANNELS),
            samples: Some(512),
        };
        match audio.open_queue::<i16, _>(None, &desired) {
            Ok(q) => {
                q.resume();
                eprintln!(
                    "[audio] opened {} Hz stereo PCM16 ({})",
                    q.spec().freq,
                    audio.current_audio_driver()
                );
                Self { queue: Some(q) }
            }
            Err(e) => {
                eprintln!("[audio] failed to open audio device ({e}); running muted");
                Self { queue: None }
            }
        }
    }

    /// Push interleaved stereo `i16` samples, dropping excess frames only if latency exceeds ~120 ms.
    pub fn push(&self, samples: &[i16]) {
        let Some(q) = self.queue.as_ref() else {
            return;
        };
        if samples.is_empty() || q.size() > MAX_QUEUED_BYTES {
            return;
        }
        let _ = q.queue_audio(samples);
    }

    pub fn is_active(&self) -> bool {
        self.queue.is_some()
    }
}
