//! SDL2 stereo PCM16 audio output queue for the HLE `dsp::DSP` mixer.

use sdl2::audio::{AudioQueue, AudioSpecDesired};

pub const AUDIO_SAMPLE_RATE: i32 = 32_728;
pub const AUDIO_CHANNELS: u8 = 2;
/// Cap buffered audio to ~150 ms so latency stays tight without underrun clicks.
const MAX_QUEUED_BYTES: u32 = (AUDIO_SAMPLE_RATE as u32) * (AUDIO_CHANNELS as u32) * 2 * 15 / 100;

pub struct SdlAudioOut {
    queue: Option<AudioQueue<i16>>,
}

// SDL2 AudioQueue is safe to hold behind a mutex / on the dedicated audio/window thread.
unsafe impl Send for SdlAudioOut {}

impl SdlAudioOut {
    /// Open the default audio device (PipeWire/Pulse/ALSA/WASAPI/CoreAudio) at `32,728 Hz` stereo `i16`.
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
                // Pre-prime ~30 ms of silence so playback starts cleanly without an initial click.
                let prime = vec![0i16; (AUDIO_SAMPLE_RATE as usize * 3 / 100) * 2];
                let _ = q.queue_audio(&prime);
                q.resume();
                eprintln!(
                    "[audio] opened {} Hz {}ch PCM16 ({})",
                    q.spec().freq,
                    q.spec().channels,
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

    /// Push interleaved stereo `i16` samples, dropping excess frames only if latency exceeds ~150 ms.
    pub fn push(&self, samples: &[i16]) {
        let Some(q) = self.queue.as_ref() else {
            return;
        };
        if samples.is_empty() || q.size() > MAX_QUEUED_BYTES {
            return;
        }
        let _ = q.queue_audio(samples);
    }

    pub fn queued_bytes(&self) -> u32 {
        self.queue.as_ref().map(|q| q.size()).unwrap_or(0)
    }

    pub fn is_active(&self) -> bool {
        self.queue.is_some()
    }
}
