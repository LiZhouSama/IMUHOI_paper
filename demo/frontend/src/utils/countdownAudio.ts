const MUTE_STORAGE_KEY = 'imuhoi_countdown_audio_muted';

let sharedAudioCtx: AudioContext | null = null;
let audioMuted = false;

try {
  audioMuted = window.localStorage.getItem(MUTE_STORAGE_KEY) === '1';
} catch {
  audioMuted = false;
}

export function isCountdownAudioMuted(): boolean {
  return audioMuted;
}

export function setCountdownAudioMuted(muted: boolean): void {
  audioMuted = Boolean(muted);
  try {
    window.localStorage.setItem(MUTE_STORAGE_KEY, audioMuted ? '1' : '0');
  } catch {
    // ignore storage restriction
  }
}

function getAudioContext(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  const Ctor =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
  if (!Ctor) return null;

  try {
    if (!sharedAudioCtx) {
      sharedAudioCtx = new Ctor();
    }
    if (sharedAudioCtx.state === 'suspended') {
      void sharedAudioCtx.resume().catch(() => {});
    }
    return sharedAudioCtx;
  } catch {
    return null;
  }
}

function playTone(
  freqHz: number,
  durationMs: number,
  options?: {
    type?: OscillatorType;
    gain?: number;
    delayMs?: number;
  }
): void {
  if (audioMuted) return;
  const ctx = getAudioContext();
  if (!ctx) return;

  try {
    const startAt = ctx.currentTime + (options?.delayMs ?? 0) * 0.001;
    const durS = Math.max(0.02, durationMs * 0.001);
    const peakGain = options?.gain ?? 0.2;

    const osc = ctx.createOscillator();
    const gainNode = ctx.createGain();

    osc.type = options?.type ?? 'sine';
    osc.frequency.setValueAtTime(freqHz, startAt);

    // Smooth micro-attack and exponential release prevents speaker clicks
    gainNode.gain.setValueAtTime(0.0001, startAt);
    gainNode.gain.linearRampToValueAtTime(peakGain, startAt + 0.008);
    gainNode.gain.exponentialRampToValueAtTime(0.0001, startAt + durS);

    osc.connect(gainNode);
    gainNode.connect(ctx.destination);

    osc.start(startAt);
    osc.stop(startAt + durS + 0.015);
  } catch {
    // Safely ignore autoplay or Web Audio errors
  }
}

/** Crisp 660 Hz, 90 ms countdown tick beep */
export function playTickBeep(): void {
  playTone(660, 90, { type: 'sine', gain: 0.18 });
}

/** Bright 980 Hz, 180 ms "HOLD STILL / START NOW" beep */
export function playStartBeep(): void {
  playTone(980, 180, { type: 'sine', gain: 0.24 });
}

/** Pleasant 2-note 880 -> 1320 Hz completion chime */
export function playDoneChime(): void {
  playTone(880, 120, { type: 'sine', gain: 0.2, delayMs: 0 });
  playTone(1320, 220, { type: 'sine', gain: 0.22, delayMs: 115 });
}

/** Low 240 Hz, 220 ms error tone */
export function playErrorBeep(): void {
  playTone(240, 220, { type: 'triangle', gain: 0.24 });
}
