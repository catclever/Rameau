import type {
  ChordVoicingResponse,
  FretboardVoicingResponse,
  PianoVoicingResponse,
} from "../api/types";

let sharedAudioCtx: AudioContext | null = null;

function getAudioContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
  if (!AudioCtx) return null;
  if (!sharedAudioCtx || sharedAudioCtx.state === "closed") {
    sharedAudioCtx = new AudioCtx();
  }
  if (sharedAudioCtx.state === "suspended") {
    void sharedAudioCtx.resume();
  }
  return sharedAudioCtx;
}

const NOTE_OFFSETS: Record<string, number> = {
  C: 0,
  "C#": 1,
  Db: 1,
  D: 2,
  "D#": 3,
  Eb: 3,
  E: 4,
  Fb: 4,
  "E#": 5,
  F: 5,
  "F#": 6,
  Gb: 6,
  G: 7,
  "G#": 8,
  Ab: 8,
  A: 9,
  "A#": 10,
  Bb: 10,
  B: 11,
  Cb: 11,
  "B#": 0,
};

export function noteNameToMidi(noteName: string): number | null {
  const match = /^([A-Ga-g])([#b]?)(-?\d+)$/.exec(noteName.trim());
  if (!match) return null;
  const letter = match[1].toUpperCase();
  const acc = match[2];
  const octave = Number.parseInt(match[3], 10);
  const offset = NOTE_OFFSETS[`${letter}${acc}`];
  if (offset === undefined || Number.isNaN(octave)) return null;
  return (octave + 1) * 12 + offset;
}

export function midiToFrequency(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

export function extractFretboardMidiNotes(
  voicing: FretboardVoicingResponse,
): number[] {
  const notes: number[] = [];
  for (let i = 0; i < voicing.frets.length; i += 1) {
    const fret = voicing.frets[i];
    if (fret === null || fret === undefined) continue;
    const openName = voicing.tuning[i];
    if (!openName) continue;
    const openMidi = noteNameToMidi(openName);
    if (openMidi === null) continue;
    notes.push(openMidi + fret);
  }
  return notes;
}

export function extractVoicingMidiNotes(
  voicing: ChordVoicingResponse,
  preferredInstrument: "guitar" | "ukulele" | "piano",
): { midiNotes: number[]; strumMs: number } {
  if (preferredInstrument === "guitar" && voicing.guitar) {
    const notes = extractFretboardMidiNotes(voicing.guitar);
    if (notes.length > 0) return { midiNotes: notes, strumMs: 28 };
  }
  if (preferredInstrument === "ukulele" && voicing.ukulele) {
    const notes = extractFretboardMidiNotes(voicing.ukulele);
    if (notes.length > 0) return { midiNotes: notes, strumMs: 26 };
  }
  if (preferredInstrument === "piano" && voicing.piano) {
    if (voicing.piano.midi_notes.length > 0) {
      return { midiNotes: voicing.piano.midi_notes, strumMs: 14 };
    }
  }

  // Fallback chain across available instruments
  if (voicing.piano?.midi_notes.length) {
    return { midiNotes: voicing.piano.midi_notes, strumMs: 14 };
  }
  if (voicing.guitar) {
    const notes = extractFretboardMidiNotes(voicing.guitar);
    if (notes.length > 0) return { midiNotes: notes, strumMs: 28 };
  }
  if (voicing.ukulele) {
    const notes = extractFretboardMidiNotes(voicing.ukulele);
    if (notes.length > 0) return { midiNotes: notes, strumMs: 26 };
  }
  return { midiNotes: [], strumMs: 20 };
}

export function playMidiChord(
  midiNotes: number[],
  options?: { strumMs?: number; durationSec?: number },
): void {
  if (midiNotes.length === 0) return;
  const ctx = getAudioContext();
  if (!ctx) return;

  const strumSec = (options?.strumMs ?? 24) / 1000;
  const durationSec = options?.durationSec ?? 1.45;
  const now = ctx.currentTime + 0.01;

  const masterGain = ctx.createGain();
  masterGain.gain.setValueAtTime(0.38 / Math.max(1, Math.sqrt(midiNotes.length)), now);

  const compressor = ctx.createDynamicsCompressor();
  compressor.threshold.setValueAtTime(-16, now);
  compressor.knee.setValueAtTime(12, now);
  compressor.ratio.setValueAtTime(4, now);
  masterGain.connect(compressor);
  compressor.connect(ctx.destination);

  midiNotes.forEach((midi, idx) => {
    const startTime = now + idx * strumSec;
    const freq = midiToFrequency(midi);

    // Warm electric-piano / plucked-string blend: fundamental triangle + soft harmonic sine
    const oscFund = ctx.createOscillator();
    oscFund.type = "triangle";
    oscFund.frequency.setValueAtTime(freq, startTime);

    const oscHarm = ctx.createOscillator();
    oscHarm.type = "sine";
    oscHarm.frequency.setValueAtTime(freq * 2, startTime);

    const harmGain = ctx.createGain();
    harmGain.gain.setValueAtTime(0.18, startTime);
    harmGain.gain.exponentialRampToValueAtTime(0.02, startTime + 0.35);

    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(Math.min(4800, freq * 6.5), startTime);
    filter.frequency.exponentialRampToValueAtTime(
      Math.max(420, freq * 2.1),
      startTime + durationSec * 0.85,
    );

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, startTime);
    env.gain.linearRampToValueAtTime(0.88, startTime + 0.012);
    env.gain.exponentialRampToValueAtTime(0.28, startTime + 0.24);
    env.gain.exponentialRampToValueAtTime(0.0001, startTime + durationSec);

    oscFund.connect(filter);
    oscHarm.connect(harmGain);
    harmGain.connect(filter);
    filter.connect(env);
    env.connect(masterGain);

    oscFund.start(startTime);
    oscHarm.start(startTime);
    oscFund.stop(startTime + durationSec + 0.05);
    oscHarm.stop(startTime + durationSec + 0.05);
  });
}

export function playVoicing(
  voicing: ChordVoicingResponse,
  instrument: "guitar" | "ukulele" | "piano",
): void {
  const { midiNotes, strumMs } = extractVoicingMidiNotes(voicing, instrument);
  playMidiChord(midiNotes, { strumMs });
}

export function playPianoVoicing(voicing: PianoVoicingResponse): void {
  playMidiChord(voicing.midi_notes, { strumMs: 14 });
}
