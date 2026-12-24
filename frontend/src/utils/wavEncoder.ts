export const TARGET_WAV_SAMPLE_RATE = 16000;

export interface MicrophoneSupportStatus {
  supported: boolean;
  reason?: "insecure_context" | "unsupported_api";
  message?: string;
}

export interface MicrophoneRecorderController {
  start: () => Promise<void>;
  stop: (fileName?: string) => Promise<File>;
  cancel: () => void;
}

export interface MicrophoneRecorderOptions {
  onLevel?: (rms: number) => void;
  onError?: (err: Error) => void;
}

function getAudioContextConstructor(): typeof AudioContext | null {
  if (typeof window === "undefined") return null;
  const ctor =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
  return ctor ?? null;
}

export function isMicrophoneCaptureSupported(): MicrophoneSupportStatus {
  if (typeof window === "undefined") {
    return {
      supported: false,
      reason: "unsupported_api",
      message: "当前运行环境不支持浏览器录音。",
    };
  }
  if (!window.isSecureContext) {
    return {
      supported: false,
      reason: "insecure_context",
      message:
        "当前通过非 HTTPS 局域网地址访问，浏览器安全策略会禁用麦克风录音。请改用本地音频上传，或通过 localhost / HTTPS 访问。",
    };
  }
  if (
    typeof navigator === "undefined" ||
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.getUserMedia !== "function" ||
    !getAudioContextConstructor()
  ) {
    return {
      supported: false,
      reason: "unsupported_api",
      message:
        "当前浏览器不支持麦克风采集接口，请直接上传本地清唱音频文件。",
    };
  }
  return { supported: true };
}

export function computeRmsLevel(samples: Float32Array): number {
  if (samples.length === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const s = samples[i];
    sumSq += s * s;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  // Boost perceptual sensitivity slightly for typical mic input while clamping to 0..1
  return Math.min(1, Math.max(0, rms * 2.2));
}

export function concatFloat32Chunks(chunks: Float32Array[]): Float32Array {
  let totalLength = 0;
  for (const chunk of chunks) {
    totalLength += chunk.length;
  }
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  return merged;
}

function linearResample(
  input: Float32Array,
  sourceRate: number,
  targetRate: number,
): Float32Array {
  if (input.length === 0 || sourceRate === targetRate) {
    return input;
  }
  const ratio = sourceRate / targetRate;
  const targetLength = Math.max(1, Math.round(input.length / ratio));
  const output = new Float32Array(targetLength);
  for (let i = 0; i < targetLength; i += 1) {
    const srcPos = i * ratio;
    const idx0 = Math.floor(srcPos);
    const idx1 = Math.min(input.length - 1, idx0 + 1);
    const frac = srcPos - idx0;
    output[i] = input[idx0] * (1 - frac) + input[idx1] * frac;
  }
  return output;
}

export async function resampleToMono16k(
  chunks: Float32Array[],
  sourceSampleRate: number,
): Promise<Float32Array> {
  const merged = concatFloat32Chunks(chunks);
  if (merged.length === 0) {
    return merged;
  }
  if (sourceSampleRate === TARGET_WAV_SAMPLE_RATE) {
    return merged;
  }

  const OfflineCtx =
    typeof window !== "undefined"
      ? window.OfflineAudioContext ||
        (
          window as unknown as {
            webkitOfflineAudioContext?: typeof OfflineAudioContext;
          }
        ).webkitOfflineAudioContext
      : undefined;

  if (OfflineCtx) {
    try {
      const targetLength = Math.max(
        1,
        Math.ceil((merged.length * TARGET_WAV_SAMPLE_RATE) / sourceSampleRate),
      );
      const offline = new OfflineCtx(1, targetLength, TARGET_WAV_SAMPLE_RATE);
      const buffer = offline.createBuffer(1, merged.length, sourceSampleRate);
      buffer.copyToChannel(new Float32Array(merged), 0);
      const source = offline.createBufferSource();
      source.buffer = buffer;
      source.connect(offline.destination);
      source.start(0);
      const rendered = await offline.startRendering();
      return rendered.getChannelData(0);
    } catch {
      // Fallback to deterministic linear resampler below
    }
  }

  return linearResample(merged, sourceSampleRate, TARGET_WAV_SAMPLE_RATE);
}

export function encodePcmToWav(
  samples: Float32Array,
  sampleRate = TARGET_WAV_SAMPLE_RATE,
  fileName = "vocal-take.wav",
): File {
  const numChannels = 1;
  const bitsPerSample = 16;
  const bytesPerSample = bitsPerSample / 8;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = samples.length * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeAscii = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // PCM format = 1
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeAscii(36, "data");
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    const int16 =
      clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    view.setInt16(offset, int16, true);
    offset += 2;
  }

  return new File([buffer], fileName, { type: "audio/wav" });
}

const WORKLET_PROCESSOR_SOURCE = `
class RameauPcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      const channel = input[0];
      const copy = new Float32Array(channel.length);
      copy.set(channel);
      this.port.postMessage(copy, [copy.buffer]);
    }
    return true;
  }
}
registerProcessor("rameau-pcm-capture", RameauPcmCaptureProcessor);
`;

export function createMicrophoneRecorder(
  options?: MicrophoneRecorderOptions,
): MicrophoneRecorderController {
  let stream: MediaStream | null = null;
  let audioCtx: AudioContext | null = null;
  let sourceNode: MediaStreamAudioSourceNode | null = null;
  let workletNode: AudioWorkletNode | null = null;
  let scriptNode: ScriptProcessorNode | null = null;
  let muteGain: GainNode | null = null;
  let workletBlobUrl: string | null = null;
  let chunks: Float32Array[] = [];
  let sourceSampleRate = 48000;
  let active = false;

  const cleanupGraph = () => {
    active = false;
    if (workletNode) {
      workletNode.port.onmessage = null;
      try {
        workletNode.disconnect();
      } catch {
        // ignore
      }
      workletNode = null;
    }
    if (scriptNode) {
      scriptNode.onaudioprocess = null;
      try {
        scriptNode.disconnect();
      } catch {
        // ignore
      }
      scriptNode = null;
    }
    if (sourceNode) {
      try {
        sourceNode.disconnect();
      } catch {
        // ignore
      }
      sourceNode = null;
    }
    if (muteGain) {
      try {
        muteGain.disconnect();
      } catch {
        // ignore
      }
      muteGain = null;
    }
    if (stream) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
      stream = null;
    }
    if (workletBlobUrl) {
      URL.revokeObjectURL(workletBlobUrl);
      workletBlobUrl = null;
    }
    if (audioCtx) {
      const ctx = audioCtx;
      audioCtx = null;
      if (ctx.state !== "closed") {
        void ctx.close().catch(() => {
          // ignore
        });
      }
    }
  };

  const pushChunk = (data: Float32Array) => {
    if (!active) return;
    chunks.push(data);
    options?.onLevel?.(computeRmsLevel(data));
  };

  return {
    async start() {
      const support = isMicrophoneCaptureSupported();
      if (!support.supported) {
        throw new Error(support.message || "浏览器不支持麦克风录音。");
      }

      cleanupGraph();
      chunks = [];

      const AudioCtx = getAudioContextConstructor();
      if (!AudioCtx) {
        throw new Error("当前浏览器不支持 Web Audio API。");
      }

      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
      } catch (err) {
        cleanupGraph();
        throw err instanceof Error
          ? err
          : new Error("无法获取麦克风权限。");
      }

      try {
        audioCtx = new AudioCtx();
        if (audioCtx.state === "suspended") {
          await audioCtx.resume();
        }
        sourceSampleRate = audioCtx.sampleRate || 48000;
        sourceNode = audioCtx.createMediaStreamSource(stream);
        muteGain = audioCtx.createGain();
        muteGain.gain.value = 0;
        muteGain.connect(audioCtx.destination);
        active = true;

        let connectedViaWorklet = false;
        if (
          typeof AudioWorkletNode !== "undefined" &&
          audioCtx.audioWorklet &&
          typeof audioCtx.audioWorklet.addModule === "function"
        ) {
          try {
            const blob = new Blob([WORKLET_PROCESSOR_SOURCE], {
              type: "application/javascript",
            });
            workletBlobUrl = URL.createObjectURL(blob);
            await audioCtx.audioWorklet.addModule(workletBlobUrl);
            workletNode = new AudioWorkletNode(audioCtx, "rameau-pcm-capture");
            workletNode.port.onmessage = (event: MessageEvent<Float32Array>) => {
              if (event.data instanceof Float32Array) {
                pushChunk(event.data);
              }
            };
            sourceNode.connect(workletNode);
            workletNode.connect(muteGain);
            connectedViaWorklet = true;
          } catch {
            if (workletBlobUrl) {
              URL.revokeObjectURL(workletBlobUrl);
              workletBlobUrl = null;
            }
          }
        }

        if (!connectedViaWorklet) {
          // ScriptProcessorNode fallback for browsers blocking Blob AudioWorklets or older WebKit
          scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
          scriptNode.onaudioprocess = (event: AudioProcessingEvent) => {
            const input = event.inputBuffer.getChannelData(0);
            pushChunk(new Float32Array(input));
          };
          sourceNode.connect(scriptNode);
          scriptNode.connect(muteGain);
        }
      } catch (err) {
        cleanupGraph();
        const error =
          err instanceof Error ? err : new Error("音频采集初始化失败。");
        options?.onError?.(error);
        throw error;
      }
    },

    async stop(fileName) {
      const capturedChunks = chunks;
      const sampleRate = sourceSampleRate;
      cleanupGraph();
      chunks = [];

      const resampled = await resampleToMono16k(capturedChunks, sampleRate);
      if (resampled.length < TARGET_WAV_SAMPLE_RATE * 0.25) {
        throw new Error("录音时长过短（不足 0.25 秒），请至少清唱 3–15 秒。");
      }

      const timestamp = new Date()
        .toISOString()
        .replace(/[:.]/g, "-")
        .slice(0, 19);
      return encodePcmToWav(
        resampled,
        TARGET_WAV_SAMPLE_RATE,
        fileName || `rameau-vocal-${timestamp}.wav`,
      );
    },

    cancel() {
      chunks = [];
      cleanupGraph();
    },
  };
}
