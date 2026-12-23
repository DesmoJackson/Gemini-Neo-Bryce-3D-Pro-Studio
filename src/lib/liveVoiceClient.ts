import type {
  WorldAtmosphereState,
  WorldCameraTarget,
  WorldMemorySnapshot,
} from '../types/studio';

export interface LiveVoiceCallbacks {
  onReady: () => void;
  onStatus: (status: 'in_progress' | 'idle') => void;
  onTranscript: (role: 'user' | 'agent', chunk: string) => void;
  onUpsertObject: (obj: { id: string; name: string; description: string; code: string }) => void;
  onEnvironment: (
    atmospherePatch?: Partial<WorldAtmosphereState>,
    cameraTarget?: WorldCameraTarget
  ) => void;
  onManageObjects: (action: 'remove' | 'clear_all' | 'reset_studio', id?: string) => void;
  onTakeSnapshot: () => void;
  onWorking: (active: boolean) => void;
  onAudioEnergy: (energy: number, speaking: boolean) => void;
  onError: (message: string) => void;
  onClose: () => void;
}

/**
 * Downsamples arbitrary hardware mic rates (44.1kHz / 48kHz / 96kHz) cleanly to exact 16kHz PCM16
 * so Gemini 4 Live receives crystal-clear speech on every OS and microphone!
 */
function downsampleTo16kPcm16Base64(input: Float32Array, inputSampleRate: number): string {
  let samples = input;
  if (Math.abs(inputSampleRate - 16000) > 100) {
    const ratio = inputSampleRate / 16000;
    const outLen = Math.max(1, Math.round(input.length / ratio));
    const down = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = input[idx] ?? 0;
      const b = input[Math.min(input.length - 1, idx + 1)] ?? a;
      down[i] = a + (b - a) * frac;
    }
    samples = down;
  }

  const bytes = new Uint8Array(samples.length * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }

  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function pcm16Base64ToFloat32(base64: string): Float32Array {
  const binary = atob(base64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  const sampleCount = Math.floor(len / 2);
  const float32 = new Float32Array(sampleCount);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < sampleCount; i++) {
    float32[i] = view.getInt16(i * 2, true) / 32768;
  }
  return float32;
}

function computeRmsEnergy(samples: Float32Array): number {
  let sumSq = 0;
  const step = Math.max(1, Math.floor(samples.length / 128));
  let count = 0;
  for (let i = 0; i < samples.length; i += step) {
    const v = samples[i];
    sumSq += v * v;
    count++;
  }
  return Math.min(1, Math.sqrt(sumSq / Math.max(1, count)) * 4.5);
}

const WORKLET_CODE = `
class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = new Float32Array(1024);
    this._idx = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this._buf[this._idx++] = ch[i];
      if (this._idx >= this._buf.length) {
        this.port.postMessage(this._buf.slice(0));
        this._idx = 0;
      }
    }
    return true;
  }
}
registerProcessor('pcm-capture-processor', PcmCaptureProcessor);
`;

export class GeminiLiveVoiceClient {
  private ws: WebSocket | null = null;
  private inputCtx: AudioContext | null = null;
  private outputCtx: AudioContext | null = null;
  private micStream: MediaStream | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private workletUrl: string | null = null;
  private scriptProcessor: ScriptProcessorNode | null = null;
  private nextStartTime = 0;
  private activeSources = new Set<AudioBufferSourceNode>();
  private micMuted = false;
  private closed = false;
  private callbacks: LiveVoiceCallbacks;

  constructor(callbacks: LiveVoiceCallbacks) {
    this.callbacks = callbacks;
  }

  public setMuted(muted: boolean): void {
    this.micMuted = muted;
  }

  public isMuted(): boolean {
    return this.micMuted;
  }

  public async connect(): Promise<void> {
    this.closed = false;

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;

    // Dedicated 24kHz playback context for crisp, gapless Gemini 4 Live voice output
    this.outputCtx = new AudioCtx({ sampleRate: 24000 });
    if (this.outputCtx.state === 'suspended') {
      await this.outputCtx.resume();
    }
    this.nextStartTime = this.outputCtx.currentTime;

    // Capture microphone cleanly at native or 16kHz rate (resampling handles ANY hardware rate!)
    if (navigator.mediaDevices?.getUserMedia) {
      try {
        this.micStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });

        this.inputCtx = new AudioCtx({ sampleRate: 16000 });
        if (this.inputCtx.state === 'suspended') {
          await this.inputCtx.resume();
        }
        const actualRate = this.inputCtx.sampleRate;
        this.micSource = this.inputCtx.createMediaStreamSource(this.micStream);

        const handleMicChunk = (samples: Float32Array) => {
          if (this.closed || this.micMuted || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
            return;
          }
          const b64 = downsampleTo16kPcm16Base64(samples, actualRate);
          this.ws.send(JSON.stringify({ type: 'audio', data: b64 }));
          if (this.activeSources.size === 0) {
            this.callbacks.onAudioEnergy(computeRmsEnergy(samples), false);
          }
        };

        // Prefer low-latency off-main-thread AudioWorklet, with ScriptProcessor fallback
        if (this.inputCtx.audioWorklet) {
          const blob = new Blob([WORKLET_CODE], { type: 'application/javascript' });
          this.workletUrl = URL.createObjectURL(blob);
          await this.inputCtx.audioWorklet.addModule(this.workletUrl);
          this.workletNode = new AudioWorkletNode(this.inputCtx, 'pcm-capture-processor');
          this.workletNode.port.onmessage = (ev) => {
            if (ev.data instanceof Float32Array) {
              handleMicChunk(ev.data);
            }
          };
          const silent = this.inputCtx.createGain();
          silent.gain.value = 0;
          this.micSource.connect(this.workletNode);
          this.workletNode.connect(silent);
          silent.connect(this.inputCtx.destination);
        } else {
          this.scriptProcessor = this.inputCtx.createScriptProcessor(2048, 1, 1);
          const silent = this.inputCtx.createGain();
          silent.gain.value = 0;
          this.micSource.connect(this.scriptProcessor);
          this.scriptProcessor.connect(silent);
          silent.connect(this.inputCtx.destination);
          this.scriptProcessor.onaudioprocess = (ev) => {
            handleMicChunk(ev.inputBuffer.getChannelData(0));
          };
        }
      } catch (micErr) {
        console.warn('[LiveVoice] Mikrofon nicht verfügbar:', micErr);
        this.callbacks.onError('Mikrofon-Zugriff wurde abgelehnt.');
        this.disconnect();
        return;
      }
    }

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${window.location.host}/api/live`);
    this.ws = ws;

    ws.onmessage = (event) => {
      if (this.closed) return;
      try {
        const msg = JSON.parse(String(event.data)) as {
          type?: string;
          data?: string;
          text?: string;
          status?: 'in_progress' | 'idle';
          id?: string;
          name?: string;
          description?: string;
          code?: string;
          atmospherePatch?: Partial<WorldAtmosphereState>;
          cameraTarget?: WorldCameraTarget;
          action?: 'remove' | 'clear_all' | 'reset_studio';
          active?: boolean;
          message?: string;
        };

        if (msg.type === 'ready') {
          this.callbacks.onReady();
        } else if (msg.type === 'audio' && msg.data) {
          this.schedulePcmPlayback(msg.data);
        } else if (msg.type === 'interrupted') {
          this.flushAudioQueue();
        } else if (msg.type === 'input_transcript' && msg.text) {
          this.callbacks.onTranscript('user', msg.text);
        } else if (msg.type === 'output_transcript' && msg.text) {
          this.callbacks.onTranscript('agent', msg.text);
        } else if (msg.type === 'upsert_object' && msg.id && msg.code) {
          this.callbacks.onUpsertObject({
            id: msg.id,
            name: msg.name ?? msg.id,
            description: msg.description ?? '',
            code: msg.code,
          });
        } else if (msg.type === 'environment') {
          this.callbacks.onEnvironment(msg.atmospherePatch, msg.cameraTarget);
        } else if (msg.type === 'manage_objects' && msg.action) {
          this.callbacks.onManageObjects(msg.action, msg.id);
        } else if (msg.type === 'take_snapshot') {
          this.callbacks.onTakeSnapshot();
        } else if (msg.type === 'working') {
          this.callbacks.onWorking(Boolean(msg.active));
        } else if (msg.type === 'status' && msg.status) {
          this.callbacks.onStatus(msg.status);
        } else if (msg.type === 'error') {
          this.callbacks.onError(msg.message ?? 'Live-Verbindung unterbrochen.');
        } else if (msg.type === 'closed') {
          this.callbacks.onClose();
        }
      } catch {
        // ignore malformed frames
      }
    };

    ws.onerror = () => {
      if (!this.closed) {
        this.callbacks.onError('Verbindung zum Live-Sprachdienst fehlgeschlagen.');
      }
    };

    ws.onclose = () => {
      if (!this.closed) {
        this.callbacks.onClose();
      }
    };
  }

  private schedulePcmPlayback(base64Pcm: string): void {
    const ctx = this.outputCtx;
    if (!ctx) return;
    if (ctx.state === 'suspended') {
      void ctx.resume();
    }

    const float32 = pcm16Base64ToFloat32(base64Pcm);
    if (float32.length === 0) return;

    this.callbacks.onAudioEnergy(computeRmsEnergy(float32), true);

    const buffer = ctx.createBuffer(1, float32.length, 24000);
    buffer.copyToChannel(new Float32Array(float32), 0);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    const now = ctx.currentTime;
    const startAt = Math.max(now + 0.01, this.nextStartTime);
    source.start(startAt);
    this.nextStartTime = startAt + buffer.duration;

    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
      if (this.activeSources.size === 0) {
        this.callbacks.onAudioEnergy(0, false);
      }
    };
  }

  private flushAudioQueue(): void {
    for (const src of this.activeSources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // ignore
      }
    }
    this.activeSources.clear();
    if (this.outputCtx) {
      this.nextStartTime = this.outputCtx.currentTime;
    }
    this.callbacks.onAudioEnergy(0, false);
  }

  public sendVideoFrame(jpegBase64: string): void {
    if (this.closed || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    const clean = jpegBase64.replace(/^data:image\/\w+;base64,/, '');
    this.ws.send(JSON.stringify({ type: 'video', data: clean }));
  }

  public sendStateSync(worldState: WorldMemorySnapshot): void {
    if (this.closed || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify({ type: 'state_sync', worldState }));
  }

  public sendScriptError(id: string, name: string, code: string, error: string): void {
    if (this.closed || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify({ type: 'script_error', id, name, code, error }));
  }

  public disconnect(): void {
    this.closed = true;
    this.flushAudioQueue();

    if (this.workletNode) {
      try {
        this.workletNode.disconnect();
      } catch {
        // ignore
      }
      this.workletNode = null;
    }
    if (this.workletUrl) {
      URL.revokeObjectURL(this.workletUrl);
      this.workletUrl = null;
    }
    if (this.scriptProcessor) {
      try {
        this.scriptProcessor.disconnect();
      } catch {
        // ignore
      }
      this.scriptProcessor = null;
    }
    if (this.micSource) {
      try {
        this.micSource.disconnect();
      } catch {
        // ignore
      }
      this.micSource = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
    if (this.inputCtx) {
      void this.inputCtx.close();
      this.inputCtx = null;
    }
    if (this.outputCtx) {
      void this.outputCtx.close();
      this.outputCtx = null;
    }
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
    }
  }
}
