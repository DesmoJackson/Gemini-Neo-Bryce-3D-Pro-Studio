import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowUp, Camera, Loader2, Mic, PhoneOff } from 'lucide-react';
import { SpatialViewport, type SpatialViewportHandle } from './components/SpatialViewport';
import { GeminiLiveVoiceClient } from './lib/liveVoiceClient';
import {
  INITIAL_WHITE_WORLD,
  type FallbackAgentResponse,
  type LiveVoiceStatus,
  type SceneObjectScript,
  type WorldAtmosphereState,
  type WorldCameraTarget,
  type WorldMemorySnapshot,
} from './types/studio';

const HEX_RE = /^#[0-9a-fA-F]{6}$/;

function safeHex(val: unknown, fallback: string): string {
  return typeof val === 'string' && HEX_RE.test(val.trim()) ? val.trim() : fallback;
}

function clampNum(val: unknown, min: number, max: number, fallback: number): number {
  if (typeof val !== 'number' || Number.isNaN(val)) return fallback;
  return Math.min(max, Math.max(min, val));
}

export default function App() {
  const viewportRef = useRef<SpatialViewportHandle | null>(null);
  const liveClientRef = useRef<GeminiLiveVoiceClient | null>(null);
  const voiceEnergyRef = useRef<number>(0);

  const [atmosphere, setAtmosphere] = useState<WorldAtmosphereState>(INITIAL_WHITE_WORLD);
  const [objects, setObjects] = useState<SceneObjectScript[]>([]);
  const [voiceStatus, setVoiceStatus] = useState<LiveVoiceStatus>('idle');
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [isWorking, setIsWorking] = useState(false);

  // Discreet auto-fading voice whisper (1 line, never blocks the 3D scene)
  const [whisper, setWhisper] = useState<string>('');
  const whisperTimerRef = useRef<number | null>(null);

  // Fallback text input (rendered ONLY when live voice is off)
  const [fallbackText, setFallbackText] = useState('');
  const [fallbackBusy, setFallbackBusy] = useState(false);

  // Stable refs for async callbacks (no stale closures!)
  const atmosphereRef = useRef(atmosphere);
  atmosphereRef.current = atmosphere;
  const objectsRef = useRef(objects);
  objectsRef.current = objects;
  const voiceStatusRef = useRef(voiceStatus);
  voiceStatusRef.current = voiceStatus;
  const healCountsRef = useRef<Map<string, number>>(new Map());

  const showWhisper = useCallback((text: string, append = false) => {
    setWhisper((prev) => {
      const next = append ? `${prev}${text}` : text;
      return next.length > 180 ? next.slice(-180) : next;
    });
    if (whisperTimerRef.current) window.clearTimeout(whisperTimerRef.current);
    whisperTimerRef.current = window.setTimeout(() => {
      setWhisper('');
    }, 4800);
  }, []);

  const buildWorldSnapshot = useCallback((): WorldMemorySnapshot => {
    const cam = viewportRef.current?.getCameraSnapshot() ?? {
      position: [0, 5.2, 13.5],
      target: [0, 2.6, 0],
      fov: 55,
    };
    return {
      atmosphere: atmosphereRef.current,
      camera: cam,
      objects: objectsRef.current.map((o) => ({
        id: o.id,
        name: o.name,
        description: o.description,
        version: o.version,
        enabled: o.enabled,
        code: o.code,
      })),
    };
  }, []);

  const applyAtmospherePatch = useCallback((patch?: Partial<WorldAtmosphereState>) => {
    if (!patch) return;
    setAtmosphere((prev) => ({
      mood: patch.mood ?? prev.mood,
      groundMode: patch.groundMode ?? prev.groundMode,
      skyTopColor: safeHex(patch.skyTopColor, prev.skyTopColor),
      skyHorizonColor: safeHex(patch.skyHorizonColor, prev.skyHorizonColor),
      fogDensity: clampNum(patch.fogDensity, 0.001, 0.04, prev.fogDensity),
      starIntensity: clampNum(patch.starIntensity, 0, 1.5, prev.starIntensity),
      gridVisible: typeof patch.gridVisible === 'boolean' ? patch.gridVisible : prev.gridVisible,
      gridColor: safeHex(patch.gridColor, prev.gridColor),
      waterColor: safeHex(patch.waterColor, prev.waterColor),
      waveHeight: clampNum(patch.waveHeight, 0.02, 2.2, prev.waveHeight),
      waveSpeed: clampNum(patch.waveSpeed, 0.1, 3.5, prev.waveSpeed),
      keyIntensity: clampNum(patch.keyIntensity, 0.2, 5.0, prev.keyIntensity),
      keyColor: safeHex(patch.keyColor, prev.keyColor),
      rimColor: safeHex(patch.rimColor, prev.rimColor),
      ambientIntensity: clampNum(patch.ambientIntensity, 0.1, 2.2, prev.ambientIntensity),
      exposure: clampNum(patch.exposure, 0.5, 2.0, prev.exposure),
    }));
  }, []);

  const upsertObject = useCallback(
    (incoming: { id: string; name: string; description?: string; code: string }) => {
      const cleanId =
        incoming.id
          .trim()
          .toLowerCase()
          .replace(/[^a-z0-9_-]+/g, '-')
          .slice(0, 48) || `obj-${Date.now().toString(36)}`;
      const cleanCode = incoming.code.trim();
      if (!cleanCode) return;

      setObjects((prev) => {
        const idx = prev.findIndex((o) => o.id === cleanId);
        if (idx >= 0) {
          const copy = [...prev];
          copy[idx] = {
            ...copy[idx],
            name: incoming.name?.trim() || copy[idx].name,
            description: incoming.description?.trim() || copy[idx].description,
            code: cleanCode,
            version: copy[idx].version + 1,
            enabled: true,
          };
          return copy;
        }
        return [
          ...prev,
          {
            id: cleanId,
            name: incoming.name?.trim() || cleanId,
            description: incoming.description?.trim() || '',
            code: cleanCode,
            version: 1,
            enabled: true,
          },
        ];
      });
    },
    []
  );

  const manageObjects = useCallback(
    (action: 'remove' | 'clear_all' | 'reset_studio', id?: string) => {
      if (action === 'reset_studio') {
        healCountsRef.current.clear();
        setObjects([]);
        setAtmosphere(INITIAL_WHITE_WORLD);
        viewportRef.current?.flyCameraTo({ reset: true });
        return;
      }
      if (action === 'clear_all') {
        healCountsRef.current.clear();
        setObjects([]);
        return;
      }
      if (action === 'remove' && id) {
        healCountsRef.current.delete(id);
        setObjects((prev) => prev.filter((o) => o.id !== id));
      }
    },
    []
  );

  // Silent invisible background self-healing (works in BOTH live voice & fallback text modes!)
  const handleScriptError = useCallback(
    (id: string, name: string, _version: number, code: string, error: string) => {
      const attempts = healCountsRef.current.get(id) ?? 0;
      if (attempts >= 2) return;
      healCountsRef.current.set(id, attempts + 1);

      if (voiceStatusRef.current === 'live' && liveClientRef.current) {
        liveClientRef.current.sendScriptError(id, name, code, error);
        return;
      }

      // Silent auto-heal when using text fallback
      void (async () => {
        setIsWorking(true);
        try {
          const resp = await fetch('/api/auto-heal', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              id,
              name,
              code,
              error,
              worldState: buildWorldSnapshot(),
            }),
          });
          const data = (await resp.json()) as {
            ok?: boolean;
            object?: { id: string; name: string; description: string; code: string };
          };
          if (data.ok && data.object) {
            upsertObject(data.object);
          }
        } catch {
          // stay silent, existing scene stays calm
        } finally {
          setIsWorking(false);
        }
      })();
    },
    [buildWorldSnapshot, upsertObject]
  );

  // Sync live world memory to server silently whenever objects or atmosphere change
  useEffect(() => {
    if (voiceStatus !== 'live') return;
    const timer = window.setTimeout(() => {
      liveClientRef.current?.sendStateSync(buildWorldSnapshot());
    }, 120);
    return () => window.clearTimeout(timer);
  }, [atmosphere, buildWorldSnapshot, objects, voiceStatus]);

  // Stream 1-FPS JPEG viewport vision silently so the voice agent sees the live 3D camera view
  useEffect(() => {
    if (voiceStatus !== 'live') return;
    const interval = window.setInterval(() => {
      const frame = viewportRef.current?.captureJpeg(448, 0.52);
      if (frame) {
        liveClientRef.current?.sendVideoFrame(frame);
      }
    }, 1000);
    return () => window.clearInterval(interval);
  }, [voiceStatus]);

  const disconnectVoice = useCallback(() => {
    if (liveClientRef.current) {
      liveClientRef.current.disconnect();
      liveClientRef.current = null;
    }
    voiceEnergyRef.current = 0;
    setAudioLevel(0);
    setIsSpeaking(false);
    setIsWorking(false);
    setVoiceStatus('idle');
  }, []);

  const toggleLiveVoice = useCallback(async () => {
    if (voiceStatus === 'live' || voiceStatus === 'connecting') {
      disconnectVoice();
      return;
    }

    setVoiceStatus('connecting');
    let agentTurnOpen = false;

    const client = new GeminiLiveVoiceClient({
      onReady: () => {
        setVoiceStatus('live');
        client.sendStateSync(buildWorldSnapshot());
        const firstFrame = viewportRef.current?.captureJpeg(448, 0.52);
        if (firstFrame) client.sendVideoFrame(firstFrame);
      },
      onStatus: (status) => {
        if (status === 'idle') {
          agentTurnOpen = false;
        }
      },
      onTranscript: (role, chunk) => {
        if (!chunk.trim()) return;
        if (role === 'agent') {
          showWhisper(chunk, agentTurnOpen);
          agentTurnOpen = true;
        } else {
          agentTurnOpen = false;
        }
      },
      onUpsertObject: (obj) => {
        healCountsRef.current.delete(obj.id);
        upsertObject(obj);
      },
      onEnvironment: (atmospherePatch, cameraTarget) => {
        applyAtmospherePatch(atmospherePatch);
        if (cameraTarget) {
          viewportRef.current?.flyCameraTo(cameraTarget);
        }
      },
      onManageObjects: (action, id) => {
        manageObjects(action, id);
      },
      onTakeSnapshot: () => {
        viewportRef.current?.exportSnapshotPng();
      },
      onWorking: (active) => {
        setIsWorking(active);
      },
      onAudioEnergy: (energy, speaking) => {
        voiceEnergyRef.current = energy;
        setAudioLevel(energy);
        setIsSpeaking(speaking);
      },
      onError: () => {
        // Recover quietly back to idle so fallback text or retry is immediately available
        disconnectVoice();
      },
      onClose: () => {
        disconnectVoice();
      },
    });

    liveClientRef.current = client;
    try {
      await client.connect();
    } catch {
      disconnectVoice();
    }
  }, [
    applyAtmospherePatch,
    buildWorldSnapshot,
    disconnectVoice,
    manageObjects,
    showWhisper,
    upsertObject,
    voiceStatus,
  ]);

  // Cleanup on unmount
  useEffect(() => {
    const onUnload = () => liveClientRef.current?.disconnect();
    window.addEventListener('beforeunload', onUnload);
    return () => {
      window.removeEventListener('beforeunload', onUnload);
      if (whisperTimerRef.current) window.clearTimeout(whisperTimerRef.current);
      liveClientRef.current?.disconnect();
    };
  }, []);

  // Fallback text submission (active ONLY when live voice is off)
  const submitFallback = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      const text = fallbackText.trim();
      if (!text || fallbackBusy) return;
      setFallbackText('');
      setFallbackBusy(true);
      setIsWorking(true);

      try {
        const viewportImageBase64 = viewportRef.current?.captureJpeg(512, 0.54) ?? undefined;
        const resp = await fetch('/api/voice-fallback', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: text,
            worldState: buildWorldSnapshot(),
            viewportImageBase64,
          }),
        });
        if (!resp.ok) return;
        const data = (await resp.json()) as FallbackAgentResponse;

        if (data.resetStudio) {
          manageObjects('reset_studio');
        }
        if (data.atmospherePatch) {
          applyAtmospherePatch(data.atmospherePatch);
        }
        if (data.cameraTarget) {
          viewportRef.current?.flyCameraTo(data.cameraTarget as WorldCameraTarget);
        }
        if (Array.isArray(data.removeObjectIds)) {
          for (const id of data.removeObjectIds) {
            manageObjects('remove', id);
          }
        }
        if (Array.isArray(data.upsertObjects)) {
          for (const obj of data.upsertObjects) {
            healCountsRef.current.delete(obj.id);
            upsertObject(obj);
          }
        }
        if (data.takeSnapshot) {
          viewportRef.current?.exportSnapshotPng();
        }
        if (data.reply) {
          showWhisper(data.reply, false);
        }
      } catch {
        // Silent resilience — never throw error banners into the 3D world
      } finally {
        setFallbackBusy(false);
        setIsWorking(false);
      }
    },
    [
      applyAtmospherePatch,
      buildWorldSnapshot,
      fallbackBusy,
      fallbackText,
      manageObjects,
      showWhisper,
      upsertObject,
    ]
  );

  const isLightBackdrop = atmosphere.mood === 'studio' || atmosphere.mood === 'clear';
  const isLive = voiceStatus === 'live';
  const isConnecting = voiceStatus === 'connecting';

  return (
    <main className="relative w-screen h-screen overflow-hidden select-none">
      {/* 1. Full-Viewport Open 3D Spatial World (100% Unobstructed) */}
      <div className="absolute inset-0 z-0">
        <SpatialViewport
          ref={viewportRef}
          atmosphere={atmosphere}
          objects={objects}
          voiceEnergyRef={voiceEnergyRef}
          onScriptError={handleScriptError}
        />
      </div>

      {/* 2. Radically Minimal Bottom Floating Voice Bar (Zero Menus, Zero Settings) */}
      <div className="fixed bottom-6 left-1/2 -translate-x-1/2 z-10 flex flex-col items-center gap-3 pointer-events-none max-w-[92vw]">
        {whisper && (
          <p
            className={`px-4 py-1.5 rounded-full text-xs leading-relaxed text-center max-w-lg truncate transition-opacity duration-300 ${
              isLightBackdrop
                ? 'bg-slate-900/82 text-white'
                : 'bg-white/90 text-slate-900'
            }`}
          >
            {whisper}
          </p>
        )}

        <div className="flex items-center gap-2 pointer-events-auto">
          {/* Primary Single Live-Voice Button */}
          <button
            type="button"
            onClick={() => void toggleLiveVoice()}
            disabled={isConnecting}
            aria-label={isLive ? 'Live-Gespräch beenden' : 'Live-Gespräch starten'}
            className={`relative flex items-center gap-2.5 h-12 px-5 rounded-full font-display text-sm font-medium whitespace-nowrap shrink-0 transition-transform duration-150 cursor-pointer shadow-lg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-500 ${
              isLive
                ? 'bg-emerald-600 hover:bg-emerald-500 text-white'
                : isLightBackdrop
                  ? 'bg-slate-900 hover:bg-slate-800 text-white'
                  : 'bg-white hover:bg-slate-100 text-slate-900'
            }`}
            style={
              isLive
                ? {
                    transform: `scale(${1 + Math.min(0.06, audioLevel * 0.08)})`,
                  }
                : undefined
            }
          >
            {isConnecting || isWorking ? (
              <Loader2 className="w-4 h-4 animate-spin shrink-0" />
            ) : isLive ? (
              <PhoneOff className="w-4 h-4 shrink-0" />
            ) : (
              <Mic className="w-4 h-4 shrink-0" />
            )}
            <span>
              {isConnecting
                ? 'Verbindet…'
                : isLive
                  ? isSpeaking
                    ? 'Spricht…'
                    : 'Hört zu'
                  : 'Sprechen'}
            </span>
          </button>

          {/* Discreet Fallback Text Field — ONLY visible when Live Voice is OFF */}
          {!isLive && !isConnecting && (
            <form
              onSubmit={(e) => void submitFallback(e)}
              className={`flex items-center h-12 rounded-full pl-4 pr-1.5 shadow-lg border transition-colors ${
                isLightBackdrop
                  ? 'bg-white/95 border-slate-200 text-slate-900'
                  : 'bg-slate-900/92 border-white/15 text-white'
              }`}
            >
              <input
                type="text"
                value={fallbackText}
                onChange={(e) => setFallbackText(e.target.value)}
                disabled={fallbackBusy}
                placeholder="Oder kurz eintippen…"
                aria-label="Text-Ersatzbefehl"
                className={`w-44 sm:w-56 bg-transparent text-xs focus:outline-none ${
                  isLightBackdrop
                    ? 'placeholder:text-slate-400 text-slate-900'
                    : 'placeholder:text-slate-400 text-white'
                }`}
              />
              <button
                type="submit"
                disabled={fallbackBusy || !fallbackText.trim()}
                aria-label="Absenden"
                className={`w-9 h-9 rounded-full flex items-center justify-center shrink-0 transition-colors cursor-pointer disabled:opacity-35 ${
                  isLightBackdrop
                    ? 'bg-slate-900 text-white hover:bg-slate-700'
                    : 'bg-white text-slate-900 hover:bg-slate-200'
                }`}
              >
                {fallbackBusy ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <ArrowUp className="w-4 h-4" />
                )}
              </button>
            </form>
          )}

          {/* Tiny Snapshot Camera Button */}
          <button
            type="button"
            onClick={() => viewportRef.current?.exportSnapshotPng()}
            aria-label="Schnappschuss speichern"
            title="Schnappschuss speichern"
            className={`w-12 h-12 rounded-full flex items-center justify-center shrink-0 shadow-lg border transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-500 ${
              isLightBackdrop
                ? 'bg-white/95 hover:bg-slate-100 border-slate-200 text-slate-700'
                : 'bg-slate-900/92 hover:bg-slate-800 border-white/15 text-slate-200'
            }`}
          >
            <Camera className="w-4 h-4" />
          </button>
        </div>
      </div>
    </main>
  );
}
