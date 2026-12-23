export type WorldMood = 'studio' | 'clear' | 'nebula' | 'storm' | 'aurora' | 'sunset';
export type GroundMode = 'studio_grid' | 'water' | 'terrain' | 'void';
export type LiveVoiceStatus = 'idle' | 'connecting' | 'live' | 'error';

export interface WorldAtmosphereState {
  mood: WorldMood;
  groundMode: GroundMode;
  skyTopColor: string;
  skyHorizonColor: string;
  fogDensity: number;
  starIntensity: number;
  gridVisible: boolean;
  gridColor: string;
  waterColor: string;
  waveHeight: number;
  waveSpeed: number;
  keyIntensity: number;
  keyColor: string;
  rimColor: string;
  ambientIntensity: number;
  exposure: number;
}

export interface WorldCameraTarget {
  position?: [number, number, number];
  target?: [number, number, number];
  fov?: number;
  reset?: boolean;
}

export interface SceneObjectScript {
  id: string;
  name: string;
  description: string;
  code: string;
  version: number;
  enabled: boolean;
}

export interface WorldMemorySnapshot {
  atmosphere: WorldAtmosphereState;
  camera: {
    position: [number, number, number];
    target: [number, number, number];
    fov: number;
  };
  objects: Array<{
    id: string;
    name: string;
    description: string;
    version: number;
    enabled: boolean;
    code: string;
  }>;
}

export interface FallbackAgentResponse {
  reply: string;
  atmospherePatch?: Partial<WorldAtmosphereState>;
  cameraTarget?: WorldCameraTarget;
  upsertObjects?: Array<{
    id: string;
    name: string;
    description?: string;
    code: string;
  }>;
  removeObjectIds?: string[];
  resetStudio?: boolean;
  takeSnapshot?: boolean;
}

export const INITIAL_WHITE_WORLD: WorldAtmosphereState = {
  mood: 'studio',
  groundMode: 'studio_grid',
  skyTopColor: '#ffffff',
  skyHorizonColor: '#f1f5f9',
  fogDensity: 0.007,
  starIntensity: 0,
  gridVisible: true,
  gridColor: '#cbd5e1',
  waterColor: '#e2e8f0',
  waveHeight: 0.15,
  waveSpeed: 0.9,
  keyIntensity: 2.1,
  keyColor: '#fffaf0',
  rimColor: '#94a3b8',
  ambientIntensity: 0.95,
  exposure: 1.04,
};
