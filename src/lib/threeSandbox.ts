import * as THREE from 'three';
import type { WorldAtmosphereState } from '../types/studio';

export interface SandboxTickContext {
  dt: number;
  elapsed: number;
  voiceEnergy: number;
  group: THREE.Group;
  THREE: typeof THREE;
}

export type SandboxAnimateFn = (ctx: SandboxTickContext) => void;

export interface CompiledObjectInstance {
  id: string;
  version: number;
  group: THREE.Group;
  animate: SandboxAnimateFn | null;
}

export interface CompileResult {
  ok: boolean;
  instance?: CompiledObjectInstance;
  error?: string;
}

export interface SandboxHelpers {
  project4DTo3D: (
    point4D: [number, number, number, number],
    angleXW: number,
    angleYZ: number,
    angleZW?: number,
    distance?: number,
    scale?: number
  ) => [number, number, number];
  fbm2D: (x: number, y: number, octaves?: number) => number;
  hslColor: (h: number, s?: number, l?: number) => THREE.Color;
  createGlowMaterial: (hexColor: string | number, intensity?: number) => THREE.MeshStandardMaterial;
  createNoiseTexture: (size?: number, contrast?: number) => THREE.DataTexture;
  createLabelSprite: (text: string, color?: string) => THREE.Sprite;
}

function hash2(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function noise2(x: number, y: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

const SANDBOX_HELPERS: SandboxHelpers = {
  project4DTo3D(point4D, angleXW, angleYZ, angleZW = 0, distance = 3.0, scale = 3.0) {
    let [x, y, z, w] = point4D;
    const cosXW = Math.cos(angleXW);
    const sinXW = Math.sin(angleXW);
    const nx = x * cosXW - w * sinXW;
    const nw1 = x * sinXW + w * cosXW;
    x = nx;
    w = nw1;

    const cosYZ = Math.cos(angleYZ);
    const sinYZ = Math.sin(angleYZ);
    const ny = y * cosYZ - z * sinYZ;
    const nz1 = y * sinYZ + z * cosYZ;
    y = ny;
    z = nz1;

    if (angleZW !== 0) {
      const cosZW = Math.cos(angleZW);
      const sinZW = Math.sin(angleZW);
      const nz2 = z * cosZW - w * sinZW;
      const nw2 = z * sinZW + w * cosZW;
      z = nz2;
      w = nw2;
    }

    const denom = Math.max(0.45, distance - w);
    const proj = scale / denom;
    return [x * proj, y * proj, z * proj];
  },

  fbm2D(x, y, octaves = 4) {
    let value = 0;
    let amp = 0.5;
    let freq = 1;
    const clampedOct = Math.min(6, Math.max(1, Math.floor(octaves)));
    for (let i = 0; i < clampedOct; i++) {
      value += noise2(x * freq, y * freq) * amp;
      freq *= 2.05;
      amp *= 0.5;
    }
    return value;
  },

  hslColor(h, s = 0.8, l = 0.55) {
    return new THREE.Color().setHSL(((h % 1) + 1) % 1, s, l);
  },

  createGlowMaterial(hexColor, intensity = 1.6) {
    const c = new THREE.Color(hexColor);
    return new THREE.MeshStandardMaterial({
      color: c,
      emissive: c,
      emissiveIntensity: intensity,
      metalness: 0.25,
      roughness: 0.18,
    });
  },

  createNoiseTexture(size = 128, contrast = 1.0) {
    const dim = Math.min(256, Math.max(32, size));
    const data = new Uint8Array(dim * dim * 4);
    for (let y = 0; y < dim; y++) {
      for (let x = 0; x < dim; x++) {
        const v = Math.min(
          1,
          Math.max(0, (SANDBOX_HELPERS.fbm2D(x * 0.08, y * 0.08, 4) - 0.5) * contrast + 0.5)
        );
        const c = Math.floor(v * 255);
        const idx = (y * dim + x) * 4;
        data[idx] = c;
        data[idx + 1] = c;
        data[idx + 2] = c;
        data[idx + 3] = 255;
      }
    }
    const tex = new THREE.DataTexture(data, dim, dim, THREE.RGBAFormat);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.needsUpdate = true;
    return tex;
  },

  createLabelSprite(text, color = '#0ea5e9') {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
      ctx.fillRect(8, 20, 496, 88);
      ctx.strokeStyle = color;
      ctx.lineWidth = 4;
      ctx.strokeRect(8, 20, 496, 88);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '600 32px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(text).slice(0, 26), 256, 64);
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(4.2, 1.05, 1);
    return sprite;
  },
};

export function disposeThreeTree(obj: THREE.Object3D): void {
  obj.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (mesh.geometry && typeof mesh.geometry.dispose === 'function') {
      mesh.geometry.dispose();
    }
    const mat = (mesh as { material?: THREE.Material | THREE.Material[] }).material;
    if (mat) {
      const list = Array.isArray(mat) ? mat : [mat];
      for (const m of list) {
        const std = m as unknown as Record<string, unknown>;
        for (const key of [
          'map',
          'emissiveMap',
          'normalMap',
          'roughnessMap',
          'metalnessMap',
          'bumpMap',
          'alphaMap',
        ]) {
          const tex = std[key];
          if (tex && typeof (tex as { dispose?: () => void }).dispose === 'function') {
            (tex as { dispose: () => void }).dispose();
          }
        }
        if (typeof m.dispose === 'function') m.dispose();
      }
    }
  });
}

// Block direct browser/network/DOM escape APIs inside generated 3D scripts
const FORBIDDEN_PATTERN =
  /\b(document|window|globalThis|self|fetch|XMLHttpRequest|WebSocket|EventSource|localStorage|sessionStorage|indexedDB|navigator|location|importScripts|Function|eval|cookie)\b/;

/**
 * Compiles and dry-run validates a procedural Three.js script completely OFF-SCENE
 * so broken code can NEVER blank out, freeze, or flicker the active 3D viewport.
 */
export function compileAndValidateScript(
  id: string,
  version: number,
  rawCode: string,
  atmosphere: WorldAtmosphereState
): CompileResult {
  const trimmed = rawCode.trim();
  if (!trimmed) {
    return { ok: false, error: 'Leeres 3D-Skript.' };
  }

  if (FORBIDDEN_PATTERN.test(trimmed)) {
    const match = trimmed.match(FORBIDDEN_PATTERN);
    return {
      ok: false,
      error: `Nicht erlaubter Browser-Zugriff ("${match?.[0] ?? 'API'}"). Nutze nur THREE, group, helpers, state und Math.`,
    };
  }

  const group = new THREE.Group();
  group.name = `obj_${id}`;

  const safeState = Object.freeze({
    mood: atmosphere.mood,
    groundMode: atmosphere.groundMode,
    skyTopColor: atmosphere.skyTopColor,
    skyHorizonColor: atmosphere.skyHorizonColor,
  });

  try {
    const runner = new Function(
      'THREE',
      'group',
      'helpers',
      'state',
      'window',
      'document',
      'globalThis',
      'self',
      'fetch',
      'XMLHttpRequest',
      'WebSocket',
      'localStorage',
      'sessionStorage',
      'navigator',
      'location',
      `"use strict";\n${trimmed}`
    );

    const result = runner(
      THREE,
      group,
      SANDBOX_HELPERS,
      safeState,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined
    );

    const animate: SandboxAnimateFn | null =
      typeof result === 'function' ? (result as SandboxAnimateFn) : null;

    // Ensure instanced meshes don't vanish on camera rotation and enable crisp shadows
    group.traverse((child) => {
      const m = child as THREE.Mesh;
      if (m.isMesh) {
        if ((child as THREE.InstancedMesh).isInstancedMesh) {
          m.frustumCulled = false;
        }
        m.castShadow = true;
        m.receiveShadow = true;
      }
    });

    // Dry-run one frame BEFORE touching the live scene!
    if (animate) {
      animate({
        dt: 0.016,
        elapsed: 0.016,
        voiceEnergy: 0,
        group,
        THREE,
      });
    }

    return {
      ok: true,
      instance: { id, version, group, animate },
    };
  } catch (err) {
    disposeThreeTree(group);
    const message = err instanceof Error ? err.message : String(err);
    return { ok: false, error: message };
  }
}
