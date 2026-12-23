import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  compileAndValidateScript,
  disposeThreeTree,
  type CompiledObjectInstance,
} from '../lib/threeSandbox';
import type {
  SceneObjectScript,
  WorldAtmosphereState,
  WorldCameraTarget,
} from '../types/studio';

export interface SpatialViewportHandle {
  captureJpeg: (maxWidth?: number, quality?: number) => string | null;
  exportSnapshotPng: () => void;
  flyCameraTo: (target: WorldCameraTarget) => void;
  getCameraSnapshot: () => {
    position: [number, number, number];
    target: [number, number, number];
    fov: number;
  };
}

interface SpatialViewportProps {
  atmosphere: WorldAtmosphereState;
  objects: SceneObjectScript[];
  voiceEnergyRef: React.MutableRefObject<number>;
  onScriptError: (
    id: string,
    name: string,
    version: number,
    code: string,
    error: string
  ) => void;
}

// Reusable scratch objects (zero per-frame GC allocations)
const _colorA = new THREE.Color();
const _colorB = new THREE.Color();
const _vecA = new THREE.Vector3();
const _vecB = new THREE.Vector3();

const SKY_VERTEX_SHADER = `
  varying vec3 vWorldDir;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldDir = normalize(wp.xyz);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const SKY_FRAGMENT_SHADER = `
  uniform float uTime;
  uniform vec3 uTopColor;
  uniform vec3 uHorizonColor;
  uniform float uStudioMix;
  uniform float uNebulaMix;
  uniform float uStormMix;
  uniform float uAuroraMix;
  uniform float uLightning;
  varying vec3 vWorldDir;

  float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
  }
  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
      mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
      u.y
    );
  }
  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
      v += a * noise(p);
      p = p * 2.04 + vec2(1.7, 9.2);
      a *= 0.5;
    }
    return v;
  }

  void main() {
    vec3 dir = normalize(vWorldDir);
    float h = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 col = mix(uHorizonColor, uTopColor, smoothstep(0.46, 0.92, h));

    float nonStudio = 1.0 - uStudioMix;
    if (nonStudio > 0.01) {
      vec2 skyUv = dir.xz / max(0.18, dir.y + 0.28);
      float skyMask = smoothstep(-0.04, 0.35, dir.y);
      float neb = fbm(skyUv * 1.15 + vec2(uTime * 0.012, -uTime * 0.008));
      float neb2 = fbm(skyUv * 2.1 - vec2(uTime * 0.015, uTime * 0.01));

      if (uNebulaMix > 0.01) {
        col += mix(vec3(0.42, 0.16, 0.72), vec3(0.06, 0.68, 0.85), neb2)
          * pow(neb, 2.0) * 0.36 * skyMask * uNebulaMix * nonStudio;
      }
      if (uAuroraMix > 0.01) {
        float wave = sin(dir.x * 5.8 + uTime * 0.6 + neb * 3.8) * 0.5 + 0.5;
        float ribbon = exp(-abs(dir.y - (0.24 + wave * 0.14)) * 9.0) * smoothstep(0.05, 0.4, neb2);
        col += mix(vec3(0.08, 0.92, 0.62), vec3(0.48, 0.24, 0.92), wave)
          * ribbon * uAuroraMix * nonStudio;
      }
      if (uStormMix > 0.01) {
        float cloud = fbm(skyUv * 2.0 + vec2(uTime * 0.08, uTime * 0.03));
        col = mix(col, vec3(0.04, 0.05, 0.1), cloud * 0.68 * uStormMix * skyMask * nonStudio);
        col += vec3(0.65, 0.82, 1.0) * uLightning * cloud * 0.75 * skyMask * uStormMix * nonStudio;
      }
    }

    gl_FragColor = vec4(col, 1.0);
  }
`;

const GROUND_VERTEX_SHADER = `
  uniform float uTime;
  uniform float uWaveHeight;
  uniform float uWaveSpeed;
  uniform float uWaterMix;
  varying vec3 vWorldPos;

  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    if (uWaterMix > 0.01) {
      float t = uTime * uWaveSpeed;
      float distFade = smoothstep(120.0, 10.0, length(wp.xz));
      float w1 = sin(wp.x * 0.28 + t * 1.1) * cos(wp.z * 0.22 + t * 0.9);
      float w2 = sin((wp.x * 0.48 - wp.z * 0.44) + t * 1.55) * 0.5;
      wp.y += (w1 + w2) * uWaveHeight * uWaterMix * distFade;
    }
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const GROUND_FRAGMENT_SHADER = `
  uniform float uTime;
  uniform float uStudioMix;
  uniform float uWaterMix;
  uniform float uGridVisible;
  uniform float uWaveHeight;
  uniform float uWaveSpeed;
  uniform vec3 uGridColor;
  uniform vec3 uWaterColor;
  uniform vec3 uHorizonColor;
  uniform float uFogDensity;
  varying vec3 vWorldPos;

  void main() {
    vec2 p = vWorldPos.xz;
    float centerDist = length(p);
    float camDist = length(cameraPosition - vWorldPos);
    float fogFactor = clamp(1.0 - exp(-pow(camDist * uFogDensity * 1.12, 2.0)), 0.0, 1.0);

    // Subtle anti-aliased architectural studio floor
    vec3 studioFloor = vec3(0.985, 0.99, 1.0);
    vec2 coord = p / 2.5;
    vec2 gridDeriv = max(fwidth(coord), vec2(0.002));
    vec2 gridCell = abs(fract(coord - 0.5) - 0.5) / gridDeriv;
    float gridLine = (1.0 - min(min(gridCell.x, gridCell.y), 1.0)) * uGridVisible;
    float radialFade = exp(-centerDist * 0.022);
    vec3 studioCol = mix(studioFloor, uGridColor, gridLine * 0.52 * radialFade);

    // Reflective water / atmospheric ground
    float t = uTime * uWaveSpeed;
    float eps = 0.25;
    float dx = (
      cos((p.x + eps) * 0.28 + t * 1.1) * 0.28 * cos(p.y * 0.22 + t * 0.9) +
      cos(((p.x + eps) * 0.48 - p.y * 0.44) + t * 1.55) * 0.24
    ) * (0.4 + uWaveHeight) * uWaterMix;
    float dz = (
      -sin(p.x * 0.28 + t * 1.1) * sin((p.y + eps) * 0.22 + t * 0.9) * 0.22 -
      cos((p.x * 0.48 - (p.y + eps) * 0.44) + t * 1.55) * 0.22
    ) * (0.4 + uWaveHeight) * uWaterMix;
    vec3 N = normalize(vec3(-dx, 1.0, -dz));
    vec3 V = normalize(cameraPosition - vWorldPos);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    vec3 R = reflect(-V, N);
    vec3 skyReflect = mix(uHorizonColor * 1.08, uWaterColor * 0.55, clamp(R.y * 1.8, 0.0, 1.0));
    vec3 darkGround = mix(uWaterColor, skyReflect, 0.24 + fresnel * 0.62);
    darkGround += uGridColor * gridLine * exp(-centerDist * 0.016) * 0.65;

    vec3 L = normalize(vec3(-0.3, 0.48, -0.82));
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 42.0) * uWaterMix;
    darkGround += vec3(0.78, 0.92, 1.0) * spec * 0.42;

    vec3 finalGround = mix(darkGround, studioCol, uStudioMix * (1.0 - uWaterMix * 0.85));
    gl_FragColor = vec4(mix(finalGround, uHorizonColor, fogFactor), 1.0);
  }
`;

const DEFAULT_CAM_POS = new THREE.Vector3(0, 5.2, 13.5);
const DEFAULT_CAM_TARGET = new THREE.Vector3(0, 2.6, 0);

interface MountedEntry {
  version: number;
  instance: CompiledObjectInstance;
  introScale: number;
  failedRuntime: boolean;
}

export const SpatialViewport = forwardRef<SpatialViewportHandle, SpatialViewportProps>(
  function SpatialViewport({ atmosphere, objects, voiceEnergyRef, onScriptError }, ref) {
    const mountRef = useRef<HTMLDivElement | null>(null);
    const [contextLost, setContextLost] = useState(false);

    const atmosphereRef = useRef(atmosphere);
    atmosphereRef.current = atmosphere;
    const objectsRef = useRef(objects);
    objectsRef.current = objects;
    const onScriptErrorRef = useRef(onScriptError);
    onScriptErrorRef.current = onScriptError;

    // Shared imperative refs owned by the WebGL lifecycle
    const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
    const sceneRef = useRef<THREE.Scene | null>(null);
    const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
    const controlsRef = useRef<OrbitControls | null>(null);
    const objectsRootRef = useRef<THREE.Group | null>(null);
    const mountedMapRef = useRef<Map<string, MountedEntry>>(new Map());
    const attemptedFailedVersionsRef = useRef<Map<string, number>>(new Map());

    // Scripted camera glide state (cancelled immediately when user grabs the mouse)
    const camGlideRef = useRef<{
      active: boolean;
      pos: THREE.Vector3;
      target: THREE.Vector3;
      fov: number;
    }>({
      active: false,
      pos: DEFAULT_CAM_POS.clone(),
      target: DEFAULT_CAM_TARGET.clone(),
      fov: 55,
    });

    // Atomic double-buffered sync for procedural 3D scripts
    const syncObjectsRef = useRef<() => void>(() => {});

    useImperativeHandle(
      ref,
      () => ({
        captureJpeg(maxWidth = 512, quality = 0.56) {
          const renderer = rendererRef.current;
          const scene = sceneRef.current;
          const camera = cameraRef.current;
          if (!renderer || !scene || !camera) return null;
          try {
            renderer.render(scene, camera);
            const src = renderer.domElement;
            const scale = Math.min(1, maxWidth / Math.max(1, src.width));
            const w = Math.max(160, Math.round(src.width * scale));
            const h = Math.max(90, Math.round(src.height * scale));
            const tmp = document.createElement('canvas');
            tmp.width = w;
            tmp.height = h;
            const ctx = tmp.getContext('2d');
            if (!ctx) return null;
            ctx.drawImage(src, 0, 0, w, h);
            return tmp.toDataURL('image/jpeg', quality);
          } catch {
            return null;
          }
        },
        exportSnapshotPng() {
          const renderer = rendererRef.current;
          const scene = sceneRef.current;
          const camera = cameraRef.current;
          if (!renderer || !scene || !camera) return;
          try {
            renderer.render(scene, camera);
            const dataUrl = renderer.domElement.toDataURL('image/png');
            const link = document.createElement('a');
            link.download = `spatial-3d-${Date.now()}.png`;
            link.href = dataUrl;
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
          } catch {
            // silent fallback
          }
        },
        flyCameraTo(target: WorldCameraTarget) {
          const cam = cameraRef.current;
          const ctrl = controlsRef.current;
          if (!cam || !ctrl) return;
          if (target.reset) {
            camGlideRef.current.pos.copy(DEFAULT_CAM_POS);
            camGlideRef.current.target.copy(DEFAULT_CAM_TARGET);
            camGlideRef.current.fov = 55;
            camGlideRef.current.active = true;
            return;
          }
          camGlideRef.current.pos.copy(
            target.position ? _vecA.set(...target.position) : cam.position
          );
          camGlideRef.current.target.copy(
            target.target ? _vecB.set(...target.target) : ctrl.target
          );
          camGlideRef.current.fov =
            typeof target.fov === 'number'
              ? THREE.MathUtils.clamp(target.fov, 32, 100)
              : cam.fov;
          camGlideRef.current.active = true;
        },
        getCameraSnapshot() {
          const cam = cameraRef.current;
          const ctrl = controlsRef.current;
          if (!cam || !ctrl) {
            return {
              position: [DEFAULT_CAM_POS.x, DEFAULT_CAM_POS.y, DEFAULT_CAM_POS.z],
              target: [DEFAULT_CAM_TARGET.x, DEFAULT_CAM_TARGET.y, DEFAULT_CAM_TARGET.z],
              fov: 55,
            };
          }
          return {
            position: [
              Number(cam.position.x.toFixed(2)),
              Number(cam.position.y.toFixed(2)),
              Number(cam.position.z.toFixed(2)),
            ],
            target: [
              Number(ctrl.target.x.toFixed(2)),
              Number(ctrl.target.y.toFixed(2)),
              Number(ctrl.target.z.toFixed(2)),
            ],
            fov: Math.round(cam.fov),
          };
        },
      }),
      []
    );

    // Mount Three.js WebGL2 engine ONCE (zero teardowns on state changes)
    useEffect(() => {
      const container = mountRef.current;
      if (!container) return;

      const isSoftwareGl = (() => {
        try {
          const gl = document.createElement('canvas').getContext('webgl2');
          if (!gl) return true;
          const ext = gl.getExtension('WEBGL_debug_renderer_info');
          const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
          const gpu = String(gl.getParameter(param));
          gl.getExtension('WEBGL_lose_context')?.loseContext();
          return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
        } catch {
          return false;
        }
      })();

      const width = container.clientWidth || window.innerWidth;
      const height = container.clientHeight || window.innerHeight;

      const renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: false,
      });
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = atmosphereRef.current.exposure;
      renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
      renderer.setSize(width, height);
      renderer.shadowMap.enabled = !isSoftwareGl;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      container.appendChild(renderer.domElement);
      rendererRef.current = renderer;

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(atmosphereRef.current.skyHorizonColor);
      scene.fog = new THREE.FogExp2(
        atmosphereRef.current.skyHorizonColor,
        atmosphereRef.current.fogDensity
      );
      sceneRef.current = scene;

      // Studio PBR Environment Reflections (RoomEnvironment)
      const pmrem = new THREE.PMREMGenerator(renderer);
      const envRt = pmrem.fromScene(new RoomEnvironment(), 0.04);
      scene.environment = envRt.texture;
      pmrem.dispose();

      const camera = new THREE.PerspectiveCamera(55, width / height, 0.1, 450);
      camera.position.copy(DEFAULT_CAM_POS);
      cameraRef.current = camera;

      // Butter-smooth mouse camera: rotate, zoom deep into details, right-drag pan
      const controls = new OrbitControls(camera, renderer.domElement);
      controls.target.copy(DEFAULT_CAM_TARGET);
      controls.enableDamping = !isSoftwareGl;
      controls.dampingFactor = 0.065;
      controls.enablePan = true;
      controls.screenSpacePanning = true;
      controls.zoomSpeed = 1.15;
      controls.rotateSpeed = 0.8;
      controls.minDistance = 0.6;
      controls.maxDistance = 120;
      controls.maxPolarAngle = Math.PI * 0.495;
      controls.update();
      controlsRef.current = controls;

      // Cancel scripted camera fly-to the instant the user moves the mouse
      const onControlStart = () => {
        camGlideRef.current.active = false;
      };
      controls.addEventListener('start', onControlStart);

      // 3-Point Warm/Cool Studio Lighting Rig
      const hemiLight = new THREE.HemisphereLight('#f8fafc', '#cbd5e1', 0.95);
      scene.add(hemiLight);

      const keyLight = new THREE.DirectionalLight('#fffaf0', 2.1);
      keyLight.position.set(12, 20, 14);
      if (!isSoftwareGl) {
        keyLight.castShadow = true;
        keyLight.shadow.mapSize.set(2048, 2048);
        keyLight.shadow.camera.near = 1;
        keyLight.shadow.camera.far = 70;
        keyLight.shadow.camera.left = -22;
        keyLight.shadow.camera.right = 22;
        keyLight.shadow.camera.top = 22;
        keyLight.shadow.camera.bottom = -22;
        keyLight.shadow.bias = -0.0005;
        keyLight.shadow.normalBias = 0.02;
      }
      scene.add(keyLight);

      const rimLight = new THREE.DirectionalLight('#94a3b8', 0.9);
      rimLight.position.set(-14, 10, -16);
      scene.add(rimLight);

      // Sky Dome
      const skyUniforms = {
        uTime: { value: 0 },
        uTopColor: { value: new THREE.Color(atmosphereRef.current.skyTopColor) },
        uHorizonColor: { value: new THREE.Color(atmosphereRef.current.skyHorizonColor) },
        uStudioMix: { value: 1.0 },
        uNebulaMix: { value: 0.0 },
        uStormMix: { value: 0.0 },
        uAuroraMix: { value: 0.0 },
        uLightning: { value: 0.0 },
      };
      const skyMesh = new THREE.Mesh(
        new THREE.SphereGeometry(220, 32, 20),
        new THREE.ShaderMaterial({
          uniforms: skyUniforms,
          vertexShader: SKY_VERTEX_SHADER,
          fragmentShader: SKY_FRAGMENT_SHADER,
          side: THREE.BackSide,
          depthWrite: false,
        })
      );
      scene.add(skyMesh);

      // Ground / Studio Grid / Reflective Water Plane
      const groundUniforms = {
        uTime: { value: 0 },
        uStudioMix: { value: 1.0 },
        uWaterMix: { value: 0.0 },
        uGridVisible: { value: 1.0 },
        uWaveHeight: { value: 0.15 },
        uWaveSpeed: { value: 0.9 },
        uGridColor: { value: new THREE.Color(atmosphereRef.current.gridColor) },
        uWaterColor: { value: new THREE.Color(atmosphereRef.current.waterColor) },
        uHorizonColor: { value: new THREE.Color(atmosphereRef.current.skyHorizonColor) },
        uFogDensity: { value: atmosphereRef.current.fogDensity },
      };
      const groundGeo = new THREE.PlaneGeometry(260, 260, 96, 96);
      groundGeo.rotateX(-Math.PI / 2);
      const groundMesh = new THREE.Mesh(
        groundGeo,
        new THREE.ShaderMaterial({
          uniforms: groundUniforms,
          vertexShader: GROUND_VERTEX_SHADER,
          fragmentShader: GROUND_FRAGMENT_SHADER,
        })
      );
      groundMesh.position.y = -0.02;
      scene.add(groundMesh);

      // Shadow-receiving transparent studio plane right at y=0
      const shadowCatcher = new THREE.Mesh(
        new THREE.PlaneGeometry(60, 60).rotateX(-Math.PI / 2),
        new THREE.ShadowMaterial({ opacity: 0.14 })
      );
      shadowCatcher.receiveShadow = true;
      shadowCatcher.position.y = 0.002;
      scene.add(shadowCatcher);

      // Subtle Starfield (faded in smoothly only when starIntensity > 0)
      const starCount = 1400;
      const starPos = new Float32Array(starCount * 3);
      for (let i = 0; i < starCount; i++) {
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(0.12 + Math.random() * 0.88);
        const r = 135 + Math.random() * 55;
        starPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
        starPos[i * 3 + 1] = r * Math.cos(phi);
        starPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
      }
      const starGeo = new THREE.BufferGeometry();
      starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
      const starMat = new THREE.PointsMaterial({
        color: 0xe2e8f0,
        size: 0.75,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const stars = new THREE.Points(starGeo, starMat);
      scene.add(stars);

      // Container for all dynamically programmed 3D objects
      const objectsRoot = new THREE.Group();
      objectsRoot.name = 'dynamic_world_objects';
      scene.add(objectsRoot);
      objectsRootRef.current = objectsRoot;

      // Atomic Double-Buffered Hot-Swap Routine
      syncObjectsRef.current = () => {
        const currentList = objectsRef.current;
        const mounted = mountedMapRef.current;
        const attemptedFailed = attemptedFailedVersionsRef.current;
        const keepIds = new Set(currentList.map((o) => o.id));

        // 1. Remove deleted objects
        for (const [id, entry] of mounted.entries()) {
          if (!keepIds.has(id)) {
            objectsRoot.remove(entry.instance.group);
            disposeThreeTree(entry.instance.group);
            mounted.delete(id);
            attemptedFailed.delete(id);
          }
        }

        // 2. Compile & atomically swap any new/updated objects OFF-SCENE
        for (const obj of currentList) {
          const existing = mounted.get(obj.id);
          if (existing) {
            existing.instance.group.visible = obj.enabled;
            if (existing.version === obj.version) continue;
          }

          if (attemptedFailed.get(obj.id) === obj.version) {
            continue;
          }

          const compiled = compileAndValidateScript(
            obj.id,
            obj.version,
            obj.code,
            atmosphereRef.current
          );

          if (compiled.ok && compiled.instance) {
            attemptedFailed.delete(obj.id);
            compiled.instance.group.visible = obj.enabled;

            if (existing) {
              // Seamless in-place hot-swap (zero flicker, zero scale pop!)
              objectsRoot.remove(existing.instance.group);
              disposeThreeTree(existing.instance.group);
              objectsRoot.add(compiled.instance.group);
              mounted.set(obj.id, {
                version: obj.version,
                instance: compiled.instance,
                introScale: 1,
                failedRuntime: false,
              });
            } else {
              // Brand new object: gentle 0.94 -> 1.0 entrance
              compiled.instance.group.scale.multiplyScalar(0.94);
              objectsRoot.add(compiled.instance.group);
              mounted.set(obj.id, {
                version: obj.version,
                instance: compiled.instance,
                introScale: 0.94,
                failedRuntime: false,
              });
            }
          } else {
            // Broken code: KEEP previous working object undisturbed & report silently for auto-heal!
            attemptedFailed.set(obj.id, obj.version);
            onScriptErrorRef.current(
              obj.id,
              obj.name,
              obj.version,
              obj.code,
              compiled.error ?? 'Kompilierungsfehler'
            );
          }
        }
      };

      // Initial sync
      syncObjectsRef.current();

      // Context loss safety
      const onContextLost = (e: Event) => {
        e.preventDefault();
        setContextLost(true);
      };
      const onContextRestored = () => {
        setContextLost(false);
      };
      renderer.domElement.addEventListener('webglcontextlost', onContextLost);
      renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

      // Resize observer
      const onResize = () => {
        if (!container) return;
        const w = container.clientWidth || window.innerWidth;
        const h = container.clientHeight || window.innerHeight;
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      };
      window.addEventListener('resize', onResize);

      // Render Loop (hardware rAF vs software WebGL afterDraw pacing)
      const clock = new THREE.Clock();
      let elapsed = 0;
      let frameId = 0;
      let disposed = false;

      const afterDraw = (cb: () => void) => {
        const gl = renderer.getContext() as WebGL2RenderingContext;
        const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
        const poll = () => {
          if (disposed) return;
          const st = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
          if (st === gl.UNSIGNALED) {
            frameId = window.setTimeout(poll, 5);
          } else {
            if (sync) gl.deleteSync(sync);
            frameId = window.setTimeout(cb, 80);
          }
        };
        frameId = window.setTimeout(poll, 5);
      };

      const tick = () => {
        if (disposed) return;
        const dt = Math.min(clock.getDelta(), 0.05);
        elapsed += dt;

        const atmo = atmosphereRef.current;
        const dampRate = 3.2;

        // Smooth atmospheric transitions (never snaps or flickers!)
        const isStudio = atmo.mood === 'studio';
        const isWater = atmo.groundMode === 'water';
        const isVoid = atmo.groundMode === 'void';

        skyUniforms.uTime.value = elapsed;
        skyUniforms.uTopColor.value.lerp(_colorA.set(atmo.skyTopColor), 1 - Math.exp(-dampRate * dt));
        skyUniforms.uHorizonColor.value.lerp(
          _colorB.set(atmo.skyHorizonColor),
          1 - Math.exp(-dampRate * dt)
        );
        skyUniforms.uStudioMix.value = THREE.MathUtils.damp(
          skyUniforms.uStudioMix.value,
          isStudio ? 1 : 0,
          dampRate,
          dt
        );
        skyUniforms.uNebulaMix.value = THREE.MathUtils.damp(
          skyUniforms.uNebulaMix.value,
          atmo.mood === 'nebula' ? 1 : 0,
          dampRate,
          dt
        );
        skyUniforms.uStormMix.value = THREE.MathUtils.damp(
          skyUniforms.uStormMix.value,
          atmo.mood === 'storm' ? 1 : 0,
          dampRate,
          dt
        );
        skyUniforms.uAuroraMix.value = THREE.MathUtils.damp(
          skyUniforms.uAuroraMix.value,
          atmo.mood === 'aurora' ? 1 : 0,
          dampRate,
          dt
        );
        const stormFlash =
          atmo.mood === 'storm' && Math.sin(elapsed * 3.7) * Math.sin(elapsed * 11.3) > 0.94
            ? 0.95
            : 0;
        skyUniforms.uLightning.value = THREE.MathUtils.damp(
          skyUniforms.uLightning.value,
          stormFlash,
          14,
          dt
        );

        // Ground & fog
        groundMesh.visible = !isVoid;
        shadowCatcher.visible = isStudio && !isWater && !isVoid;
        groundUniforms.uTime.value = elapsed;
        groundUniforms.uStudioMix.value = skyUniforms.uStudioMix.value;
        groundUniforms.uWaterMix.value = THREE.MathUtils.damp(
          groundUniforms.uWaterMix.value,
          isWater ? 1 : 0,
          dampRate,
          dt
        );
        groundUniforms.uGridVisible.value = THREE.MathUtils.damp(
          groundUniforms.uGridVisible.value,
          atmo.gridVisible ? 1 : 0,
          dampRate,
          dt
        );
        groundUniforms.uWaveHeight.value = THREE.MathUtils.damp(
          groundUniforms.uWaveHeight.value,
          atmo.waveHeight,
          dampRate,
          dt
        );
        groundUniforms.uWaveSpeed.value = THREE.MathUtils.damp(
          groundUniforms.uWaveSpeed.value,
          atmo.waveSpeed,
          dampRate,
          dt
        );
        groundUniforms.uGridColor.value.lerp(_colorA.set(atmo.gridColor), 1 - Math.exp(-dampRate * dt));
        groundUniforms.uWaterColor.value.lerp(_colorB.set(atmo.waterColor), 1 - Math.exp(-dampRate * dt));
        groundUniforms.uHorizonColor.value.copy(skyUniforms.uHorizonColor.value);
        groundUniforms.uFogDensity.value = THREE.MathUtils.damp(
          groundUniforms.uFogDensity.value,
          atmo.fogDensity,
          dampRate,
          dt
        );

        if (scene.background instanceof THREE.Color) {
          scene.background.copy(skyUniforms.uHorizonColor.value);
        }
        if (scene.fog instanceof THREE.FogExp2) {
          scene.fog.color.copy(skyUniforms.uHorizonColor.value);
          scene.fog.density = groundUniforms.uFogDensity.value;
        }

        // Lighting & Exposure
        keyLight.intensity = THREE.MathUtils.damp(keyLight.intensity, atmo.keyIntensity, dampRate, dt);
        keyLight.color.lerp(_colorA.set(atmo.keyColor), 1 - Math.exp(-dampRate * dt));
        rimLight.color.lerp(_colorB.set(atmo.rimColor), 1 - Math.exp(-dampRate * dt));
        hemiLight.intensity = THREE.MathUtils.damp(
          hemiLight.intensity,
          atmo.ambientIntensity,
          dampRate,
          dt
        );
        renderer.toneMappingExposure = THREE.MathUtils.damp(
          renderer.toneMappingExposure,
          atmo.exposure,
          dampRate,
          dt
        );

        // Stars
        starMat.opacity = THREE.MathUtils.damp(
          starMat.opacity,
          isStudio ? 0 : Math.min(1, atmo.starIntensity),
          2.5,
          dt
        );
        stars.visible = starMat.opacity > 0.01;
        if (stars.visible) {
          stars.rotation.y = elapsed * 0.006;
        }

        // Smooth camera glide (cancelled immediately on user drag/zoom)
        const glide = camGlideRef.current;
        if (glide.active) {
          const factor = 1 - Math.exp(-4.2 * dt);
          camera.position.lerp(glide.pos, factor);
          controls.target.lerp(glide.target, factor);
          if (Math.abs(camera.fov - glide.fov) > 0.05) {
            camera.fov = THREE.MathUtils.damp(camera.fov, glide.fov, 4.2, dt);
            camera.updateProjectionMatrix();
          }
          if (
            camera.position.distanceToSquared(glide.pos) < 0.002 &&
            controls.target.distanceToSquared(glide.target) < 0.002 &&
            Math.abs(camera.fov - glide.fov) < 0.08
          ) {
            glide.active = false;
          }
        }
        controls.update();

        // Advance all live procedural 3D objects in isolated try/catch
        const voiceEnergy = voiceEnergyRef.current;
        for (const [id, entry] of mountedMapRef.current.entries()) {
          if (!entry.instance.group.visible) continue;

          if (entry.introScale < 0.999) {
            const nextScale = THREE.MathUtils.damp(entry.introScale, 1, 8, dt);
            const ratio = nextScale / Math.max(0.01, entry.introScale);
            entry.instance.group.scale.multiplyScalar(ratio);
            entry.introScale = nextScale;
          }

          if (entry.instance.animate && !entry.failedRuntime) {
            try {
              entry.instance.animate({
                dt,
                elapsed,
                voiceEnergy,
                group: entry.instance.group,
                THREE,
              });
            } catch (err) {
              // Keep mesh rendered calmly on screen while backend auto-heals!
              entry.failedRuntime = true;
              const objMeta = objectsRef.current.find((o) => o.id === id);
              if (objMeta) {
                onScriptErrorRef.current(
                  id,
                  objMeta.name,
                  objMeta.version,
                  objMeta.code,
                  err instanceof Error ? err.message : String(err)
                );
              }
            }
          }
        }

        renderer.render(scene, camera);

        if (isSoftwareGl) {
          afterDraw(tick);
        } else {
          frameId = window.requestAnimationFrame(tick);
        }
      };

      frameId = window.requestAnimationFrame(tick);

      return () => {
        disposed = true;
        window.cancelAnimationFrame(frameId);
        window.clearTimeout(frameId);
        window.removeEventListener('resize', onResize);
        controls.removeEventListener('start', onControlStart);
        controls.dispose();
        renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
        renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);

        for (const entry of mountedMapRef.current.values()) {
          disposeThreeTree(entry.instance.group);
        }
        mountedMapRef.current.clear();
        attemptedFailedVersionsRef.current.clear();
        disposeThreeTree(skyMesh);
        disposeThreeTree(groundMesh);
        disposeThreeTree(shadowCatcher);
        disposeThreeTree(stars);
        envRt.dispose();
        renderer.dispose();
        if (renderer.domElement.parentNode === container) {
          container.removeChild(renderer.domElement);
        }
        rendererRef.current = null;
        sceneRef.current = null;
        cameraRef.current = null;
        controlsRef.current = null;
        objectsRootRef.current = null;
      };
    }, [voiceEnergyRef]);

    // Trigger atomic off-scene hot-swap whenever objects array changes
    useEffect(() => {
      syncObjectsRef.current();
    }, [objects]);

    return (
      <div
        ref={mountRef}
        className="relative w-full h-full cursor-grab active:cursor-grabbing"
      >
        {contextLost && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-50 text-slate-600 text-sm">
            3D-Ansicht wird wiederhergestellt…
          </div>
        )}
      </div>
    );
  }
);
