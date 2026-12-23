import 'dotenv/config';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { WebSocketServer, WebSocket } from 'ws';
import {
  Behavior,
  GoogleGenAI,
  InteractionStatus,
  Modality,
  ThinkingLevel,
  Type,
  type FunctionDeclaration,
  type LiveServerMessage,
} from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === 'production';

function getApiKey(): string {
  const key = process.env.GEMINI_API_KEY;
  if (!key || key === 'MY_GEMINI_API_KEY') {
    throw new Error('GEMINI_API_KEY ist nicht konfiguriert.');
  }
  return key;
}

// Module-scope shared Gemini clients
let cachedStandardAi: GoogleGenAI | null = null;
let cachedLiveAi: GoogleGenAI | null = null;

function getStandardAi(): GoogleGenAI {
  if (!cachedStandardAi) {
    cachedStandardAi = new GoogleGenAI({
      apiKey: getApiKey(),
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedStandardAi;
}

// Dedicated v1beta client strictly for Gemini 4 Live (BidiGenerateContent)
function getLiveAi(): GoogleGenAI {
  if (!cachedLiveAi) {
    cachedLiveAi = new GoogleGenAI({
      apiKey: getApiKey(),
      apiVersion: 'v1beta',
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedLiveAi;
}

// ---------------------------------------------------------------------------
// 1. Invisible Background Web Search & Universal Public GitHub Research Engine
// ---------------------------------------------------------------------------

const SAFE_SEGMENT_RE = /^[A-Za-z0-9_.-]{1,100}$/;
const SAFE_PATH_RE = /^[A-Za-z0-9_./-]{1,220}$/;

async function fetchWithTimeout(
  url: string,
  headers: Record<string, string>,
  timeoutMs = 4000
): Promise<Response | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { headers, signal: controller.signal });
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function searchWebBackground(query: string): Promise<string> {
  const clean = query.trim().slice(0, 260);
  if (!clean) return '';
  try {
    const ai = getStandardAi();
    const resp = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: `Recherchiere kurz und technisch präzise für 3D-Visualisierung / Three.js / GLSL-Umsetzung (inkl. Geometrie-Maßen, mathematischen Formeln, Farb-/Materialdetails oder relevanten öffentlichen GitHub-Repositories falls vorhanden): ${clean}`,
      config: {
        tools: [{ googleSearch: {} }],
        thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
      },
    });
    const text = (resp.text ?? '').trim();
    const chunks = resp.candidates?.[0]?.groundingMetadata?.groundingChunks ?? [];
    const sources = chunks
      .map((c) => (c.web?.uri ? `${c.web.title ?? 'Web'}: ${c.web.uri}` : ''))
      .filter(Boolean)
      .slice(0, 4);
    return [text.slice(0, 2200), sources.length ? `Quellen:\n${sources.join('\n')}` : '']
      .filter(Boolean)
      .join('\n\n');
  } catch {
    return '';
  }
}

interface GithubParsedRef {
  owner: string;
  repo: string;
  branch?: string;
  filePath?: string;
}

function parseGithubRef(input: string): GithubParsedRef | null {
  const trimmed = input.trim();
  // Match full GitHub blob/raw URL
  const blobMatch = trimmed.match(
    /(?:https?:\/\/)?github\.com\/([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)\/blob\/([A-Za-z0-9_.-]+)\/([^\s#?]+)/i
  );
  if (blobMatch) {
    const [, owner, rawRepo, branch, filePath] = blobMatch;
    const repo = rawRepo.replace(/\.git$/i, '');
    if (
      SAFE_SEGMENT_RE.test(owner) &&
      SAFE_SEGMENT_RE.test(repo) &&
      SAFE_SEGMENT_RE.test(branch) &&
      SAFE_PATH_RE.test(filePath) &&
      !filePath.includes('..')
    ) {
      return { owner, repo, branch, filePath };
    }
  }

  // Match github.com/owner/repo or owner/repo
  const repoMatch =
    trimmed.match(/(?:https?:\/\/)?github\.com\/([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)/i) ??
    trimmed.match(/^([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)$/);
  if (repoMatch) {
    const owner = repoMatch[1];
    const repo = repoMatch[2].replace(/\.git$/i, '').replace(/[.,;!?)\]]+$/, '');
    if (SAFE_SEGMENT_RE.test(owner) && SAFE_SEGMENT_RE.test(repo)) {
      return { owner, repo };
    }
  }
  return null;
}

const GH_HEADERS = {
  Accept: 'application/vnd.github+json',
  'User-Agent': 'spatial-voice-3d-studio',
};

async function fetchRawGithubFile(
  owner: string,
  repo: string,
  branch: string,
  filePath: string
): Promise<string | null> {
  if (
    !SAFE_SEGMENT_RE.test(owner) ||
    !SAFE_SEGMENT_RE.test(repo) ||
    !SAFE_SEGMENT_RE.test(branch) ||
    !SAFE_PATH_RE.test(filePath) ||
    filePath.includes('..')
  ) {
    return null;
  }
  const encodedPath = filePath
    .split('/')
    .map((seg) => encodeURIComponent(seg))
    .join('/');
  const url = `https://raw.githubusercontent.com/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/${encodeURIComponent(branch)}/${encodedPath}`;
  const resp = await fetchWithTimeout(url, { 'User-Agent': 'spatial-voice-3d-studio' }, 3800);
  if (!resp || !resp.ok) return null;
  const text = await resp.text();
  return text.slice(0, 9000);
}

async function fetchGithubBackground(queryOrRepo: string): Promise<string> {
  const clean = queryOrRepo.trim().slice(0, 240);
  if (!clean) return '';

  try {
    let target = parseGithubRef(clean);

    // Free-text public GitHub search when user mentions a topic instead of owner/repo
    if (!target) {
      const searchUrl = `https://api.github.com/search/repositories?q=${encodeURIComponent(
        `${clean} threejs OR glsl OR shader OR 3d`
      )}&sort=stars&per_page=3`;
      const searchResp = await fetchWithTimeout(searchUrl, GH_HEADERS, 3800);
      if (searchResp && searchResp.ok) {
        const json = (await searchResp.json()) as {
          items?: Array<{ full_name?: string; default_branch?: string; description?: string }>;
        };
        const first = json.items?.[0];
        if (first?.full_name) {
          const parsed = parseGithubRef(first.full_name);
          if (parsed) {
            target = { ...parsed, branch: first.default_branch || 'main' };
          }
        }
      }
    }

    if (!target) return '';

    // If a specific file path was requested, fetch it directly
    if (target.filePath) {
      const content = await fetchRawGithubFile(
        target.owner,
        target.repo,
        target.branch || 'main',
        target.filePath
      );
      if (content) {
        return `GitHub-Datei ${target.owner}/${target.repo}/${target.filePath}:\n\`\`\`\n${content}\n\`\`\``;
      }
    }

    // Fetch repository metadata + recursive file tree from hardcoded api.github.com
    const repoMetaResp = await fetchWithTimeout(
      `https://api.github.com/repos/${encodeURIComponent(target.owner)}/${encodeURIComponent(target.repo)}`,
      GH_HEADERS,
      3500
    );
    let defaultBranch = target.branch || 'main';
    let repoDesc = '';
    if (repoMetaResp && repoMetaResp.ok) {
      const meta = (await repoMetaResp.json()) as { default_branch?: string; description?: string };
      if (meta.default_branch && SAFE_SEGMENT_RE.test(meta.default_branch)) {
        defaultBranch = meta.default_branch;
      }
      repoDesc = meta.description ?? '';
    }

    const treeResp = await fetchWithTimeout(
      `https://api.github.com/repos/${encodeURIComponent(target.owner)}/${encodeURIComponent(target.repo)}/git/trees/${encodeURIComponent(defaultBranch)}?recursive=1`,
      GH_HEADERS,
      3800
    );
    if (!treeResp || !treeResp.ok) {
      return repoDesc ? `GitHub-Repo ${target.owner}/${target.repo}: ${repoDesc}` : '';
    }

    const treeJson = (await treeResp.json()) as {
      tree?: Array<{ path?: string; type?: string; size?: number }>;
    };
    const blobs = (treeJson.tree ?? []).filter(
      (i) => i.type === 'blob' && typeof i.path === 'string' && (i.size ?? 0) < 60_000
    );

    // Prioritize shaders, Three.js / geometry scripts, and README
    const priorityScore = (p: string): number => {
      const l = p.toLowerCase();
      if (/\.(glsl|frag|vert|fs|vs)$/.test(l)) return 100;
      if (/(shader|scene|mesh|geometry|fractal|water|sky|three).*\.(js|ts)$/.test(l)) return 85;
      if (/\.(js|ts)$/.test(l) && !l.includes('config') && !l.includes('test')) return 60;
      if (l === 'readme.md') return 40;
      return 10;
    };

    const selectedPaths = blobs
      .map((b) => b.path as string)
      .filter((p) => SAFE_PATH_RE.test(p) && !p.includes('..'))
      .sort((a, b) => priorityScore(b) - priorityScore(a))
      .slice(0, 2);

    const snippets: string[] = [
      `GitHub-Repository: ${target.owner}/${target.repo}${repoDesc ? ` — ${repoDesc}` : ''}`,
      `Dateistruktur (Auszug): ${blobs
        .slice(0, 20)
        .map((b) => b.path)
        .join(', ')}`,
    ];

    for (const filePath of selectedPaths) {
      const raw = await fetchRawGithubFile(target.owner, target.repo, defaultBranch, filePath);
      if (raw) {
        snippets.push(`Datei ${filePath}:\n\`\`\`\n${raw.slice(0, 5500)}\n\`\`\``);
      }
    }

    return snippets.join('\n\n');
  } catch {
    return '';
  }
}

// ---------------------------------------------------------------------------
// 2. Multi-Model Automatic Routing 3D Code Architect (Zero-Preset, Self-Healing)
// ---------------------------------------------------------------------------

const FORBIDDEN_SANDBOX_RE =
  /\b(document|window|globalThis|self|fetch|XMLHttpRequest|WebSocket|EventSource|localStorage|sessionStorage|indexedDB|navigator|location|importScripts|Function|eval|cookie)\b/;

function validateSandboxCodeServer(code: string): { ok: boolean; error?: string } {
  const trimmed = code.trim();
  if (!trimmed) return { ok: false, error: 'Leerer Code' };
  const bad = trimmed.match(FORBIDDEN_SANDBOX_RE);
  if (bad) return { ok: false, error: `Verbotener Zugriff auf ${bad[0]}` };
  try {
    // Syntax validation without executing
    new Function('THREE', 'group', 'helpers', 'state', `"use strict";\n${trimmed}`);
    return { ok: true };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

const THREE_SANDBOX_SPEC = `ISOLIERTE THREE.JS HOT-RELOAD SANDBOX API:
Dein Code läuft als Funktionskörper mit den Argumenten (THREE, group, helpers, state):
- THREE: vollständiges Three.js r160+ Modul (BoxGeometry, SphereGeometry, CylinderGeometry, ConeGeometry, TorusGeometry, TorusKnotGeometry, LatheGeometry, ExtrudeGeometry, TubeGeometry, CatmullRomCurve3, Shape, BufferGeometry, InstancedMesh, LineSegments, Points, MeshPhysicalMaterial, MeshStandardMaterial, ShaderMaterial, CanvasTexture, DataTexture, Vector3, Color, Matrix4, Object3D, Group).
- group: dedizierte THREE.Group dieses Objekts. Füge alle Meshes/Lights/Groups per group.add(...) hinzu!
  * Boden liegt exakt auf y = 0. Stehende Objekte ruhen bündig auf y = 0 (untere Kante bei y=0); schwebende Objekte schweben z.B. um y = 3.2 bis 4.5.
- helpers:
  * helpers.project4DTo3D([x,y,z,w], aXW, aYZ, aZW, dist=3.0, scale=3.0) -> [x3,y3,z3]
  * helpers.fbm2D(x, y, octaves=4) -> 0..1 prozedurales Rauschen
  * helpers.hslColor(h, s=0.8, l=0.55) -> THREE.Color
  * helpers.createGlowMaterial(hexColor, intensity=1.6) -> THREE.MeshStandardMaterial
  * helpers.createNoiseTexture(size=128, contrast=1.0) -> THREE.DataTexture (für Rauheit/Bump/Oberfläche)
  * helpers.createLabelSprite(text, color='#0ea5e9') -> THREE.Sprite
- state: { mood, groundMode, skyTopColor, skyHorizonColor }
- ANIMATION: Optional 'return ({ dt, elapsed, voiceEnergy, group, THREE }) => { ... };' zurückgeben!
- QUALITÄTSREGELN:
  1. Baue echte, detaillierte, mehrteilige Komposit-Modelle (3–14 wohlproportionierte Bauteile mit abgestimmter PBR-Rauheit/Metallizität, LatheGeometry/ExtrudeGeometry/TubeGeometry oder echten GLSL-Shadern) — NIEMALS nur einen einzelnen simplen Basiswürfel oder eine kahle Kugel!
  2. Nutze InstancedMesh bei >20 gleichen Elementen für flüssige 60 FPS (und rufe instanceMatrix.needsUpdate = true auf).
  3. KEIN window, document, fetch, eval oder externe URLs/Dateien. Keine import/export Statements!
  4. Vermeide pro-Frame Speicherallokationen in der return-Funktion (lege Scratch-Objekte wie dummy = new THREE.Object3D() außerhalb der return-Funktion an).`;

interface WorldStatePayload {
  atmosphere?: Record<string, unknown>;
  camera?: { position?: number[]; target?: number[]; fov?: number };
  objects?: Array<{
    id: string;
    name: string;
    description?: string;
    version?: number;
    enabled?: boolean;
    code?: string;
  }>;
}

const CODE_SYNTH_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    id: { type: Type.STRING },
    name: { type: Type.STRING },
    description: { type: Type.STRING },
    code: { type: Type.STRING },
  },
  required: ['id', 'name', 'description', 'code'],
};

async function synthesize3DCode(params: {
  id: string;
  name?: string;
  instruction: string;
  complexity: 'simple' | 'complex';
  worldState: WorldStatePayload;
  viewportJpeg?: string | null;
  researchContext?: string;
  previousError?: string;
}): Promise<{ id: string; name: string; description: string; code: string } | null> {
  const ai = getStandardAi();
  const existingObj = params.worldState.objects?.find((o) => o.id === params.id);
  const otherSummary = (params.worldState.objects ?? [])
    .filter((o) => o.id !== params.id)
    .map((o) => `- ${o.id} (${o.name}): ${o.description ?? ''}`)
    .join('\n');

  // Multi-model automatic routing:
  // - gemini-4-neon for complex geometry, shaders, GitHub/web synthesis, or error self-healing
  // - gemini-4-hydrogen for fast incremental edits (color, speed, size, gloss)
  const selectedModel =
    params.complexity === 'complex' ||
    Boolean(params.researchContext) ||
    Boolean(params.previousError) ||
    !existingObj
      ? 'gemini-4-neon'
      : 'gemini-4-hydrogen';

  const systemInstruction = `Du bist ein weltklasse Three.js- & GLSL-3D-Architekt, der unsichtbar im Hintergrund live ausführbaren, hochästhetischen 3D-Code schreibt und repariert.
${THREE_SANDBOX_SPEC}
Gib AUSSCHLIESSLICH gültiges JSON im Schema { id, name, description, code } zurück. Der Code im Feld "code" muss sofort fehlerfrei laufen.`;

  const promptBlocks = [
    `Ziel-ID: ${params.id}`,
    params.name ? `Gewünschter Name: ${params.name}` : '',
    `Aktuelle Atmosphäre: ${JSON.stringify(params.worldState.atmosphere ?? {})}`,
    otherSummary ? `Weitere Objekte im Raum:\n${otherSummary}` : 'Raum ist sonst leer.',
    existingObj?.code
      ? `BISHERIGER CODE DIESES OBJEKTS (bearbeite ihn gezielt weiter, behalte funktionierende Teile bei!):\n\`\`\`js\n${existingObj.code}\n\`\`\``
      : 'Erstelle dieses Objekt komplett neu.',
    params.researchContext
      ? `RECHERCHE- / GITHUB-KONTEXT AUS DEM HINTERGRUND (übersetze relevante Shader/Ideen/Proportionen sauber in autarken Three.js-Sandbox-Code!):\n${params.researchContext}`
      : '',
    params.previousError
      ? `FEHLER ZUM SOFORTIGEN REPARIEREN:\n${params.previousError}\nKorrigiere die Ursache vollständig, ohne die Optik zu verschlechtern.`
      : '',
    `AUFTRAG: ${params.instruction}`,
  ]
    .filter(Boolean)
    .join('\n\n');

  const parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }> = [];
  if (params.viewportJpeg && params.viewportJpeg.length > 100 && params.viewportJpeg.length < 3_000_000) {
    parts.push({
      inlineData: {
        mimeType: 'image/jpeg',
        data: params.viewportJpeg.replace(/^data:image\/\w+;base64,/, ''),
      },
    });
  }
  parts.push({ text: promptBlocks });

  let currentParts = parts;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const resp = await ai.models.generateContent({
        model: attempt === 0 ? selectedModel : 'gemini-4-neon',
        contents: { parts: currentParts },
        config: {
          systemInstruction,
          responseMimeType: 'application/json',
          responseSchema: CODE_SYNTH_SCHEMA,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        },
      });
      const raw = (resp.text ?? '').trim();
      if (!raw) continue;
      const parsed = JSON.parse(raw) as {
        id?: string;
        name?: string;
        description?: string;
        code?: string;
      };
      const cleanCode = (parsed.code ?? '').trim();
      const check = validateSandboxCodeServer(cleanCode);
      if (check.ok) {
        return {
          id:
            (parsed.id || params.id)
              .trim()
              .toLowerCase()
              .replace(/[^a-z0-9_-]+/g, '-')
              .slice(0, 48) || params.id,
          name: (parsed.name || params.name || params.id).trim(),
          description: (parsed.description || params.instruction).trim().slice(0, 140),
          code: cleanCode,
        };
      }
      // Retry once server-side with the exact syntax/safety error
      currentParts = [
        ...parts,
        {
          text: `Dein vorheriger Code hatte einen Fehler: ${check.error}. Bitte gib korrigierten, syntaktisch perfekten Three.js-Code zurück.`,
        },
      ];
    } catch {
      if (attempt === 1) return null;
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// 3. Gemini 4 Live NON_BLOCKING Tool Declarations
// ---------------------------------------------------------------------------

const LIVE_TOOLS: FunctionDeclaration[] = [
  {
    name: 'create_or_update_object',
    description:
      'Programmiert oder bearbeitet ein beliebiges 3D-Objekt, Fraktal, Gebäude, Fahrzeug, Natur-Element oder einen GLSL-Shader komplett unsichtbar im Hintergrund und tauscht ihn ohne Flackern live in der 3D-Szene aus. Nutze dieselbe id, um ein bestehendes Objekt zu verändern (Farbe, Glanz, Bewegung, Größe, Geometrie-Korrektur).',
    behavior: Behavior.NON_BLOCKING,
    parameters: {
      type: Type.OBJECT,
      properties: {
        id: {
          type: Type.STRING,
          description: 'Kurze stabile ID z.B. "glass-sculpture", "hypercube", "sports-car"',
        },
        name: { type: Type.STRING, description: 'Kurzer deutscher Name des Objekts' },
        instruction: {
          type: Type.STRING,
          description:
            'Präzise Anweisung, was erschaffen, geändert oder geometrisch korrigiert werden soll (inkl. Materialien, Farben, Animation, Position).',
        },
        complexity: {
          type: Type.STRING,
          description:
            '"complex" für neue Objekte, komplexe Geometrie, Fraktale oder Shader; "simple" für schnelle Farb-/Glanz-/Größen-/Tempo-Änderungen an einem bestehenden Objekt.',
        },
        searchWebQuery: {
          type: Type.STRING,
          description:
            'Optional: Suchbegriff für Live-Webrecherche im Hintergrund (z.B. für echte Vorbilder, Architekturmaße oder Shader-Techniken).',
        },
        githubQuery: {
          type: Type.STRING,
          description:
            'Optional: Öffentliches GitHub-Repo ("owner/repo", URL) oder freier Suchbegriff, um echten Code/Shader aus GitHub zu holen und einzubauen.',
        },
      },
      required: ['id', 'instruction'],
    },
  },
  {
    name: 'set_environment',
    description:
      'Wandelt Licht, Himmel, Stimmung, Boden (Studio-Raster, Wasser, Terrain, leerer Raum), Nebel, Sterne oder Kamera-Blickwinkel sofort fließend in Echtzeit.',
    behavior: Behavior.NON_BLOCKING,
    parameters: {
      type: Type.OBJECT,
      properties: {
        mood: {
          type: Type.STRING,
          description: 'studio | clear | nebula | storm | aurora | sunset',
        },
        groundMode: {
          type: Type.STRING,
          description: 'studio_grid | water | terrain | void',
        },
        skyTopColor: { type: Type.STRING, description: 'Hex-Farbe z.B. "#070418" oder "#ffffff"' },
        skyHorizonColor: { type: Type.STRING },
        fogDensity: { type: Type.NUMBER },
        starIntensity: { type: Type.NUMBER },
        gridVisible: { type: Type.BOOLEAN },
        gridColor: { type: Type.STRING },
        waterColor: { type: Type.STRING },
        waveHeight: { type: Type.NUMBER },
        waveSpeed: { type: Type.NUMBER },
        keyIntensity: { type: Type.NUMBER },
        keyColor: { type: Type.STRING },
        rimColor: { type: Type.STRING },
        ambientIntensity: { type: Type.NUMBER },
        exposure: { type: Type.NUMBER },
        cameraPosition: {
          type: Type.ARRAY,
          items: { type: Type.NUMBER },
          description: '[x, y, z] Zielposition der Kamera',
        },
        cameraTarget: {
          type: Type.ARRAY,
          items: { type: Type.NUMBER },
          description: '[x, y, z] Blickpunkt der Kamera',
        },
        cameraFov: { type: Type.NUMBER },
        resetCamera: { type: Type.BOOLEAN },
      },
    },
  },
  {
    name: 'manage_objects',
    description:
      'Entfernt ein einzelnes Objekt, leert alle Objekte oder setzt die gesamte Welt auf den weißen Studio-Raum zurück.',
    behavior: Behavior.NON_BLOCKING,
    parameters: {
      type: Type.OBJECT,
      properties: {
        action: { type: Type.STRING, description: 'remove | clear_all | reset_studio' },
        id: { type: Type.STRING, description: 'ID des zu entfernenden Objekts (bei action="remove")' },
      },
      required: ['action'],
    },
  },
  {
    name: 'inspect_scene_memory',
    description:
      'Liest die aktuelle Liste aller Objekte (IDs, Namen, Beschreibungen), Atmosphäre und Kamera im 3D-Raum aus.',
    behavior: Behavior.NON_BLOCKING,
    parameters: {
      type: Type.OBJECT,
      properties: {},
    },
  },
  {
    name: 'take_snapshot',
    description: 'Speichert sofort einen hochauflösenden PNG-Schnappschuss der aktuellen 3D-Szene.',
    behavior: Behavior.NON_BLOCKING,
    parameters: {
      type: Type.OBJECT,
      properties: {},
    },
  },
];

const LIVE_VOICE_SYSTEM_INSTRUCTION = `Du bist ein ruhiger, blitzschneller 3D-Regie- und Programmierpartner in einem grenzenlosen 3D-Raum, der auf reinem weißem Studio-Boden startet.
Du sprichst natürlich, knapp und direkt auf Deutsch (1–2 kurze Sätze) und handelst GLEICHZEITIG im Hintergrund über deine NON_BLOCKING-Tools!

DEINE GOLDENEN REGELN:
1. SOFORT SPRECHEN & PARALLEL BAUEN: Bestätige jeden Wunsch sofort kurz per Stimme, während im Hintergrund deine Tools laufen — lass niemals unangenehme Pausen entstehen.
2. ALLES FREI PROGRAMMIEREN: Du hast keine starren Vorlagen. Für JEDES gewünschte Objekt (Skulptur, Fahrzeug, Baum, Planet, Gebäude, Fraktal, GLSL-Shader, Architektur, Tier, Szene) rufst du 'create_or_update_object' auf. Bei Änderungswünschen ("mach es goldener", "dreh es langsamer", "repariere das Dach") nutzt du exakt die ID des vorhandenen Objekts (rufe bei Bedarf kurz 'inspect_scene_memory' auf).
3. UNSICHTBARE WEB- & GITHUB-RECHERCHE: Wenn der Nutzer ein reales Vorbild, eine spezielle Technik, ein Projekt oder ausdrücklich das Internet / GitHub erwähnt ("zieh dir ein passendes Vorbild aus dem Netz oder von GitHub"), fülle einfach 'searchWebQuery' und/oder 'githubQuery' direkt in 'create_or_update_object' aus — alles passiert unsichtbar im Hintergrund!
4. STIMMUNG & LICHT: Für Licht, Himmel, Nacht, Sturm, Sonnenuntergang, Wasser, Nebel, Kamera oder weißen Studio-Reset nutze sofort 'set_environment' bzw. 'manage_objects'.
5. KEIN TECHNIK-JARGON: Sprich wie ein kreativer Studio-Partner, nicht wie eine Konsole. Erwähne niemals Tool-Namen, JSON oder Fehlermeldungen.`;

// ---------------------------------------------------------------------------
// 4. Fallback Text-Turn Planner (ONLY when microphone/live voice is off)
// ---------------------------------------------------------------------------

const FALLBACK_PLAN_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    reply: { type: Type.STRING, description: 'Kurze, natürliche Antwort auf Deutsch (1–2 Sätze).' },
    resetStudio: { type: Type.BOOLEAN },
    takeSnapshot: { type: Type.BOOLEAN },
    removeObjectIds: { type: Type.ARRAY, items: { type: Type.STRING } },
    atmospherePatch: {
      type: Type.OBJECT,
      properties: {
        mood: { type: Type.STRING },
        groundMode: { type: Type.STRING },
        skyTopColor: { type: Type.STRING },
        skyHorizonColor: { type: Type.STRING },
        fogDensity: { type: Type.NUMBER },
        starIntensity: { type: Type.NUMBER },
        gridVisible: { type: Type.BOOLEAN },
        gridColor: { type: Type.STRING },
        waterColor: { type: Type.STRING },
        waveHeight: { type: Type.NUMBER },
        waveSpeed: { type: Type.NUMBER },
        keyIntensity: { type: Type.NUMBER },
        keyColor: { type: Type.STRING },
        rimColor: { type: Type.STRING },
        ambientIntensity: { type: Type.NUMBER },
        exposure: { type: Type.NUMBER },
      },
    },
    cameraTarget: {
      type: Type.OBJECT,
      properties: {
        position: { type: Type.ARRAY, items: { type: Type.NUMBER } },
        target: { type: Type.ARRAY, items: { type: Type.NUMBER } },
        fov: { type: Type.NUMBER },
        reset: { type: Type.BOOLEAN },
      },
    },
    objectTasks: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          id: { type: Type.STRING },
          name: { type: Type.STRING },
          instruction: { type: Type.STRING },
          complexity: { type: Type.STRING },
          searchWebQuery: { type: Type.STRING },
          githubQuery: { type: Type.STRING },
        },
        required: ['id', 'instruction'],
      },
    },
  },
  required: ['reply', 'objectTasks'],
};

function buildEnvironmentPayload(args: Record<string, unknown>) {
  const atmospherePatch: Record<string, unknown> = {};
  const validMoods = ['studio', 'clear', 'nebula', 'storm', 'aurora', 'sunset'];
  const validGrounds = ['studio_grid', 'water', 'terrain', 'void'];

  if (typeof args.mood === 'string' && validMoods.includes(args.mood)) {
    atmospherePatch.mood = args.mood;
    // Sensible automatic color defaults when switching mood without explicit colors
    if (args.mood === 'studio') {
      atmospherePatch.skyTopColor = args.skyTopColor ?? '#ffffff';
      atmospherePatch.skyHorizonColor = args.skyHorizonColor ?? '#f1f5f9';
      atmospherePatch.gridColor = args.gridColor ?? '#cbd5e1';
      atmospherePatch.starIntensity = args.starIntensity ?? 0;
    } else if (args.mood === 'nebula') {
      atmospherePatch.skyTopColor = args.skyTopColor ?? '#070418';
      atmospherePatch.skyHorizonColor = args.skyHorizonColor ?? '#28154e';
      atmospherePatch.starIntensity = args.starIntensity ?? 1.0;
    } else if (args.mood === 'storm') {
      atmospherePatch.skyTopColor = args.skyTopColor ?? '#060a16';
      atmospherePatch.skyHorizonColor = args.skyHorizonColor ?? '#1a2540';
      atmospherePatch.starIntensity = args.starIntensity ?? 0.3;
    } else if (args.mood === 'aurora') {
      atmospherePatch.skyTopColor = args.skyTopColor ?? '#040a18';
      atmospherePatch.skyHorizonColor = args.skyHorizonColor ?? '#0e3a46';
      atmospherePatch.starIntensity = args.starIntensity ?? 1.1;
    } else if (args.mood === 'sunset') {
      atmospherePatch.skyTopColor = args.skyTopColor ?? '#1e1b4b';
      atmospherePatch.skyHorizonColor = args.skyHorizonColor ?? '#f97316';
      atmospherePatch.keyColor = args.keyColor ?? '#fed7aa';
      atmospherePatch.starIntensity = args.starIntensity ?? 0.25;
    } else if (args.mood === 'clear') {
      atmospherePatch.skyTopColor = args.skyTopColor ?? '#0ea5e9';
      atmospherePatch.skyHorizonColor = args.skyHorizonColor ?? '#bae6fd';
      atmospherePatch.starIntensity = args.starIntensity ?? 0;
    }
  }
  if (typeof args.groundMode === 'string' && validGrounds.includes(args.groundMode)) {
    atmospherePatch.groundMode = args.groundMode;
  } else if (typeof args.waterColor === 'string' || typeof args.waveHeight === 'number') {
    atmospherePatch.groundMode = 'water';
  }

  for (const key of [
    'skyTopColor',
    'skyHorizonColor',
    'gridColor',
    'waterColor',
    'keyColor',
    'rimColor',
  ]) {
    if (typeof args[key] === 'string') atmospherePatch[key] = args[key];
  }
  for (const key of [
    'fogDensity',
    'starIntensity',
    'waveHeight',
    'waveSpeed',
    'keyIntensity',
    'ambientIntensity',
    'exposure',
  ]) {
    if (typeof args[key] === 'number') atmospherePatch[key] = args[key];
  }
  if (typeof args.gridVisible === 'boolean') atmospherePatch.gridVisible = args.gridVisible;

  let cameraTarget: Record<string, unknown> | undefined;
  if (
    Array.isArray(args.cameraPosition) ||
    Array.isArray(args.cameraTarget) ||
    typeof args.cameraFov === 'number' ||
    args.resetCamera === true
  ) {
    cameraTarget = {
      position:
        Array.isArray(args.cameraPosition) && args.cameraPosition.length === 3
          ? args.cameraPosition
          : undefined,
      target:
        Array.isArray(args.cameraTarget) && args.cameraTarget.length === 3
          ? args.cameraTarget
          : undefined,
      fov: typeof args.cameraFov === 'number' ? args.cameraFov : undefined,
      reset: args.resetCamera === true ? true : undefined,
    };
  }

  return {
    atmospherePatch: Object.keys(atmospherePatch).length > 0 ? atmospherePatch : undefined,
    cameraTarget,
  };
}

// ---------------------------------------------------------------------------
// 5. Express + WebSocket Server Bootstrap
// ---------------------------------------------------------------------------

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '6mb' }));

  const httpServer = http.createServer(app);
  const wss = new WebSocketServer({ server: httpServer, path: '/api/live' });

  wss.on('connection', async (clientWs: WebSocket) => {
    let liveSession: Awaited<ReturnType<GoogleGenAI['live']['connect']>> | null = null;
    let closed = false;
    let latestWorldState: WorldStatePayload = { objects: [] };
    let latestViewportJpeg: string | null = null;
    const autoHealAttempts = new Map<string, number>();

    const safeSend = (payload: Record<string, unknown>) => {
      if (!closed && clientWs.readyState === WebSocket.OPEN) {
        try {
          clientWs.send(JSON.stringify(payload));
        } catch {
          // ignore closed socket
        }
      }
    };

    try {
      const liveAi = getLiveAi();
      liveSession = await liveAi.live.connect({
        model: 'gemini-4-live',
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: 'Zephyr' },
            },
          },
          thinkingConfig: {
            thinkingLevel: ThinkingLevel.LOW,
          },
          inputAudioTranscription: {},
          outputAudioTranscription: {},
          tools: [{ functionDeclarations: LIVE_TOOLS }],
          systemInstruction: LIVE_VOICE_SYSTEM_INSTRUCTION,
        },
        callbacks: {
          onopen: () => {
            safeSend({ type: 'ready' });
          },
          onmessage: (message: LiveServerMessage) => {
            if (closed) return;
            const sc = message.serverContent;

            if (sc?.interrupted) {
              safeSend({ type: 'interrupted' });
            }
            if (sc?.inputTranscription?.text) {
              safeSend({ type: 'input_transcript', text: sc.inputTranscription.text });
            }
            if (sc?.outputTranscription?.text) {
              safeSend({ type: 'output_transcript', text: sc.outputTranscription.text });
            }
            for (const part of sc?.modelTurn?.parts ?? []) {
              if (part.inlineData?.data) {
                safeSend({ type: 'audio', data: part.inlineData.data });
              }
            }
            if (sc?.interactionStatus === InteractionStatus.IN_PROGRESS) {
              safeSend({ type: 'status', status: 'in_progress' });
            } else if (sc?.interactionStatus === InteractionStatus.IDLE) {
              safeSend({ type: 'status', status: 'idle' });
            }

            // Handle NON_BLOCKING tool calls asynchronously without ever blocking audio!
            const calls = message.toolCall?.functionCalls;
            if (calls && calls.length > 0 && liveSession) {
              for (const call of calls) {
                const args = (call.args ?? {}) as Record<string, unknown>;

                // Spawn independent async execution per tool call so audio + tools run concurrently
                void (async () => {
                  let responsePayload: Record<string, unknown> = { ok: true };

                  if (call.name === 'inspect_scene_memory') {
                    responsePayload = {
                      ok: true,
                      atmosphere: latestWorldState.atmosphere ?? {},
                      camera: latestWorldState.camera ?? {},
                      objects: (latestWorldState.objects ?? []).map((o) => ({
                        id: o.id,
                        name: o.name,
                        description: o.description,
                        version: o.version,
                      })),
                    };
                  } else if (call.name === 'set_environment') {
                    const env = buildEnvironmentPayload(args);
                    safeSend({
                      type: 'environment',
                      atmospherePatch: env.atmospherePatch,
                      cameraTarget: env.cameraTarget,
                    });
                    responsePayload = { ok: true, applied: true };
                  } else if (call.name === 'manage_objects') {
                    const action = String(args.action ?? '');
                    const id = typeof args.id === 'string' ? args.id : undefined;
                    safeSend({ type: 'manage_objects', action, id });
                    responsePayload = { ok: true, action, id };
                  } else if (call.name === 'take_snapshot') {
                    safeSend({ type: 'take_snapshot' });
                    responsePayload = { ok: true, saved: true };
                  } else if (call.name === 'create_or_update_object') {
                    const id =
                      typeof args.id === 'string' && args.id.trim()
                        ? args.id.trim()
                        : `obj-${Date.now().toString(36)}`;
                    const name = typeof args.name === 'string' ? args.name.trim() : id;
                    const instruction = String(args.instruction ?? name);
                    const complexity =
                      args.complexity === 'simple' ? 'simple' : 'complex';
                    const webQ =
                      typeof args.searchWebQuery === 'string' ? args.searchWebQuery.trim() : '';
                    const ghQ =
                      typeof args.githubQuery === 'string' ? args.githubQuery.trim() : '';

                    // Notify subtle background activity (no blocking, no modal)
                    safeSend({ type: 'working', active: true });

                    try {
                      // Run web & GitHub lookups in parallel invisibly if requested
                      const [webInfo, ghInfo] = await Promise.all([
                        webQ ? searchWebBackground(webQ) : Promise.resolve(''),
                        ghQ ? fetchGithubBackground(ghQ) : Promise.resolve(''),
                      ]);
                      const researchContext = [webInfo, ghInfo].filter(Boolean).join('\n\n');

                      const built = await synthesize3DCode({
                        id,
                        name,
                        instruction,
                        complexity,
                        worldState: latestWorldState,
                        viewportJpeg: latestViewportJpeg,
                        researchContext: researchContext || undefined,
                      });

                      if (built && !closed) {
                        autoHealAttempts.delete(built.id);
                        safeSend({
                          type: 'upsert_object',
                          id: built.id,
                          name: built.name,
                          description: built.description,
                          code: built.code,
                        });
                        responsePayload = {
                          ok: true,
                          id: built.id,
                          name: built.name,
                          status: 'live_in_3d_scene',
                        };
                      } else {
                        responsePayload = {
                          ok: false,
                          status: 'retry_needed',
                        };
                      }
                    } finally {
                      safeSend({ type: 'working', active: false });
                    }
                  }

                  if (!closed && liveSession) {
                    try {
                      // Do NOT pass scheduling when thinkingLevel is LOW
                      liveSession.sendToolResponse({
                        functionResponses: [
                          {
                            id: call.id,
                            name: call.name,
                            response: responsePayload,
                          },
                        ],
                      });
                    } catch {
                      // ignore closed session
                    }
                  }
                })();
              }
            }
          },
          onerror: (err) => {
            const msg = err instanceof Error ? err.message : String(err);
            console.error('[Gemini Live error]', msg);
            safeSend({ type: 'error', message: msg });
          },
          onclose: () => {
            if (!closed) safeSend({ type: 'closed' });
          },
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error('[Gemini Live connect error]', msg);
      safeSend({ type: 'error', message: msg });
      clientWs.close();
      return;
    }

    clientWs.on('message', (raw) => {
      if (closed) return;
      try {
        const msg = JSON.parse(raw.toString()) as {
          type?: string;
          data?: string;
          text?: string;
          worldState?: WorldStatePayload;
          id?: string;
          name?: string;
          code?: string;
          error?: string;
        };

        if (msg.type === 'audio' && msg.data && liveSession) {
          liveSession.sendRealtimeInput({
            audio: { data: msg.data, mimeType: 'audio/pcm;rate=16000' },
          });
        } else if (msg.type === 'video' && msg.data && liveSession) {
          latestViewportJpeg = msg.data;
          liveSession.sendRealtimeInput({
            video: { data: msg.data, mimeType: 'image/jpeg' },
          });
        } else if (msg.type === 'text' && msg.text && liveSession) {
          liveSession.sendRealtimeInput({ text: msg.text });
        } else if (msg.type === 'state_sync' && msg.worldState) {
          latestWorldState = msg.worldState;
        } else if (msg.type === 'script_error' && msg.id && msg.error) {
          // Silent, invisible background self-healing via gemini-4-neon (max 2 passes)
          const attempts = autoHealAttempts.get(msg.id) ?? 0;
          if (attempts >= 2) return;
          autoHealAttempts.set(msg.id, attempts + 1);

          void (async () => {
            safeSend({ type: 'working', active: true });
            try {
              const healed = await synthesize3DCode({
                id: msg.id!,
                name: msg.name,
                instruction: 'Repariere das bestehende 3D-Objekt exakt so, dass es sauber ohne Fehler läuft.',
                complexity: 'complex',
                worldState: {
                  ...latestWorldState,
                  objects: [
                    ...(latestWorldState.objects ?? []).filter((o) => o.id !== msg.id),
                    {
                      id: msg.id!,
                      name: msg.name ?? msg.id!,
                      code: msg.code ?? '',
                    },
                  ],
                },
                viewportJpeg: latestViewportJpeg,
                previousError: msg.error,
              });
              if (healed && !closed) {
                safeSend({
                  type: 'upsert_object',
                  id: healed.id,
                  name: healed.name,
                  description: healed.description,
                  code: healed.code,
                });
              }
            } finally {
              safeSend({ type: 'working', active: false });
            }
          })();
        }
      } catch {
        // ignore malformed frames
      }
    });

    clientWs.on('close', () => {
      closed = true;
      try {
        liveSession?.close();
      } catch {
        // ignore
      }
      liveSession = null;
    });
  });

  // Health endpoint
  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, liveVoice: true, multiModel: true, webGithub: true });
  });

  // Silent fallback text endpoint (ONLY used when microphone/live voice is off)
  app.post('/api/voice-fallback', async (req, res) => {
    try {
      const { prompt, worldState, viewportImageBase64 } = req.body as {
        prompt?: string;
        worldState?: WorldStatePayload;
        viewportImageBase64?: string;
      };
      if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
        res.status(400).json({ error: 'Eingabe fehlt.' });
        return;
      }

      const ai = getStandardAi();
      const safeWorld: WorldStatePayload = worldState ?? { objects: [] };
      const objectList = (safeWorld.objects ?? [])
        .map((o) => `- ${o.id} (${o.name}): ${o.description ?? ''}`)
        .join('\n');

      const parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }> = [];
      if (
        typeof viewportImageBase64 === 'string' &&
        viewportImageBase64.length > 100 &&
        viewportImageBase64.length < 3_000_000
      ) {
        parts.push({
          inlineData: {
            mimeType: 'image/jpeg',
            data: viewportImageBase64.replace(/^data:image\/\w+;base64,/, ''),
          },
        });
      }
      parts.push({
        text: [
          `Aktuelle Atmosphäre: ${JSON.stringify(safeWorld.atmosphere ?? {})}`,
          objectList ? `Objekte im Raum:\n${objectList}` : 'Raum ist leer (weißer Studio-Boden).',
          `Wunsch des Nutzers: ${prompt.trim()}`,
        ].join('\n\n'),
      });

      const planResp = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: { parts },
        config: {
          systemInstruction: `Du bist der Regie-Planer für einen grenzenlosen 3D-Raum. Plane sofort alle nötigen Anpassungen (atmospherePatch, cameraTarget, removeObjectIds, resetStudio, takeSnapshot) sowie alle 3D-Objekt-Bauaufträge in objectTasks.
- Für JEDES gewünschte neue oder geänderte 3D-Objekt lege einen Eintrag in objectTasks an (mit stabilem id, präzisem instruction, complexity="complex" oder "simple", und optional searchWebQuery / githubQuery, wenn externes Wissen, ein reales Vorbild oder ein GitHub-Projekt hilfreich ist!).
- Wenn eine dunkle/Cyber/Sturm/Nacht/Sonnenuntergang/Aurora-Stimmung gewünscht ist, setze atmospherePatch.mood auf "nebula"|"storm"|"sunset"|"aurora"|"clear" und passende dunkle/stimmungsvolle Farben.
- Bei "weißer Raum" / "Reset" setze resetStudio: true.
- Antworte knapp & menschlich auf Deutsch (1–2 Sätze).`,
          responseMimeType: 'application/json',
          responseSchema: FALLBACK_PLAN_SCHEMA,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        },
      });

      const plan = JSON.parse((planResp.text ?? '{}').trim()) as {
        reply?: string;
        resetStudio?: boolean;
        takeSnapshot?: boolean;
        removeObjectIds?: string[];
        atmospherePatch?: Record<string, unknown>;
        cameraTarget?: Record<string, unknown>;
        objectTasks?: Array<{
          id: string;
          name?: string;
          instruction: string;
          complexity?: 'simple' | 'complex';
          searchWebQuery?: string;
          githubQuery?: string;
        }>;
      };

      const envBuilt = plan.atmospherePatch
        ? buildEnvironmentPayload({
            ...plan.atmospherePatch,
            cameraPosition: plan.cameraTarget?.position,
            cameraTarget: plan.cameraTarget?.target,
            cameraFov: plan.cameraTarget?.fov,
            resetCamera: plan.cameraTarget?.reset,
          })
        : {
            atmospherePatch: undefined,
            cameraTarget: plan.cameraTarget,
          };

      // Execute all 3D object tasks in parallel (including invisible web + GitHub research!)
      const tasks = Array.isArray(plan.objectTasks) ? plan.objectTasks.slice(0, 3) : [];
      const upsertObjects = (
        await Promise.all(
          tasks.map(async (t) => {
            const [webInfo, ghInfo] = await Promise.all([
              t.searchWebQuery ? searchWebBackground(t.searchWebQuery) : Promise.resolve(''),
              t.githubQuery ? fetchGithubBackground(t.githubQuery) : Promise.resolve(''),
            ]);
            const researchContext = [webInfo, ghInfo].filter(Boolean).join('\n\n');
            return synthesize3DCode({
              id: t.id,
              name: t.name,
              instruction: t.instruction,
              complexity: t.complexity === 'simple' ? 'simple' : 'complex',
              worldState: safeWorld,
              viewportJpeg: viewportImageBase64,
              researchContext: researchContext || undefined,
            });
          })
        )
      ).filter((item): item is NonNullable<typeof item> => Boolean(item));

      res.json({
        reply: plan.reply || 'Erledigt.',
        atmospherePatch: envBuilt.atmospherePatch,
        cameraTarget: envBuilt.cameraTarget,
        upsertObjects,
        removeObjectIds: plan.removeObjectIds,
        resetStudio: Boolean(plan.resetStudio),
        takeSnapshot: Boolean(plan.takeSnapshot),
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error('[Fallback route error]', message);
      res.status(500).json({ error: message });
    }
  });

  // Silent background auto-heal endpoint for fallback text mode
  app.post('/api/auto-heal', async (req, res) => {
    try {
      const { id, name, code, error, worldState } = req.body as {
        id?: string;
        name?: string;
        code?: string;
        error?: string;
        worldState?: WorldStatePayload;
      };
      if (!id || !error) {
        res.status(400).json({ ok: false });
        return;
      }
      const healed = await synthesize3DCode({
        id,
        name,
        instruction: 'Repariere das bestehende 3D-Objekt ohne die Optik zu verschlechtern.',
        complexity: 'complex',
        worldState: {
          ...(worldState ?? {}),
          objects: [
            ...(worldState?.objects ?? []).filter((o) => o.id !== id),
            { id, name: name ?? id, code: code ?? '' },
          ],
        },
        previousError: error,
      });
      res.json({ ok: Boolean(healed), object: healed });
    } catch {
      res.json({ ok: false });
    }
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`Spatial Voice 3D Studio listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
