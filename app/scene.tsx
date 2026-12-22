import { pectoralContacts } from './pectoral-contact';
import { contextMaterial } from './context-surface';
import { registerNeighborSurface } from './neighbor-surfaces';
import { useEffect, useLayoutEffect, useRef, type MutableRefObject } from 'react';
import * as T from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { batchGeometry } from './scene-batch';
import {
  CELL,
  EXPLORE_END,
  createExplosionLayout,
  inventoryAt,
  separation,
  lungSeparation,
  abdominalSeparation,
  backSeparation,
  type Inventory,
} from './explosion-layout';
import { fitFemaleChunk } from './female-fit';
import { createChunkQueue, decodeModelResponse, loadModelChunk, neededChunks } from './model-download';
import { PointerTap } from './pointer-tap';
import { Navigation, partDrag, dissectionFocus, setPickRay, firstVisibleHit, projectPartLabel, HD_CAPACITY, type ComparisonPose, type Insets } from './scene-math';
import { SYSTEMS, type Atlas, type Concept, type Part, type SceneState, type SystemId } from './anatomy';
import { displayName } from './discovery';
import { resolveGroup } from './dissection';

export interface HdStatus {
  active: boolean;
  partIds: string[];
  hdTris: number;
  baseTris: number;
}

interface HdEntry {
  file: string;
  verts: number;
  tris: number;
  baseTris: number;
  sourceTris: number;
  bytes: number;
  gzipBytes: number;
  positions: number;
  normals: number;
  indices: number;
  indexType: 'u16' | 'u32';
}

type HdIndex = Record<string, HdEntry>;

const EMPTY_HD_STATUS: HdStatus = { active: false, partIds: [], hdTris: 0, baseTris: 0 };
let hdStatus: HdStatus = EMPTY_HD_STATUS;
const hdListeners = new Set<() => void>();
let hdIndexPromise: Promise<HdIndex> | null = null;
let retryHdIndexAfter = 0;

export function subscribeHdStatus(listener: () => void): () => void {
  hdListeners.add(listener);
  return () => {
    hdListeners.delete(listener);
  };
}

export function getHdStatus(): HdStatus {
  return hdStatus;
}

function setHdStatus(next: HdStatus) {
  if (
    hdStatus.active === next.active &&
    hdStatus.hdTris === next.hdTris &&
    hdStatus.baseTris === next.baseTris &&
    hdStatus.partIds.length === next.partIds.length &&
    hdStatus.partIds.every((id, idx) => id === next.partIds[idx])
  ) {
    return;
  }
  hdStatus = next;
  for (const listener of hdListeners) listener();
}

function loadHdIndex(): Promise<HdIndex> {
  if (performance.now() < retryHdIndexAfter) return Promise.resolve({});
  if (!hdIndexPromise) {
    hdIndexPromise = fetch('./models/hd/index.json', { cache: 'no-cache' })
      .then((res) => {
        if (!res.ok) throw new Error('HD index unavailable');
        return res.json() as Promise<HdIndex>;
      })
      .catch(() => {
        // Keep rendering the base mesh. A later isolation can retry the index.
        // Avoid repeated failed requests during the isolation animation.
        retryHdIndexAfter = performance.now() + 3000;
        hdIndexPromise = null;
        return {};
      });
  }
  return hdIndexPromise;
}

export type LabelPosition = { id: string; x: number; y: number };

interface Props {
  atlas: Atlas;
  state: SceneState;
  progressivePicking?: boolean;
  labelIds?: readonly string[];
  onLabelPositions?: (points: LabelPosition[]) => void;
  contextIds?: string[];
  previewIds?: string[];
  dark?: boolean;
  guidedStep?: string;
  practicing?: boolean;
  framing?: Insets;
  onSelect: (id: string) => void;
  onMovePart?: (id: string, offset: [number, number, number]) => void;
  onMoveGroup?: (concept: Concept, delta: [number, number, number]) => void;
  onDraggingPart?: (dragging: boolean) => void;
  onDirection?: (x: number, y: number, z: number) => void;
  onInventoryRange?: (first: number, last: number, total: number) => void;
  onProgress: (n: number) => void;
  onError: (s: string) => void;
  onCompareMove?: (view: ComparisonPose) => void;
  compareBridge?: MutableRefObject<((view: ComparisonPose) => void) | null>;
}

type MaterialId =
  | SystemId
  | 'cartilage'
  | 'mammary-fat'
  | 'mammary-gland'
  | 'mammary-duct'
  | 'guide'
  | 'mammary-areola';

const CARTILAGE_SYSTEMS = new Set<SystemId>(['skeletal', 'borrowed', 'connective', 'respiratory']);
const CARTILAGE_PATTERN = /cartilage|intervertebral dis[ck]|menisc|symphysis|nucleus pulposus/i;
const MAMMARY_FAT_IDS = new Set(['HRAF0004', 'HRAF0012']);
const MAMMARY_GLAND_IDS = new Set(['HRAF0008', 'HRAF0018']);
const MAMMARY_DUCT_IDS = new Set(['HRAF0009', 'HRAF0010', 'HRAF0016', 'HRAF0017']);
const MAMMARY_AREOLA_IDS = new Set([
  'HRAF0005',
  'HRAF0006',
  'HRAF0007',
  'HRAF0013',
  'HRAF0014',
  'HRAF0015',
]);
const MAMMARY_LIGAMENT_IDS = new Set(['HRAF0011', 'HRAF0019']);

function isMammaryPart(part: Part): boolean {
  return (
    MAMMARY_FAT_IDS.has(part.id) ||
    MAMMARY_GLAND_IDS.has(part.id) ||
    MAMMARY_DUCT_IDS.has(part.id) ||
    MAMMARY_AREOLA_IDS.has(part.id) ||
    MAMMARY_LIGAMENT_IDS.has(part.id)
  );
}

function isOuterSkin(part: Part): boolean {
  if (isMammaryPart(part)) return false;
  return (
    part.id === 'HRAF0003' ||
    part.id === 'FJ2810' ||
    /^skin$/i.test(part.name) ||
    part.system === 'integumentary'
  );
}

function isCartilage(part: Part): boolean {
  return CARTILAGE_SYSTEMS.has(part.system) && CARTILAGE_PATTERN.test(part.name);
}

function materialKey(part: Part): MaterialId {
  if (part.id.startsWith('GUIDE:')) return 'guide';
  if (MAMMARY_FAT_IDS.has(part.id)) return 'mammary-fat';
  if (MAMMARY_GLAND_IDS.has(part.id)) return 'mammary-gland';
  if (MAMMARY_DUCT_IDS.has(part.id)) return 'mammary-duct';
  if (MAMMARY_AREOLA_IDS.has(part.id)) return 'mammary-areola';
  if (MAMMARY_LIGAMENT_IDS.has(part.id)) return 'connective';
  return isCartilage(part) ? 'cartilage' : part.system;
}

interface PbrProfile {
  roughness: number;
  envMapIntensity: number;
}

const DEFAULT_PBR: PbrProfile = { roughness: 0.62, envMapIntensity: 0.42 };
const PBR_PROFILES: Partial<Record<MaterialId, PbrProfile>> = {
  skeletal: { roughness: 0.72, envMapIntensity: 0.34 },
  borrowed: { roughness: 0.72, envMapIntensity: 0.34 },
  cartilage: { roughness: 0.38, envMapIntensity: 0.58 },
  muscular: { roughness: 0.54, envMapIntensity: 0.45 },
  'donor-muscle': { roughness: 0.54, envMapIntensity: 0.45 },
  cardiac: { roughness: 0.36, envMapIntensity: 0.62 },
  digestive: { roughness: 0.36, envMapIntensity: 0.62 },
  urinary: { roughness: 0.36, envMapIntensity: 0.62 },
  respiratory: { roughness: 0.36, envMapIntensity: 0.62 },
  endocrine: { roughness: 0.36, envMapIntensity: 0.62 },
  reproductive: { roughness: 0.36, envMapIntensity: 0.62 },
  lymphatic: { roughness: 0.36, envMapIntensity: 0.62 },
  arterial: { roughness: 0.32, envMapIntensity: 0.68 },
  venous: { roughness: 0.32, envMapIntensity: 0.68 },
  nervous: { roughness: 0.42, envMapIntensity: 0.52 },
  brain: { roughness: 0.42, envMapIntensity: 0.52 },
  connective: { roughness: 0.58, envMapIntensity: 0.42 },
  'mammary-fat': { roughness: 0.56, envMapIntensity: 0.44 },
  'mammary-gland': { roughness: 0.44, envMapIntensity: 0.52 },
  'mammary-duct': { roughness: 0.4, envMapIntensity: 0.56 },
  'mammary-areola': { roughness: 0.54, envMapIntensity: 0.44 },
};

const palette: Partial<Record<MaterialId, string>> = {
  skeletal: '#efe2c4',
  cartilage: '#8eb0c2',
  muscular: '#a64336',
  cardiac: '#a63432',
  arterial: '#bd3a31',
  venous: '#376389',
  respiratory: '#c78985',
  integumentary: '#ba886b',
  connective: '#b0baaf',
  'donor-muscle': '#ab564b',
  'mammary-fat': '#e4c794',
  'mammary-gland': '#d48d88',
  'mammary-duct': '#e8cfc0',
  'mammary-areola': '#b67b67',
};
const neutral = new T.Color('#aba69d');
const selectedColor = new T.Color('#009c8d');
const emptyInsets: Insets = { left: 0, right: 0, top: 0, bottom: 0 };

// Original positions are references only. These objects never enter the
// raycaster, so the learner can reach anatomy behind a displaced structure.
function dissectionGuides(scene: T.Scene, capacity: number) {
  const positions = new T.BufferAttribute(new Float32Array(capacity * 6), 3);
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', positions);
  const line = new T.LineSegments(
    geometry,
    new T.LineBasicMaterial({
      color: 0x26887b,
      transparent: true,
      opacity: 0.68,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    }),
  );
  const points = new T.Points(
    geometry,
    new T.PointsMaterial({
      color: 0x198273,
      size: 5,
      sizeAttenuation: false,
      transparent: true,
      opacity: 0.88,
      depthWrite: false,
      depthTest: false,
      toneMapped: false,
    }),
  );
  points.material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <clipping_planes_fragment>',
      '#include <clipping_planes_fragment>\nif (distance(gl_PointCoord,vec2(.5))>.5) discard;',
    );
  };
  const placeholder = new T.BufferGeometry();
  const ghost = new T.Mesh(
    placeholder,
    new T.MeshBasicMaterial({
      color: 0x3d9f91,
      transparent: true,
      opacity: 0.23,
      depthWrite: false,
      toneMapped: false,
    }),
  );
  line.visible = points.visible = ghost.visible = false;
  line.frustumCulled = points.frustumCulled = false;
  ghost.renderOrder = 3;
  line.renderOrder = 4;
  points.renderOrder = 5;
  scene.add(ghost, line, points);
  let n = 0;
  return {
    start() {
      n = 0;
      ghost.visible = false;
    },
    link(origin: T.Vector3, current: T.Vector3, source?: T.Mesh) {
      if (origin.distanceToSquared(current) < 1e-10) return;
      positions.setXYZ(n++, origin.x, origin.y, origin.z);
      positions.setXYZ(n++, current.x, current.y, current.z);
      if (source) {
        ghost.geometry = source.geometry;
        ghost.visible = true;
      }
    },
    finish() {
      geometry.setDrawRange(0, n);
      line.visible = points.visible = n > 0;
      if (n) positions.needsUpdate = true;
    },
    dispose() {
      geometry.dispose();
      placeholder.dispose();
      ghost.material.dispose();
      line.material.dispose();
      points.material.dispose();
    },
  };
}

function moveEnabled(state: SceneState) {
  return (
    !state.isolate &&
    !state.hideHints &&
    !state.pan &&
    state.explode <= EXPLORE_END &&
    (state.moveParts ?? (state.dissection || state.explode > 0))
  );
}

// The anatomy remains WebGL geometry. Only visible captions and tile outlines
// are attached to the DOM, even in an atlas of several thousand pieces.
function inventoryOverlay(host: HTMLElement, navigation: Navigation) {
  const layer = document.createElement('div');
  layer.setAttribute('aria-hidden', 'true');
  layer.style.cssText = 'position:absolute;inset:0;pointer-events:none;overflow:hidden';
  host.appendChild(layer);
  const tiles = new Map<string, HTMLDivElement>();
  let active: string | undefined;
  function style(tile: HTMLDivElement, id: string) {
    const selected = tile.dataset.selected === 'yes';
    tile.style.borderColor = selected ? 'var(--teal)' : active === id ? 'var(--line-strong)' : 'var(--line)';
    tile.style.background = selected
      ? 'color-mix(in srgb, var(--teal) 7%, transparent)'
      : active === id
        ? 'color-mix(in srgb, var(--ink) 4%, transparent)'
        : 'transparent';
    tile.style.color = selected ? 'var(--teal)' : 'var(--body)';
  }
  function hover(id?: string) {
    const before = active;
    active = id;
    if (before && tiles.has(before)) style(tiles.get(before)!, before);
    if (id && tiles.has(id)) style(tiles.get(id)!, id);
  }
  function draw(layout: Inventory | undefined, selected: string[], frame: Insets) {
    if (!layout?.order.length) {
      if (tiles.size) {
        layer.replaceChildren();
        tiles.clear();
      }
      return [0, 0, 0];
    }
    const { x, y, scale } = navigation.gridProjection();
    const size = scale * CELL;
    const { width, height } = navigation.viewport;
    const x0 = x - (layout.width * scale) / 2,
      y0 = y - (layout.height * scale) / 2;
    const start = Math.max(0, Math.floor((frame.top - y0) / size + 0.015));
    const end = Math.min(layout.rows, Math.ceil((frame.top + height - y0) / size - 0.015));
    const left = Math.max(0, Math.floor((frame.left - x0) / size + 0.015));
    const right = Math.min(layout.columns, Math.ceil((frame.left + width - x0) / size - 0.015));
    const live = new Set<string>();
    const marked = new Set(selected);
    layer.style.clipPath =
      'inset(' + [frame.top, frame.right, frame.bottom, frame.left].map((v) => v + 'px').join(' ') + ')';
    const captions = size >= 66;
    if (captions)
      for (let row = start; row < end; row++)
        for (let col = left; col < right; col++) {
          const part = layout.order[row * layout.columns + col];
          if (!part) continue;
          const { id } = part;
          live.add(id);
          let tile = tiles.get(id);
          if (!tile) {
            tile = document.createElement('div');
            tile.style.cssText =
              'position:absolute;box-sizing:border-box;top:0;left:0;border:1px solid;border-radius:9px;';
            const label = document.createElement('span');
            label.style.cssText =
              'position:absolute;inset-inline:5%;bottom:4%;font-weight:500;line-height:1.1;text-align:center;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;overflow-wrap:anywhere;';
            label.textContent = displayName(part.name, 'en');
            tile.appendChild(label);
            layer.appendChild(tile);
            tiles.set(id, tile);
          }
          tile.dataset.selected = marked.has(id) ? 'yes' : 'no';
          style(tile, id);
          tile.style.transform = 'translate(' + (x0 + col * size + 2) + 'px,' + (y0 + row * size + 2) + 'px)';
          tile.style.width = tile.style.height = size - 4 + 'px';
          tile.style.fontSize = T.MathUtils.clamp(size * 0.105, 10, 13) + 'px';
          (tile.firstChild as HTMLElement).style.webkitLineClamp = size < 98 ? '1' : '2';
        }
    for (const [id, tile] of tiles)
      if (!live.has(id)) {
        tile.remove();
        tiles.delete(id);
      }
    const first = Math.min(layout.order.length, start * layout.columns + left + 1);
    const last = Math.min(layout.order.length, (end - 1) * layout.columns + right);
    return [first, last, layout.order.length];
  }
  return { draw, hover, remove: () => layer.remove() };
}

// Shadows fade to transparent paper rather than ending at an opaque floor.
function contactShadow() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const context = canvas.getContext('2d')!;
  const gradient = context.createRadialGradient(64, 64, 0, 64, 64, 64);
  gradient.addColorStop(0, 'rgba(53,33,25,.35)');
  gradient.addColorStop(0.48, 'rgba(61,40,28,.12)');
  gradient.addColorStop(1, 'rgba(61,40,28,0)');
  context.fillStyle = gradient;
  context.fillRect(0, 0, 128, 128);
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  const mesh = new T.Mesh(
    new T.PlaneGeometry(0.9, 0.52),
    new T.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false, toneMapped: false }),
  );
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.set(0, -0.003, 0.04);
  return mesh;
}

function makeMaterial(id: MaterialId, color: string, partState: T.DataTexture, selectionState: T.DataTexture) {
  const skin = id === 'integumentary';
  const translucent = skin || id === 'mammary-fat';
  const { roughness, envMapIntensity } = PBR_PROFILES[id] ?? DEFAULT_PBR;
  const material = new T.MeshStandardMaterial({
    color: palette[id] ?? color,
    roughness,
    metalness: 0,
    envMapIntensity,
    side: T.DoubleSide,
    transparent: translucent,
    opacity: skin ? 0.09 : id === 'mammary-fat' ? 0.36 : 1,
    depthWrite: !translucent,
  });
  if (skin) material.defines = { ...material.defines, ATLAS_SKIN: 1 };
  // The atlas is batched by system. Per-part transforms, visibility and marking
  // stay independent, so moving a highlight never changes the exercise scene.
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, {
      partState: { value: partState },
      selectionState: { value: selectionState },
      stateWidth: { value: partState.image.width },
      selectedColor: { value: selectedColor },
    });
    shader.vertexShader =
      `
      attribute float partIndex;
      uniform sampler2D partState;
      uniform sampler2D selectionState;
      uniform float stateWidth;
      varying float partSelected;
      varying float partOpacity;
      varying float feedback;
    ` + shader.vertexShader;
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <begin_vertex>',
        `
      #include <begin_vertex>
      vec2 stateUv=vec2((partIndex+0.5)/stateWidth,0.5);
      vec4 part=texture2D(partState,stateUv);
      transformed=transformed*part.w+part.xyz;
      vec3 mark=texture2D(selectionState,stateUv).rgb;
      feedback=mark.b;
      partSelected=mark.r;
      partOpacity=mark.g;
    `,
      )
      .replace(
        '#include <project_vertex>',
        `
      #include <project_vertex>
      if(part.w<=0. || partOpacity<=0.) gl_Position=vec4(2.0,2.0,2.0,1.0);
    `,
      );
    shader.fragmentShader =
      'varying float feedback; varying float partSelected; varying float partOpacity; uniform vec3 selectedColor;\n' +
      shader.fragmentShader;
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <color_fragment>',
        `
      #include <color_fragment>
      diffuseColor.rgb=mix(diffuseColor.rgb,selectedColor,partSelected);
      diffuseColor.rgb=mix(diffuseColor.rgb,vec3(0.16,0.88,0.69),feedback*0.58);
      #ifndef ATLAS_SKIN
        if(partOpacity<0.99){
          vec2 p=mod(floor(gl_FragCoord.xy),4.0);
          float b2=mod(floor(p.x*0.5),2.0)+2.0*mod(floor(p.y*0.5),2.0);
          float b1=mod(p.x,2.0)+2.0*mod(p.y,2.0);
          float bayer=(4.0*b1+b2+0.5)/16.0;
          if(bayer>partOpacity) discard;
          diffuseColor.rgb=mix(diffuseColor.rgb,vec3(0.90,0.92,0.92),0.42);
        }
      #endif
      diffuseColor.a=max(diffuseColor.a,partSelected*0.68);
    `,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `
      #include <normal_fragment_maps>
      #ifdef ATLAS_SKIN
        float grazing=1.0-abs(dot(normalize(vViewPosition),normal));
        float contour=pow(clamp(grazing,0.,1.),2.)*(1.0-partSelected);
        diffuseColor.a=min(1.,diffuseColor.a+min(.5,opacity*2.6)*contour)*partOpacity;
        if(diffuseColor.a<=0.) discard;
        diffuseColor.rgb*=1.-.24*contour;
      #endif
    `,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `
      #include <emissivemap_fragment>
      totalEmissiveRadiance+=selectedColor*partSelected*0.17;
    `,
      );
  };
  return material;
}

// Only used for a focused structure still surrounded by its neighbors. Mark
// its already visible pixels first, then hatch hidden pixels exactly once.
// Both passes share the batch's buffers. Neither participates in picking.
function focusPass(selection: T.DataTexture, mask: boolean) {
  const material = new T.ShaderMaterial({
    uniforms: { marks: { value: selection }, width: { value: selection.image.width }, dpr: { value: 1 } },
    vertexShader: `
      attribute float partIndex;
      uniform sampler2D marks;
      uniform float width;
      void main() {
        float selected=texture2D(marks,vec2((partIndex+.5)/width,.5)).r;
        vec4 eye=modelViewMatrix*vec4(position,1.);
        gl_Position=selected>.5 ? projectionMatrix*eye : vec4(2.,2.,2.,1.);
      }
    `,
    fragmentShader: `
      uniform float dpr;
      void main() {
        float diagonal=mod((gl_FragCoord.x-gl_FragCoord.y)/dpr,7.);
        float stripe=1.-smoothstep(1.,2.2,abs(diagonal-3.5));
        gl_FragColor=vec4(.025,.68,.61,.16+.44*stripe);
      }
    `,
    transparent: true,
    side: T.DoubleSide,
    depthWrite: false,
    colorWrite: !mask,
    depthFunc: mask ? T.LessEqualDepth : T.GreaterDepth,
    stencilWrite: true,
    stencilRef: mask ? 1 : 0,
    stencilFunc: mask ? T.AlwaysStencilFunc : T.EqualStencilFunc,
    stencilZPass: mask ? T.ReplaceStencilOp : T.IncrementStencilOp,
  });
  material.forceSinglePass = true;
  return material;
}

export default function AnatomyScene(props: Props) {
  const host = useRef<HTMLDivElement>(null);
  const latest = useRef(props);
  const redraw = useRef<(() => void) | null>(null);
  const orbitHandler = useRef<((view: ComparisonPose) => void) | null>(null);
  useLayoutEffect(() => {
    latest.current = props;
  });
  useLayoutEffect(() => {
    redraw.current?.();
  }, [props.state, props.framing, props.contextIds, props.previewIds, props.dark, props.labelIds]);
  useLayoutEffect(() => {
    const ref = props.compareBridge;
    if (!ref) return;
    ref.current = orbitHandler.current;
    return () => {
      if (ref.current === orbitHandler.current) ref.current = null;
    };
  }, [props.compareBridge]);
  const { atlas } = props;
  useEffect(() => {
    const el = host.current!;
    let renderer: T.WebGLRenderer;
    try {
      renderer = new T.WebGLRenderer({
        antialias: true,
        alpha: true,
        stencil: true,
      });
    } catch {
      latest.current.onError(
        'This browser could not start the 3D viewer. Please try a browser with WebGL enabled.',
      );
      return;
    }
    let disposed = false,
      ready = false,
      frame = 0,
      lastTime = 0,
      loaded = 0;
    const abort = new AbortController();
    const signal = abort.signal;
    const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
    const coarsePointer = matchMedia('(pointer: coarse)');
    const nav = new Navigation();
    const { camera } = nav;
    const scene = new T.Scene();
    const canvas = renderer.domElement;
    renderer.setClearColor(0, 0);
    renderer.outputColorSpace = T.SRGBColorSpace;
    renderer.toneMapping = T.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.94;
    renderer.localClippingEnabled = true;
    canvas.setAttribute(
      'aria-label',
      'Interactive human anatomy. Drag to orbit, Shift-drag to pan, pinch or scroll to zoom, and tap a structure to inspect it.',
    );
    canvas.style.touchAction = 'none';
    el.appendChild(canvas);

    const pmrem = new T.PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    const environment = pmrem.fromScene(room, 0.04);
    scene.environment = environment.texture;
    room.dispose();
    pmrem.dispose();
    scene.add(new T.HemisphereLight(0xfffaf4, 0xbdb1a4, 1.05));
    const key = new T.DirectionalLight(0xfff7ea, 2.35);
    key.position.set(-2.4, 3.3, 4.3);
    const rim = new T.DirectionalLight(0xe8f2ff, 1.85);
    rim.position.set(2.8, 2.4, -3.8);
    const shadow = contactShadow();
    scene.add(key, rim, shadow);

    const { parts } = atlas;
    const outerSkin = parts.map(isOuterSkin);
    const chunkParts = atlas.chunks.map((): number[] => []);
    parts.forEach((part, i) => chunkParts[part.chunk].push(i));
    const guides = dissectionGuides(scene, parts.length);
    const width = T.MathUtils.ceilPowerOfTwo(parts.length + HD_CAPACITY);
    const data = new Float32Array(width * 4);
    const selectedData = new Uint8Array(width * 4);
    const partTexture = new T.DataTexture(data, width, 1, T.RGBAFormat, T.FloatType);
    const selectionTexture = new T.DataTexture(selectedData, width, 1);
    const materials = new Map<MaterialId, T.MeshStandardMaterial>([
      ...SYSTEMS.map(
        (system): [MaterialId, T.MeshStandardMaterial] => [
          system.id,
          makeMaterial(system.id, system.color, partTexture, selectionTexture),
        ],
      ),
      ['guide', makeMaterial('guide', '#8f60c7', partTexture, selectionTexture)],
      ['cartilage', makeMaterial('cartilage', '#8eb0c2', partTexture, selectionTexture)],
      ['mammary-fat', makeMaterial('mammary-fat', '#e4c794', partTexture, selectionTexture)],
      ['mammary-gland', makeMaterial('mammary-gland', '#d48d88', partTexture, selectionTexture)],
      ['mammary-duct', makeMaterial('mammary-duct', '#e8cfc0', partTexture, selectionTexture)],
      ['mammary-areola', makeMaterial('mammary-areola', '#b67b67', partTexture, selectionTexture)],
    ]);
    const normalColors = new Map([...materials].map(([id, m]) => [id, m.color.clone()]));
    const clipPlane = new T.Plane(new T.Vector3(0, -1, 0), 0);
    const clipPlanes = [clipPlane];
    const noClipPlanes: T.Plane[] = [];
    const clipBounds = new T.Box3();
    let clipActive = false;
    const geometries: T.BufferGeometry[] = [];
    const maskMaterial = focusPass(selectionTexture, true);
    const hatchMaterial = focusPass(selectionTexture, false);
    const batches: { indices: number[]; mesh: T.Mesh; mask: T.Mesh; hatch: T.Mesh }[] = [];
    const pickingMaterial = new T.MeshBasicMaterial({ side: T.DoubleSide });
    const pickers: (T.Mesh | undefined)[] = [];
    const basePickerGeoms: (T.BufferGeometry | undefined)[] = [];
    const hdEntries = new Map<
      string,
      { slot: number; mesh: T.Mesh; geometry: T.BufferGeometry; meta: HdEntry }
    >();
    const hdLoading = new Set<string>();
    const bounds = parts.map(
      (p) => new T.Box3(new T.Vector3().fromArray(p.bounds[0]), new T.Vector3().fromArray(p.bounds[1])),
    );
    const translated = bounds.map((b) => b.clone());
    const byId = new Map(parts.map((p, i) => [p.id, bounds[i]]));
    const centers = bounds.map((b) => b.getCenter(new T.Vector3()));
    const spread = parts.map(() => new T.Vector3());
    const indexById = new Map(parts.map((part, i) => [part.id, i]));
    // Reuse the decoded per-part buffers. These meshes never enter the
    // picking, movement, selection or camera-bounds lists.
    const outline = contextMaterial(true);
    const landmark = contextMaterial(false);
    const contextMeshes = new Map<string, T.Mesh>();
    let previousContext: string[] | undefined;
    let contextDark = false;
    let contextLoaded = -1;
    function updateContext(ids: string[] | undefined, dark: boolean) {
      if (ids === previousContext && dark === contextDark && contextLoaded === loaded) return;
      previousContext = ids;
      contextDark = dark;
      contextLoaded = loaded;
      for (const [id, mesh] of contextMeshes) mesh.visible = !!ids?.includes(id);
      if (!ids?.length) return;
      outline.uniforms.ink.value.set(0.25, 0.32, 0.34);
      if (dark) outline.uniforms.ink.value.set(0.75, 0.82, 0.85);
      landmark.uniforms.ink.value.set(0.34, 0.29, 0.25);
      if (dark) landmark.uniforms.ink.value.set(0.82, 0.79, 0.72);
      for (const id of ids) {
        if (contextMeshes.has(id)) continue;
        const index = indexById.get(id);
        if (index === undefined) continue;
        const geometry = basePickerGeoms[index];
        if (!geometry) continue;
        const isSkin = index === skinIndex;
        const mesh = new T.Mesh(geometry, isSkin ? outline : landmark);
        mesh.renderOrder = isSkin ? -2 : -1;
        mesh.matrixAutoUpdate = false;
        contextMeshes.set(id, mesh);
        scene.add(mesh);
      }
    }
    const skinIndex = indexById.get(atlas.sex === 'female' ? 'HRAF0003' : 'FJ2810');
    let collection: Inventory | undefined;
    let overview = false;
    let layoutKey = '';
    let spreadKey = '';
    let inventoryChanged = false,
      membersChanged = false;
    let locateKey: number | undefined,
      viewKey = '';
    const board = inventoryOverlay(el, nav);
    let reportedRange = '';

    function requestDraw() {
      if (!disposed && !frame) frame = requestAnimationFrame(draw);
    }
    redraw.current = requestDraw;
    const applyExternalOrbit = (view: ComparisonPose) => {
      if (disposed) return;
      nav.matchComparison(view);
      requestDraw();
    };
    orbitHandler.current = applyExternalOrbit;
    if (latest.current.compareBridge) latest.current.compareBridge.current = applyExternalOrbit;

    const wantsHd = (id: string) => {
      const { state, atlas: currentAtlas } = latest.current;
      return !disposed && currentAtlas === atlas && state.isolate && !state.hideHints &&
        state.selected.length <= 8 && state.selected.includes(id);
    };
    function ensureHdForSelection(s: SceneState) {
      if (
        atlas.sex !== 'male' ||
        !s.isolate ||
        s.hideHints ||
        !s.selected.length ||
        s.selected.length > 8
      ) {
        return;
      }
      const wanted = s.selected.filter((id) => !hdEntries.has(id) && !hdLoading.has(id));
      if (!wanted.length) return;
      void loadHdIndex().then((index) => {
        if (disposed || latest.current.atlas !== atlas) return;
        for (const id of wanted) {
          const meta = index[id];
          const partIdx = indexById.get(id);
          if (!meta || partIdx === undefined || !wantsHd(id) || hdEntries.has(id) || hdLoading.has(id)) continue;
          if (hdEntries.size >= HD_CAPACITY) break;
          hdLoading.add(id);
          void fetch(`./models/hd/${meta.file}`, { signal })
            .then((response) => decodeModelResponse(response, meta.bytes, true))
            .then((buffer) => {
              hdLoading.delete(id);
              if (!wantsHd(id)) return;
              const slot = hdEntries.size;
              if (slot >= HD_CAPACITY) return;
              const hdIndex = parts.length + slot;
              const g = new T.BufferGeometry();
              g.setAttribute(
                'position',
                new T.BufferAttribute(new Float32Array(buffer, meta.positions, meta.verts * 3), 3),
              );
              g.setAttribute(
                'normal',
                new T.BufferAttribute(new Int16Array(buffer, meta.normals, meta.verts * 3), 3, true),
              );
              g.setAttribute('partIndex', new T.BufferAttribute(new Float32Array(meta.verts).fill(hdIndex), 1));
              const indexArr =
                meta.indexType === 'u16'
                  ? new Uint16Array(buffer, meta.indices, meta.tris * 3)
                  : new Uint32Array(buffer, meta.indices, meta.tris * 3);
              g.setIndex(new T.BufferAttribute(indexArr, 1));
              g.computeBoundingBox();
              g.computeBoundingSphere();
              const mesh = new T.Mesh(g, materials.get(materialKey(parts[partIdx])));
              mesh.frustumCulled = false;
              mesh.visible = false;
              scene.add(mesh);
              hdEntries.set(id, { slot, mesh, geometry: g, meta });
              lastParts = undefined;
              requestDraw();
            })
            .catch(() => {
              hdLoading.delete(id);
            });
        }
      });
    }

    let lastParts: SceneState | undefined;
    const contacts = pectoralContacts(indexById, data);
    async function loadChunk(ci: number) {
      const chunk = atlas.chunks[ci];
      const buffer = await loadModelChunk(chunk, signal);
      if (disposed || latest.current.atlas !== atlas) return;
      if (atlas.sex === 'female') fitFemaleChunk(atlas, ci, buffer);
      const groups = new Map<MaterialId, number[]>();
      for (const i of chunkParts[ci]) {
        const p = parts[i];
        const g = new T.BufferGeometry();
        const positions = new Float32Array(buffer, p.positions, p.vertexCount * 3);
        if (!latest.current.state.hideHints) registerNeighborSurface(p, positions);
        g.setAttribute('position', new T.BufferAttribute(positions, 3));
        g.setAttribute(
          'normal',
          new T.BufferAttribute(new Int16Array(buffer, p.normals, p.vertexCount * 3), 3, true),
        );
        g.setIndex(new T.BufferAttribute(new Uint32Array(buffer, p.indices, p.indexCount), 1));
        g.boundingBox = bounds[i].clone();
        // The atlas already supplies the fitted bounds. A conservative sphere
        // avoids scanning all vertices again for the raycaster's early reject.
        g.boundingSphere = bounds[i].getBoundingSphere(new T.Sphere());
        const picker = new T.Mesh(g, pickingMaterial);
        picker.matrixAutoUpdate = false;
        pickers[i] = picker;
        basePickerGeoms[i] = g;
        geometries.push(g);
        const bucket = materialKey(p);
        const group = groups.get(bucket) ?? [];
        group.push(i);
        groups.set(bucket, group);
      }
      for (const [bucket, indices] of groups) {
        const geometry = batchGeometry(indices, basePickerGeoms);
        contacts.register(indices, geometry, basePickerGeoms);
        geometries.push(geometry);
        const mesh = new T.Mesh(geometry, materials.get(bucket));
        const mask = new T.Mesh(geometry, maskMaterial),
          hatch = new T.Mesh(geometry, hatchMaterial);
        mask.renderOrder = 1;
        hatch.renderOrder = 2;
        mesh.frustumCulled = mask.frustumCulled = hatch.frustumCulled = false;
        batches.push({ mesh, mask, hatch, indices });
        scene.add(mesh, mask, hatch);
      }
      lastParts = undefined;
      loaded++;
      loadedChunks.add(ci);
      reportProgress();
      requestDraw();
    }
    const loadedChunks = new Set<number>();
    const takeChunk = createChunkQueue(atlas);
    let activeWorkers = 0;
    function reportProgress() {
      const defer = !!latest.current.progressivePicking;
      const needed = defer ? neededChunks(atlas, latest.current.state) : null;
      const total = needed && needed.size > 0 ? needed.size : atlas.chunks.length;
      let done = 0;
      if (needed && needed.size > 0) {
        for (const ci of needed) if (loadedChunks.has(ci)) done++;
      } else {
        done = loadedChunks.size;
      }
      const pct = total ? Math.min(100, Math.round((done / total) * 100)) : 100;
      latest.current.onProgress(pct);
      if (done >= total) ready = true;
    }
    function pumpChunks() {
      // A failed chunk aborts the scene signal; queue no further chunks after that.
      while (activeWorkers < 3 && !disposed && !signal.aborted && latest.current.atlas === atlas) {
        const defer = !!latest.current.progressivePicking;
        const chunk = takeChunk(defer ? latest.current.state : undefined, defer);
        if (chunk === undefined) break;
        activeWorkers++;
        void loadChunk(chunk)
          .catch(() => {
            // Report only the first failure; siblings reject with the aborted signal.
            if (signal.aborted) return;
            // Stop sibling workers before they can report progress after failure.
            abort.abort();
            if (!disposed && latest.current.atlas === atlas)
              latest.current.onError('The model did not finish loading. Reload to try again.');
          })
          .finally(() => {
            activeWorkers--;
            if (!disposed && !signal.aborted && latest.current.atlas === atlas) {
              reportProgress();
              pumpChunks();
            }
          });
      }
      if (activeWorkers === 0 && !signal.aborted) reportProgress();
    }
    redraw.current = () => {
      pumpChunks();
      requestDraw();
    };
    pumpChunks();

    let amount = 0,
      hasSolid = false,
      visibleIndices: number[] = [];
    // Keep the layout stable across downloads, but only intersect meshes
    // that have actually made it into a frame.
    const pickableIndices: number[] = [];
    let groupMembership: Set<string> | undefined;
    function visibleGroupIds() {
      return groupMembership ??= new Set(visibleIndices.map((i) => parts[i].id));
    }
    type Grab = {
      concept: Concept;
      pointer: number;
      index: number;
      indices: number[];
      baseByIndex: Map<number, T.Vector3>;
      primaryBase: T.Vector3;
      groupCenter: T.Vector3;
      translate: ReturnType<typeof partDrag>;
      delta: T.Vector3;
      snap: number;
      moved: boolean;
    };
    let grab: Grab | undefined;
    let lastActiveGrab: Grab | undefined;
    let cachedSkinAlone = false;
    let dragStaticGuides: number[] = [];
    let dragDirty = false;
    // Use the last rendered displacement, including any interrupted return.
    const returning = new Map<number, T.Vector3>();
    let returnTime = 0;
    let isolateTime = 0;
    let lastPreviewKey = '';
    const guideEnd = new T.Vector3();
    const delta = new T.Vector3();
    function baseStateEqual(a: SceneState, b: SceneState) {
      return (
        a.visible === b.visible &&
        a.selected === b.selected &&
        a.only === b.only &&
        a.hidden === b.hidden &&
        a.isolate === b.isolate &&
        a.ghost === b.ghost &&
        a.monochrome === b.monochrome &&
        a.regionLayout === b.regionLayout &&
        a.spreadBy === b.spreadBy &&
        a.anchor === b.anchor &&
        a.dissection === b.dissection &&
        a.offsets === b.offsets &&
        a.focus === b.focus &&
        a.hideHints === b.hideHints
      );
    }
    function updateParts(s: SceneState, fullRequired = false, previewSet: Set<string> = new Set()) {
      const activeGrab = grab?.moved ? grab : undefined;
      if (!fullRequired && lastParts && baseStateEqual(lastParts, s)) {
        const skinChanged = lastParts.skinOpacity !== s.skinOpacity;
        const clipChanged = lastParts.clip !== s.clip;
        // Fast path: skin opacity slider only changed.
        if (skinChanged && !clipChanged && !dragDirty && !activeGrab && !lastActiveGrab) {
          const skinMat = materials.get('integumentary');
          if (skinMat) {
            const fraction = T.MathUtils.smoothstep(amount, EXPLORE_END, 1);
            const alpha = s.skinOpacity ?? (atlas.sex === 'female' ? 0.16 : 0.09);
            skinMat.opacity = cachedSkinAlone
              ? 0.88
              : T.MathUtils.lerp(T.MathUtils.clamp(alpha, 0, 1), 0.94, fraction);
          }
          lastParts = s;
          return;
        }
        // Fast path: clip plane position/axis/flip only changed while already clipping.
        if (clipChanged && !skinChanged && !dragDirty && !activeGrab && !lastActiveGrab && s.clip && clipActive) {
          const { axis, position, flip } = s.clip;
          const t = T.MathUtils.clamp(position, 0, 1);
          const minVal = clipBounds.min[axis];
          const maxVal = clipBounds.max[axis];
          const pad = Math.max(0.002, (maxVal - minVal) * 0.01);
          const coord = T.MathUtils.lerp(minVal - pad, maxVal + pad, t);
          const sign = flip ? 1 : -1;
          clipPlane.normal.set(axis === 'x' ? sign : 0, axis === 'y' ? sign : 0, axis === 'z' ? sign : 0);
          clipPlane.constant = -sign * coord;
          lastParts = s;
          return;
        }
        // Fast path: active part drag with unchanged state.
        if (dragDirty && !skinChanged && !clipChanged && activeGrab && activeGrab === lastActiveGrab && !clipActive) {
          const spreadFactor = Math.min(1, amount / EXPLORE_END);
          for (const i of activeGrab.indices) {
            delta.copy(spread[i]).multiplyScalar(i === skinIndex ? 0 : spreadFactor);
            const grabbedBase = activeGrab.baseByIndex.get(i);
            if (grabbedBase) delta.add(grabbedBase).add(activeGrab.delta);
            delta.toArray(data, i * 4);
            data[i * 4 + 3] = 1;
            translated[i].min.copy(bounds[i].min).add(delta);
            translated[i].max.copy(bounds[i].max).add(delta);
            const picker = pickers[i];
            if (picker && (!picker.position.equals(delta) || picker.scale.x !== 1)) {
              picker.position.copy(delta);
              picker.scale.setScalar(1);
              picker.updateMatrix();
              picker.updateMatrixWorld(true);
            }
            nav.include(translated[i]);
          }
          guides.start();
          for (const i of dragStaticGuides) {
            guideEnd.set(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]).add(centers[i]);
            guides.link(centers[i], guideEnd);
          }
          const primaryIdx = activeGrab.index;
          const origin = activeGrab.indices.length > 1 ? activeGrab.groupCenter : centers[primaryIdx];
          guideEnd.set(data[primaryIdx * 4], data[primaryIdx * 4 + 1], data[primaryIdx * 4 + 2]).add(origin);
          guides.link(origin, guideEnd, activeGrab.indices.length === 1 ? pickers[primaryIdx] : undefined);
          guides.finish();
          partTexture.needsUpdate = true;
          lastParts = s;
          return;
        }
      }
      const only = s.only ? new Set(s.only) : null;
      const hidden = new Set(s.hidden);
      const selection = new Set(s.selected);
      const systems = new Set(s.visible);
      visibleIndices = [];
      groupMembership = undefined;
      parts.forEach((p, i) => {
        const shown = s.isolate
          ? selection.has(p.id)
          : !hidden.has(p.id) && (only ? only.has(p.id) : selection.has(p.id) || systems.has(p.system));
        data[i * 4 + 3] = shown ? 1 : 0;
        const ghosting = !!s.ghost && !s.isolate && selection.size > 0;
        const isPicked = activeGrab ? activeGrab.baseByIndex.has(i) : selection.has(p.id);
        selectedData[i * 4] = shown && isPicked ? 255 : 0;
        selectedData[i * 4 + 1] = ghosting && shown && !isPicked ? 26 : 255;
        selectedData[i * 4 + 2] = 0;
        if (shown) visibleIndices.push(i);
      });
      hasSolid = amount <= EXPLORE_END && visibleIndices.some((i) => !outerSkin[i]);
      pickableIndices.length = 0;
      for (const i of visibleIndices) {
        if (pickers[i] && !(hasSolid && outerSkin[i])) pickableIndices.push(i);
      }
      nav.setVisible(
        visibleIndices
          .filter((i) => !hasSolid || !outerSkin[i])
          .map((i) => translated[i]),
      );
      const members = visibleIndices.join(',');
      const groupMode = s.spreadBy ?? (s.only ? 'part' : 'system');
      const grouping = [members, s.regionLayout, groupMode, s.anchor?.join(',')].join(':');
      membersChanged = amount > 0 && grouping !== spreadKey;
      if (membersChanged) {
        const included = visibleIndices.map((i) => parts[i]);
        const shifts =
          s.regionLayout && groupMode === 'system'
            ? s.regionLayout === 'lungs'
              ? lungSeparation(atlas, included, s.anchor)
              : s.regionLayout === 'back' ? backSeparation(included,s.anchor) : abdominalSeparation(atlas, included, s.anchor)
            : separation(included, groupMode, s.anchor);
        visibleIndices.forEach((i, j) => spread[i].fromArray(shifts[j]));
        spreadKey = grouping;
      }
      if (amount > EXPLORE_END) {
        const browsing = amount === 1 && !overview;
        const key = [
          members,
          browsing ? Math.floor(nav.viewport.width / 100) : 'all',
          nav.aspect.toFixed(3),
        ].join('|');
        if (layoutKey !== key || !collection) {
          collection = createExplosionLayout(
            visibleIndices.map((i) => parts[i]),
            nav.aspect,
            browsing ? nav.viewport.width : undefined,
          );
          inventoryChanged = true;
          layoutKey = key;
        }
      } else {
        collection = undefined;
        layoutKey = '';
      }
      const fraction = T.MathUtils.smoothstep(amount, EXPLORE_END, 1);
      const skinAlone = !visibleIndices.some((i) => !outerSkin[i]);
      cachedSkinAlone = skinAlone;
      const mammaryFatAlone =
        visibleIndices.length > 0 && visibleIndices.every((i) => materialKey(parts[i]) === 'mammary-fat');
      // The envelope is one continuous mesh. Leaving it between separated
      // bones and muscles would draw a second, ghost-sized body.
      if (skinIndex !== undefined && !skinAlone && !selectedData[skinIndex * 4]) {
        const fade = 1 - T.MathUtils.smoothstep(amount, 0, 0.22);
        selectedData[skinIndex * 4 + 1] = Math.round(255 * Math.max(fade, fraction));
      }
      for (const [id, material] of materials) {
        material.color.copy(s.monochrome ? neutral : normalColors.get(id)!);
        if (id === 'integumentary') {
          const alpha = s.skinOpacity ?? (atlas.sex === 'female' ? 0.16 : 0.09);
          material.opacity = skinAlone
            ? 0.88
            : T.MathUtils.lerp(T.MathUtils.clamp(alpha, 0, 1), 0.94, fraction);
        } else if (id === 'mammary-fat') {
          material.opacity = mammaryFatAlone ? 0.86 : T.MathUtils.lerp(0.36, 0.9, fraction);
        }
      }
      const showHidden =
        s.focus?.length &&
        !s.hideHints &&
        !s.monochrome &&
        !s.isolate &&
        !s.clip &&
        amount === 0 &&
        !activeGrab &&
        !s.dissection;
      for (const batch of batches) {
        batch.mesh.visible = batch.indices.some((i) => data[i * 4 + 3] === 1);
        batch.mask.visible = batch.hatch.visible =
          !!showHidden && batch.indices.some((i) => selectedData[i * 4] > 0);
      }
      const dissecting = !s.isolate && !s.hideHints && amount <= EXPLORE_END;
      const recent = s.moveHistory?.at(-1)?.id;
      const lastMoved = recent && s.offsets?.[recent] ? indexById.get(recent) : undefined;
      const primary = activeGrab?.index ?? indexById.get(s.selected[0]) ?? lastMoved;
      const movedCount = s.offsets ? Object.keys(s.offsets).length : 0;
      const historyHeads =
        movedCount > 12
          ? new Set((s.moveHistory ?? []).map((h) => h.id).filter((id) => !!s.offsets?.[id]))
          : undefined;
      dragStaticGuides = [];
      guides.start();
      for (const i of visibleIndices) {
        const cell = collection?.cells.get(parts[i].id);
        const scale = cell ? T.MathUtils.lerp(1, cell.scale, fraction) : 1;
        delta.copy(spread[i]).multiplyScalar(i === skinIndex ? 0 : Math.min(1, amount / EXPLORE_END));
        const saved = dissecting ? s.offsets?.[parts[i].id] : undefined;
        const grabbedBase = activeGrab?.baseByIndex.get(i);
        if (grabbedBase && activeGrab) {
          delta.add(grabbedBase).add(activeGrab.delta);
        } else if (saved) {
          delta.add(guideEnd.fromArray(saved));
        }
        const returningFrom = returning.get(i);
        if (returningFrom) {
          delta.lerp(returningFrom, T.MathUtils.smoothstep(returnTime, 0, 0.32));
        }
        if (cell) {
          // A single uniform scale preserves each part's proportions. The GPU,
          // bounds and raycasters all use exactly this affine transform.
          const c = centers[i];
          delta.multiplyScalar(1 - fraction);
          delta.x += (cell.x - c.x * cell.scale) * fraction;
          delta.y += (cell.y + CELL * 0.106 - c.y * cell.scale) * fraction;
          delta.z -= c.z * cell.scale * fraction;
        }
        if (returningFrom || (isolateTime && selection.has(parts[i].id))) {
          const remaining = returningFrom ? returnTime / 0.32 : isolateTime / 0.38;
          selectedData[i * 4 + 2] = Math.round(255 * Math.sin(Math.PI * remaining));
        } else if (previewSet.size && data[i * 4 + 3] > 0 && previewSet.has(parts[i].id)) {
          selectedData[i * 4 + 2] = 215;
        }
        delta.toArray(data, i * 4);
        data[i * 4 + 3] = scale;
        translated[i].min.copy(bounds[i].min).multiplyScalar(scale).add(delta);
        translated[i].max.copy(bounds[i].max).multiplyScalar(scale).add(delta);
        const picker = pickers[i];
        if (picker && (!picker.position.equals(delta) || picker.scale.x !== scale)) {
          picker.position.copy(delta);
          picker.scale.setScalar(scale);
          picker.updateMatrix();
          picker.updateMatrixWorld(true);
        }
        if (dissecting) {
          if (grabbedBase && activeGrab) {
            nav.include(translated[i]);
            if (i === activeGrab.index) {
              const origin = activeGrab.indices.length > 1 ? activeGrab.groupCenter : centers[i];
              guides.link(
                origin,
                guideEnd.copy(origin).add(delta),
                activeGrab.indices.length === 1 ? picker : undefined,
              );
            }
          } else {
            if (saved) nav.include(translated[i]);
            const drawGuide =
              i === primary ||
              (saved && (!historyHeads || historyHeads.has(parts[i].id))) ||
              (selection.size <= 4 && selection.has(parts[i].id));
            if (drawGuide) {
              if (activeGrab) dragStaticGuides.push(i);
              guides.link(
                centers[i],
                guideEnd.copy(centers[i]).add(delta),
                i === primary && (!selection.size || selection.size === 1) ? picker : undefined,
              );
            }
          }
        }
      }
      guides.finish();
      ensureHdForSelection(s);
      for (const [id, entry] of hdEntries) {
        entry.mesh.visible = false;
        data[(parts.length + entry.slot) * 4 + 3] = 0;
        const partIdx = indexById.get(id);
        if (partIdx !== undefined && pickers[partIdx] && basePickerGeoms[partIdx]) {
          pickers[partIdx]!.geometry = basePickerGeoms[partIdx]!;
        }
      }
      const activeHdIds: string[] = [];
      let activeHdTris = 0;
      let activeBaseTris = 0;
      if (atlas.sex === 'male' && s.isolate && !s.hideHints && s.selected.length > 0 && s.selected.length <= 8) {
        for (const id of s.selected) {
          const entry = hdEntries.get(id);
          const partIdx = indexById.get(id);
          if (!entry || partIdx === undefined || data[partIdx * 4 + 3] <= 0) continue;
          const hdIdx = parts.length + entry.slot;
          data[hdIdx * 4] = data[partIdx * 4];
          data[hdIdx * 4 + 1] = data[partIdx * 4 + 1];
          data[hdIdx * 4 + 2] = data[partIdx * 4 + 2];
          data[hdIdx * 4 + 3] = data[partIdx * 4 + 3];
          selectedData[hdIdx * 4] = selectedData[partIdx * 4];
          selectedData[hdIdx * 4 + 1] = selectedData[partIdx * 4 + 1];
          selectedData[hdIdx * 4 + 2] = selectedData[partIdx * 4 + 2];
          selectedData[hdIdx * 4 + 3] = selectedData[partIdx * 4 + 3];
          data[partIdx * 4 + 3] = 0;
          entry.mesh.visible = true;
          const picker = pickers[partIdx];
          if (picker) {
            picker.geometry = entry.geometry;
            // The HD silhouette may extend past the reduced mesh. Keep the
            // broad-phase ray test and the section plane on the rendered bounds.
            translated[partIdx].copy(entry.geometry.boundingBox!).applyMatrix4(picker.matrixWorld);
          }
          activeHdIds.push(id);
          activeHdTris += entry.meta.tris;
          activeBaseTris += entry.meta.baseTris;
        }
        if (activeHdIds.length) {
          for (const batch of batches) {
            batch.mesh.visible = batch.indices.some((i) => data[i * 4 + 3] > 0);
          }
        }
      }
      setHdStatus(
        activeHdIds.length
          ? { active: true, partIds: activeHdIds, hdTris: activeHdTris, baseTris: activeBaseTris }
          : EMPTY_HD_STATUS,
      );
      const shouldClip = !!s.clip && amount <= EXPLORE_END && !s.hideHints && visibleIndices.length > 0;
      clipBounds.makeEmpty();
      if (shouldClip && s.clip) {
        for (const i of visibleIndices) {
          if (hasSolid && outerSkin[i]) continue;
          clipBounds.union(translated[i]);
        }
        if (clipBounds.isEmpty()) {
          for (const i of visibleIndices) clipBounds.union(translated[i]);
        }
        if (!clipBounds.isEmpty()) {
          const { axis, position, flip } = s.clip;
          const t = T.MathUtils.clamp(position, 0, 1);
          const minVal = clipBounds.min[axis];
          const maxVal = clipBounds.max[axis];
          const pad = Math.max(0.002, (maxVal - minVal) * 0.01);
          const coord = T.MathUtils.lerp(minVal - pad, maxVal + pad, t);
          const sign = flip ? 1 : -1;
          clipPlane.normal.set(axis === 'x' ? sign : 0, axis === 'y' ? sign : 0, axis === 'z' ? sign : 0);
          clipPlane.constant = -sign * coord;
        }
      }
      clipActive = shouldClip && !clipBounds.isEmpty();
      const targetPlanes = clipActive ? clipPlanes : noClipPlanes;
      for (const material of materials.values()) {
        if (material.clippingPlanes !== targetPlanes) material.clippingPlanes = targetPlanes;
      }
      shadow.visible =
        !s.isolate &&
        !s.only &&
        !s.focus?.length &&
        amount < 0.04 &&
        visibleIndices.some((i) => bounds[i].min.y < 0.04) &&
        visibleIndices.some((i) => bounds[i].max.y > 1.3);
      partTexture.needsUpdate = true;
      selectionTexture.needsUpdate = true;
      lastActiveGrab = activeGrab;
      lastParts = s;
    }

    const raycaster = new T.Raycaster();
    const pointer = new T.Vector2();
    const hitPoint = new T.Vector3();
    const intersections: T.Intersection[] = [];
    const projected = new T.Vector3();
    let w = 0,
      h = 0;
    let reportedLabels: LabelPosition[] | undefined;
    function updateLabels() {
      const { labelIds, onLabelPositions, state } = latest.current;
      if (!onLabelPositions) {
        reportedLabels = undefined;
        return;
      }
      const points: LabelPosition[] = [];
      if (labelIds?.length && !state.hideHints) {
        for (const id of labelIds) {
          const i = indexById.get(id);
          if (i === undefined || (!data[i * 4 + 3] && !hdEntries.get(id)?.mesh.visible)) continue;
          const mesh = pickers[i];
          if (!mesh || !selectedData[i * 4 + 1] || (outerSkin[i] && !materials.get('integumentary')?.opacity)) continue;
          const point = projectPartLabel(mesh, camera, w, h, clipActive ? clipPlane : undefined);
          if (point) points.push({ id, ...point });
        }
      }
      const previous = reportedLabels;
      if (previous && previous.length === points.length &&
          points.every(({ id, x, y }, i) => id === previous[i].id && x === previous[i].x && y === previous[i].y)) return;
      reportedLabels = points;
      onLabelPositions(points);
    }
    // Check nearest bounding boxes first. Distant triangles cannot displace a
    // closer true hit, and hidden anatomy never competes for a quiz answer.
    function pick(x: number, y: number, nearby = 0, touchGrab = false): { index: number; point: T.Vector3 } | undefined {
      if (!pickableIndices.length || signal.aborted || latest.current.atlas !== atlas) return;
      if (!ready && (!latest.current.progressivePicking || latest.current.state.hideHints)) return;
      if (amount === 1 && collection) {
        const frame = nav.viewport;
        if (Math.abs(x - frame.x) > frame.width / 2 || Math.abs(y - frame.y) > frame.height / 2) return;
        const grid = nav.gridProjection();
        const point = new T.Vector3((x - grid.x) / grid.scale, (grid.y - y) / grid.scale, 0);
        const part = inventoryAt(collection, point.x, point.y);
        const index = part && indexById.get(part.id);
        if (index !== undefined && pickableIndices.includes(index)) return { index, point };
        return;
      }
      pointer.set((x / w) * 2 - 1, 1 - (y / h) * 2);
      setPickRay(raycaster, pointer, camera);
      const candidates: { i: number; distance: number }[] = [];
      let fallback = -1,
        best = nearby;
      for (const i of pickableIndices) {
        const box = translated[i];
        if (raycaster.ray.intersectBox(box, hitPoint)) {
          candidates.push({
            i,
            distance: box.containsPoint(camera.position) ? 0 : hitPoint.distanceTo(camera.position),
          });
        }
        if (nearby && (touchGrab || amount > EXPLORE_END)) {
          box.getCenter(projected).project(camera);
          const score = Math.hypot(((projected.x - pointer.x) * w) / 2, ((projected.y - pointer.y) * h) / 2);
          if (score <= best && Math.abs(projected.z) <= 1) {
            best = score;
            fallback = i;
          }
        }
      }
      candidates.sort((a, b) => a.distance - b.distance);
      let nearest = Infinity,
        index = -1;
      const point = new T.Vector3();
      for (const { i, distance } of candidates) {
        if (distance > nearest) break;
        intersections.length = 0;
        raycaster.intersectObject(pickers[i]!, false, intersections);
        const hit = firstVisibleHit(intersections, nearest, clipActive ? clipPlane : undefined);
        if (hit) {
          index = i;
          point.copy(hit.point);
          nearest = hit.distance;
        }
      }
      if (index >= 0) return { index, point };
      if (fallback >= 0 && touchGrab) {
        // Use a real visible hit at the nearby projected center. A bounding
        // box alone may be clipped, hollow or concealed behind another mesh.
        translated[fallback].getCenter(projected).project(camera);
        const hit = pick((projected.x + 1) * w / 2, (1 - projected.y) * h / 2);
        return hit?.index === fallback ? hit : undefined;
      }
      if (fallback >= 0) return { index: fallback, point: translated[fallback].getCenter(point) };
    }

    let canvasRect: DOMRect | null = null;
    function invalidateCanvasRect() {
      canvasRect = null;
    }
    function updateCanvasRect() {
      canvasRect = canvas.getBoundingClientRect();
    }
    const pointerNdc = new T.Vector2();
    function position(e: MouseEvent, target = pointerNdc) {
      if (!canvasRect) canvasRect = canvas.getBoundingClientRect();
      return target.set(e.clientX - canvasRect.left, e.clientY - canvasRect.top);
    }

    const tap = new PointerTap();
    const touches = new Map<number, T.Vector2>();
    const dragStart = new T.Vector2();
    let dragging = false,
      panMode = false;
    let pinch: ReturnType<Navigation['beginPinch']> | undefined;
    function releasePart(commit = false) {
      const held = grab;
      grab = undefined;
      if (held?.moved) latest.current.onDraggingPart?.(false);
      if (!held?.moved) return;
      dragDirty = true;
      if (commit) {
        const finalPrimary = held.primaryBase.clone().add(held.delta);
        const snapToZero = finalPrimary.length() < held.snap;
        const moveDelta: [number, number, number] = snapToZero
          ? [-held.primaryBase.x, -held.primaryBase.y, -held.primaryBase.z]
          : [held.delta.x, held.delta.y, held.delta.z];
        if (latest.current.onMoveGroup) {
          latest.current.onMoveGroup(held.concept, moveDelta);
        } else if (latest.current.onMovePart) {
          latest.current.onMovePart(
            parts[held.index].id,
            snapToZero ? [0, 0, 0] : [finalPrimary.x, finalPrimary.y, finalPrimary.z],
          );
        }
      }
      requestDraw();
    }
    function movePart(current: T.Vector2) {
      if (!grab) return;
      const x = T.MathUtils.clamp(current.x, 6, Math.max(6, w - 6));
      const y = T.MathUtils.clamp(current.y, 6, Math.max(6, h - 6));
      grab.delta = grab.translate(x - dragStart.x, y - dragStart.y);
      if (!grab.moved) latest.current.onDraggingPart?.(true);
      grab.moved = dragDirty = true;
    }
    function syncPointers() {
      pinch = undefined;
      if (touches.size === 2) {
        const [a, b] = touches.values();
        const x = (a.x + b.x) / 2,
          y = (a.y + b.y) / 2;
        pinch = nav.beginPinch(x, y, a.distanceTo(b), pick(x, y)?.point);
      } else if (touches.size === 1) {
        const [remaining] = touches.values();
        dragStart.copy(remaining);
        dragging = false;
      } else if (!touches.size) {
        canvas.style.cursor = '';
      }
    }
    function down(e: PointerEvent) {
      updateCanvasRect();
      canvas.setPointerCapture(e.pointerId);
      tap.down(e.pointerId, e.clientX, e.clientY, e.pointerType === 'touch' ? 12 : 5);
      const start = position(e, new T.Vector2());
      if (touches.size === 0) {
        panMode = !!(e.button || e.shiftKey || e.ctrlKey || e.metaKey || latest.current.state.pan);
        const { state, onMovePart, onMoveGroup } = latest.current;
        if (!panMode && (onMoveGroup || onMovePart) && moveEnabled(state) && amount <= EXPLORE_END) {
          const assist = e.pointerType === 'touch' && !!latest.current.progressivePicking && !state.hideHints;
          const hit = pick(start.x, start.y, assist ? 24 : 0, assist);
          if (hit) {
            nav.hold();
            const scope = state.hideHints ? 'part' : (state.grabScope ?? 'organ');
            const group = resolveGroup(atlas, parts[hit.index].id, scope, visibleGroupIds());
            const resolvedIndices = group.ids
              .map((id) => indexById.get(id))
              .filter((i): i is number => i !== undefined);
            const indices = resolvedIndices.length ? resolvedIndices : [hit.index];
            const baseByIndex = new Map(
              indices.map((i) => [i, new T.Vector3().fromArray(state.offsets?.[parts[i].id] ?? [0, 0, 0])]),
            );
            const primaryBase = baseByIndex.get(hit.index) ?? new T.Vector3();
            const groupCenter = new T.Vector3();
            for (const i of indices) groupCenter.add(centers[i]);
            groupCenter.divideScalar(indices.length);
            const translate = partDrag(camera, w, h, hit.point, new T.Vector3());
            grab = {
              concept: group.concept,
              pointer: e.pointerId,
              index: hit.index,
              indices,
              baseByIndex,
              primaryBase,
              groupCenter,
              translate,
              delta: new T.Vector3(),
              moved: false,
              snap: translate(5, 0).length(),
            };
          }
        }
      } else releasePart(); // A second finger starts a pinch and cancels the provisional move.
      touches.set(e.pointerId, start);
      syncPointers();
      canvas.style.cursor = panMode ? 'move' : 'grabbing';
    }
    function move(e: PointerEvent) {
      const previous = touches.get(e.pointerId);
      if (!previous) return;
      tap.move(e.pointerId, e.clientX, e.clientY);
      const current = position(e);
      // Tolerate the same finger drift as PointerTap. A tap should never
      // nudge the model out from beneath the user's fingertip.
      const dx = current.x - previous.x,
        dy = current.y - previous.y;
      if (pinch) {
        const [a, b] = touches.values();
        const other = previous === a ? b : a;
        pinch((current.x + other.x) / 2, (current.y + other.y) / 2, current.distanceTo(other));
      } else if (touches.size === 1) {
        if (!dragging && current.distanceTo(dragStart) <= (e.pointerType === 'touch' ? 12 : 5)) return;
        dragging = true;
        if (grab?.pointer === e.pointerId) movePart(current);
        else if (panMode || amount > 0.8) nav.pan(dx, dy);
        else nav.rotate(dx, dy);
      }
      latest.current.onCompareMove?.(nav.comparisonPose());
      previous.copy(current);
      requestDraw();
    }
    function up(e: PointerEvent) {
      const isTap = tap.up(e.pointerId, e.clientX, e.clientY);
      if (grab?.pointer === e.pointerId) {
        if (!isTap && moveEnabled(latest.current.state)) movePart(position(e));
        releasePart(!isTap && moveEnabled(latest.current.state));
      }
      touches.delete(e.pointerId);
      syncPointers();
      requestDraw();
      if (!isTap || e.button !== 0 || e.shiftKey || e.ctrlKey || e.metaKey) return;
      const { x, y } = position(e);
      const touch = e.pointerType === 'touch';
      let hit = pick(x, y, touch ? 24 : 14);
      // A fine vessel can cover only part of a CSS pixel. Only Explore taps
      // may sample the pixel edges. Never widen a quiz or drag target.
      if (!hit && touch && latest.current.progressivePicking && amount <= EXPLORE_END) {
        hit = pick(x + 0.5, y + 0.5) ?? pick(x - 0.5, y - 0.5)
          ?? pick(x + 0.5, y - 0.5) ?? pick(x - 0.5, y + 0.5);
      }
      if (hit) latest.current.onSelect(parts[hit.index].id);
    }
    function cancel(e: PointerEvent) {
      if (!touches.delete(e.pointerId)) return;
      if (grab?.pointer === e.pointerId) releasePart();
      tap.cancel(e.pointerId);
      syncPointers();
      requestDraw();
    }
    const wheelAnchor = new T.Vector2();
    let wheelTime = -Infinity,
      wheelPoint: T.Vector3 | undefined;
    function wheel(e: WheelEvent) {
      if (!e.deltaY && !e.deltaX) return;
      e.preventDefault();
      if (grab) return;
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? nav.viewport.height : 1;
      if (amount === 1 && !e.ctrlKey && !e.metaKey) {
        nav.pan(-(e.shiftKey ? e.deltaY : e.deltaX) * unit, e.shiftKey ? 0 : -e.deltaY * unit);
        requestDraw();
        return;
      }
      const cursor = position(e);
      if (e.deltaY < 0 && (e.timeStamp - wheelTime > 180 || wheelAnchor.distanceTo(cursor) > 10)) {
        wheelPoint = pick(cursor.x, cursor.y)?.point;
        wheelAnchor.copy(cursor);
      }
      wheelTime = e.deltaY < 0 ? e.timeStamp : -Infinity;
      const pixels = e.deltaY * unit;
      const scale = Math.exp(T.MathUtils.clamp(pixels * (e.ctrlKey ? 0.009 : 0.0021), -0.5, 0.5));
      nav.zoom(scale, cursor.x, cursor.y, wheelPoint);
      latest.current.onCompareMove?.(nav.comparisonPose());
      requestDraw();
    }
    canvas.addEventListener('pointerdown', down, { signal });
    canvas.addEventListener('pointermove', move, { signal });
    canvas.addEventListener('pointerup', up, { signal });
    canvas.addEventListener('pointercancel', cancel, { signal });
    canvas.addEventListener('lostpointercapture', cancel, { signal });
    canvas.addEventListener('wheel', wheel, { passive: false, signal });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault(), { signal });
    window.addEventListener('scroll', invalidateCanvasRect, { passive: true, capture: true, signal });
    window.addEventListener('resize', invalidateCanvasRect, { passive: true, signal });
    canvas.addEventListener(
      'webglcontextlost',
      (e) => {
        e.preventDefault();
        if (disposed || latest.current.atlas !== atlas) return;
        latest.current.onError('The 3D session was paused by your device. Reload to continue.');
      },
      { signal },
    );
    canvas.addEventListener(
      'webglcontextrestored',
      () => {
        if (disposed || latest.current.atlas !== atlas) return;
        latest.current.onError('');
        lastParts = undefined;
        requestDraw();
      },
      { signal },
    );

    let framingKey = '',
      scopeKey = '',
      commandKey = latest.current.state.command?.key;
    let fittedBoxes = bounds;
    let lastFramingState = latest.current.state;
    const direction = new T.Vector3();
    const lastDirection = new T.Vector3();
    function draw(time: number) {
      frame = 0;
      if (disposed || latest.current.atlas !== atlas) return;
      const dt = T.MathUtils.clamp((time - lastTime) / 1000, 0.001, 0.05);
      lastTime = time;
      const { state: s, framing = emptyInsets, onDirection } = latest.current;
      const { clientWidth, clientHeight } = el;
      if (!clientWidth || !clientHeight) return;
      const restorePractice = nav.practiceTransition(latest.current.guidedStep, !!latest.current.practicing);
      const targetDpr = Math.min(devicePixelRatio, clientWidth < 768 || clientHeight < 600 || coarsePointer.matches ? 1.5 : 2);
      const resized = w !== clientWidth || h !== clientHeight || renderer.getPixelRatio() !== targetDpr;
      if (resized) {
        w = clientWidth;
        h = clientHeight;
        canvasRect = null;
        renderer.setPixelRatio(targetDpr);
        hatchMaterial.uniforms.dpr.value = renderer.getPixelRatio();
        renderer.setSize(w, h, false);
      }
      const nextFrame = [w, h, framing.left, framing.right, framing.top, framing.bottom].join(':');
      const reframe = nextFrame !== framingKey;
      if (reframe) {
        nav.resize(w, h, framing);
        framingKey = nextFrame;
      }
      const command = s.command?.key !== commandKey ? s.command?.type : undefined;
      commandKey = s.command?.key;
      const requested = s.isolate || s.hideHints ? 0 : T.MathUtils.clamp(s.explode, 0, 1);
      if (grab && !moveEnabled(s)) releasePart();
      const wasMoving = !grab && amount !== requested;
      const previousAmount = amount;
      if (wasMoving) {
        amount = T.MathUtils.damp(amount, requested, requested === 1 ? 17 : 13, dt);
        if (
          s.hideHints ||
          s.isolate ||
          reducedMotion.matches ||
          Math.abs(amount - requested) < (requested === 1 ? 0.035 : 0.001)
        )
          amount = requested;
      }
      const inventory = amount === 1;
      const focusRequest = dissectionFocus(lastFramingState, s, command === 'fit');
      lastFramingState = s;
      const locating = inventory && s.locate && s.locate.key !== locateKey;
      const fitAll = inventory && command === 'fit';
      const selectedChanged = lastParts?.selected !== s.selected;
      const isolationChanged = !!lastParts && lastParts.isolate !== s.isolate;
      const animating = returnTime > 0 || isolateTime > 0;
      if (reducedMotion.matches || s.hideHints || grab || inventory) {
        isolateTime = returnTime = 0;
        returning.clear();
      } else {
        isolateTime = isolationChanged ? 0.38 : Math.max(0, isolateTime - dt);
        if (lastParts?.offsets !== s.offsets || isolationChanged) {
          returning.clear();
          for (const i of visibleIndices) {
            const id = parts[i].id;
            if (
              (lastParts?.offsets?.[id] && !s.offsets?.[id]) ||
              (isolationChanged && (s.isolate ? s.selected : lastParts?.selected)?.includes(id))
            ) {
              returning.set(i, new T.Vector3().fromArray(data, i * 4));
            }
          }
          returnTime = returning.size ? 0.32 : 0;
        } else {
          returnTime = Math.max(0, returnTime - dt);
          if (!returnTime) returning.clear();
        }
      }
      const previewIds = latest.current.previewIds;
      const previewSet = new Set(previewIds && previewIds.length ? previewIds : undefined);
      const previewKey = previewIds && previewIds.length ? previewIds.join(',') : '';
      const previewChanged = previewKey !== lastPreviewKey;
      lastPreviewKey = previewKey;
      const partsChanged =
        animating ||
        previewChanged ||
        lastParts?.visible !== s.visible ||
        selectedChanged ||
        lastParts?.only !== s.only ||
        lastParts?.hidden !== s.hidden ||
        lastParts?.isolate !== s.isolate ||
        lastParts?.ghost !== s.ghost ||
        lastParts?.monochrome !== s.monochrome ||
        lastParts?.skinOpacity !== s.skinOpacity ||
        lastParts?.regionLayout !== s.regionLayout ||
        lastParts?.spreadBy !== s.spreadBy ||
        lastParts?.grabScope !== s.grabScope ||
        lastParts?.anchor !== s.anchor ||
        lastParts?.dissection !== s.dissection ||
        lastParts?.offsets !== s.offsets ||
        lastParts?.focus !== s.focus ||
        lastParts?.hideHints !== s.hideHints ||
        lastParts?.clip !== s.clip;
      if (!inventory || locating) overview = false;
      if (fitAll) overview = true;
      inventoryChanged = membersChanged = false;
      const geometryChanged = partsChanged || wasMoving || (reframe && amount > 0) || fitAll || locating || dragDirty;
      if (geometryChanged) {
        updateParts(s, wasMoving || animating || previewChanged || (reframe && amount > 0) || fitAll || locating, previewSet);
        contacts.sync(!s.hideHints && !s.clip && !s.isolate && !s.ghost);
        dragDirty = false;
      }
      if (!touches.size && canvas.style.cursor !== 'pointer')
        canvas.style.cursor = s.pan || amount > 0.8 ? 'move' : '';

      // Highlighting or inspecting a mesh must not reset an orbit or repack a
      // collection. Only membership, an explicit fit, or a viewport change can.
      const focus = s.isolate ? s.selected : s.focus?.length ? s.focus : s.only;
      const focused = !s.hideHints && !s.isolate && !!s.focus?.length && !!s.selected.length;
      const separated = amount > 0 || (s.dissection && !s.isolate && !s.hideHints);
      const kind = inventory
        ? 'inventory'
        : separated
          ? 'separated'
          : focused
            ? 'context'
            : s.isolate || s.only
              ? 'detail'
              : focus
                ? 'context'
                : 'body';
      const targetKey =
        separated || (s.only && !s.isolate && !s.hideHints && !focused) ? 'region' : focus?.join(',');
      const nextView = [s.view, s.angle, s.reset].join(':');
      const nextKey = [kind, nextView, targetKey, s.hideHints ? s.focusBounds : undefined].join(':');
      const newScope = nextKey !== scopeKey || command === 'fit';
      const adjust = reframe || newScope || wasMoving || membersChanged || inventoryChanged;
      if (inventory && collection?.order.length) {
        if (adjust || locating || selectedChanged) {
          const target = collection.cells.get((locating && s.locate ? s.locate.id : s.selected[0]) ?? '');
          const mode = fitAll
            ? 'fit'
            : locating
              ? 'locate'
              : previousAmount !== 1 || membersChanged
                ? 'browse'
                : 'keep';
          nav.inventory(collection.width, collection.height, CELL, mode, target);
          locateKey = s.locate?.key;
        }
      } else if (adjust) {
        const keepPose = reframe && !newScope && !wasMoving && !membersChanged;
        if (!keepPose) {
          if (kind === 'separated') fittedBoxes = visibleIndices.map((i) => translated[i]);
          else if (s.hideHints && s.focusBounds) {
            const [lo, hi] = s.focusBounds;
            fittedBoxes = [new T.Box3(new T.Vector3().fromArray(lo), new T.Vector3().fromArray(hi))];
          }
          else if (focus) fittedBoxes = focus.map((id) => byId.get(id)).filter((b): b is T.Box3 => !!b);
          else fittedBoxes = visibleIndices.map((i) => bounds[i]);
          if (!fittedBoxes.length) fittedBoxes = bounds;
        }
        const front = amount > EXPLORE_END;
        const holdOrbit =
          !front &&
          previousAmount <= EXPLORE_END &&
          viewKey === nextView &&
          command !== 'fit' &&
          (wasMoving || amount > 0);
        nav.fit(
          fittedBoxes,
          kind,
          front ? 'front' : s.view,
          front ? 0 : s.angle,
          keepPose,
          holdOrbit,
          !!focusRequest || (isolationChanged && !s.hideHints && !front),
        );
        if (focusRequest) {
          nav.focusMoved(visibleIndices.filter(i => focusRequest.has(parts[i].id)).map(i => translated[i]));
        }
      }
      if (restorePractice) nav.matchComparison(restorePractice);
      scopeKey = nextKey;
      viewKey = nextView;
      if (adjust) {
        wheelTime = -Infinity;
        canvas.style.clipPath = inventory
          ? 'inset(' +
            [framing.top, framing.right, framing.bottom, framing.left].map((v) => v + 'px').join(' ') +
            ')'
          : '';
      }
      if (command) {
        const step = T.MathUtils.degToRad(15);
        if (command === 'in' || command === 'out') nav.zoom(command === 'in' ? 0.78 : 1 / 0.78);
        if (command === 'left' || command === 'right') {
          const sign = command === 'left' ? -1 : 1;
          if (amount > 0.8) nav.pan(-sign * 96, 0);
          else nav.orbit(sign * step, 0);
        }
        if (command === 'up' || command === 'down') {
          const sign = command === 'up' ? 1 : -1;
          if (amount > 0.8) nav.pan(0, sign * 96);
          else nav.orbit(0, sign * step);
        }
      }
      const spinning = s.rotate && amount <= EXPLORE_END && !touches.size;
      if (spinning) nav.orbit(dt * 0.26, 0);
      const moving = nav.step(dt, reducedMotion.matches);
      camera.getWorldDirection(direction).negate();
      if (onDirection && direction.distanceToSquared(lastDirection) > 1e-12) {
        onDirection(direction.x, direction.y, direction.z);
        lastDirection.copy(direction);
      }
      const range = board.draw(inventory ? collection : undefined, s.selected, framing);
      const rangeKey = range.join(',');
      if (reportedRange !== rangeKey) {
        reportedRange = rangeKey;
        latest.current.onInventoryRange?.(range[0], range[1], range[2]);
      }
      updateContext(latest.current.contextIds, !!latest.current.dark);
      renderer.render(scene, camera);
      updateLabels();
      if (moving || spinning || returnTime || isolateTime || (!grab && amount !== requested)) requestDraw();
    }
    const observer = new ResizeObserver(() => {
      canvasRect = null;
      requestDraw();
    });
    observer.observe(el);
    requestDraw();
    return () => {
      if (grab?.moved) latest.current.onDraggingPart?.(false);
      disposed = true;
      redraw.current = null;
      orbitHandler.current = null;
      if (latest.current.compareBridge?.current === applyExternalOrbit) {
        latest.current.compareBridge.current = null;
      }
      abort.abort();
      cancelAnimationFrame(frame);
      observer.disconnect();
      for (const geometry of geometries) geometry.dispose();
      for (const entry of hdEntries.values()) entry.geometry.dispose();
      hdEntries.clear();
      setHdStatus(EMPTY_HD_STATUS);
      for (const material of materials.values()) material.dispose();
      outline.dispose();
      landmark.dispose();
      maskMaterial.dispose();
      hatchMaterial.dispose();
      pickingMaterial.dispose();
      shadow.geometry.dispose();
      shadow.material.map?.dispose();
      shadow.material.dispose();
      guides.dispose();
      board.remove();
      environment.dispose();
      selectionTexture.dispose();
      partTexture.dispose();
      renderer.dispose();
      canvas.remove();
    };
  }, [atlas]);
  return <div className="scene" ref={host} />;
}
