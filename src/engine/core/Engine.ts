import * as THREE from 'three/webgpu';
import { EventEmitter } from './EventEmitter';
import { EngineLogger } from './Logger';
import { SceneManager } from './SceneManager';
import { SceneNode } from './SceneNode';
import { CommandHistory, LambdaCommand } from './CommandHistory';
import { Serializer } from './Serializer';
import { AssetLoader } from './AssetLoader';
import { EditorCameraController } from './EditorCameraController';
import { ViewportInteraction } from './ViewportInteraction';
import { EnvironmentSystem } from '../graphics/EnvironmentSystem';
import { RenderPipelineManager } from '../graphics/RenderPipelineManager';
import {
  AtmospherePresetName,
  EngineStats,
  LightType,
  PBRMaterialParams,
  PlayState,
  PrimitiveType,
  SceneTreeSnapshotItem,
  SerializedScene,
  ShadingMode,
  TrackParams,
  TransformMode,
  TransformSpace,
  VehicleCameraMode,
  VehiclePhysicsParams,
  VehicleTelemetry,
  WorldEnvironmentParams,
} from './types';
import { GroupNode } from '../nodes/GroupNode';
import { MeshNode } from '../nodes/MeshNode';
import { LightNode } from '../nodes/LightNode';
import { CameraNode } from '../nodes/CameraNode';
import { TerrainNode } from '../nodes/TerrainNode';
import { TrackNode } from '../nodes/TrackNode';
import { VehicleNode } from '../nodes/VehicleNode';
import { ObstacleQueryFn } from '../physics/PhysicsTypes';
import { Vec3 as PhysVec3 } from '../physics/PhysicsMath';
import { ATMOSPHERE_PRESETS, WorldEnvironmentNode } from '../nodes/WorldEnvironmentNode';
import { buildDefaultShowcaseScene } from '../presets/DefaultShowcaseScene';

export interface EngineEvents {
  ready: { backend: 'WebGPU' | 'WebGL2' };
  error: string;
  hierarchyChanged: SceneTreeSnapshotItem[];
  selectionChanged: string | null;
  nodeChanged: SceneNode;
  stats: EngineStats;
  playStateChanged: PlayState;
  transformStateChanged: { mode: TransformMode; space: TransformSpace; snap: boolean };
  shadingModeChanged: ShadingMode;
  gridVisibleChanged: boolean;
  flySpeedChanged: number;
  historyChanged: { canUndo: boolean; canRedo: boolean; undoLabel: string | null; redoLabel: string | null };
  environmentChanged: WorldEnvironmentParams;
  vehicleTelemetry: VehicleTelemetry | null;
  [key: string]: unknown;
}

const FIXED_DT = 1 / 120;
const FRAME_HISTORY_LENGTH = 90;

/**
 * Dinamika Engine Core Runtime.
 * Completely decoupled from React — drives WebGPURenderer, TSL RenderPipeline,
 * Atmosphere/Clouds/Fog, Godot-style SceneManager, UE5 camera, PIE mode,
 * CommandHistory Undo/Redo, and 120Hz fixed-timestep accumulator loop.
 */
export class Engine extends EventEmitter<EngineEvents> {
  public readonly sceneManager = new SceneManager();
  public readonly history = new CommandHistory();
  public readonly assetLoader = new AssetLoader();

  private container: HTMLElement | null = null;
  private renderer: THREE.WebGPURenderer | null = null;
  private editorCamera: THREE.PerspectiveCamera | null = null;
  private cameraController: EditorCameraController | null = null;
  private interaction: ViewportInteraction | null = null;
  private pipeline: RenderPipelineManager | null = null;
  private environmentSystem: EnvironmentSystem | null = null;

  private backend: 'WebGPU' | 'WebGL2' | 'Initializing' = 'Initializing';
  private playState: PlayState = 'stopped';
  private pieSnapshot: SerializedScene | null = null;
  private pieNodeSnapshots = new Map<
    string,
    {
      position: [number, number, number];
      rotation: [number, number, number];
      scale: [number, number, number];
    }
  >();
  private pieCamSnapshot: { fov: number; near: number } | null = null;

  // PIE Driving input & camera state
  private readonly driveKeys = new Set<string>();
  private vehicleCameraMode: VehicleCameraMode = 'chase';
  private pedalThrottle = 0;
  private pedalBrake = 0;
  private camLookYaw = 0;
  private camLookPitch = 0;
  private camOrbitZoom = 1.0;
  private camDragging = false;
  private camLastX = 0;
  private camLastY = 0;
  private wheelCamIndex: 0 | 1 | 2 | 3 = 0;
  private telemetryTimer = 0;
  private readonly sCamYAxis = new THREE.Vector3(0, 1, 0);
  private readonly sCamXAxis = new THREE.Vector3(1, 0, 0);
  private readonly sCamBaseLook = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI);
  private readonly sCamYawQ = new THREE.Quaternion();
  private readonly sCamPitchQ = new THREE.Quaternion();
  private readonly sCamOffset = new THREE.Vector3();
  private readonly sCamTarget = new THREE.Vector3();
  private readonly sCamUp = new THREE.Vector3();

  private initialized = false;
  private disposed = false;
  private rafId: number | null = null;
  private lastFrameTime = 0;
  private physicsAccumulator = 0;
  private physicsStepsCounter = 0;
  private physicsStepsPerSec = 0;

  private statsTimer = 0;
  private frameAccumMs = 0;
  private peakFrameMs = 0;
  private frameCount = 0;
  private frameHistory: number[] = [];
  private autosaveTimer: number | null = null;

  constructor() {
    super();

    this.sceneManager.on('hierarchyChanged', (tree) => {
      this.emit('hierarchyChanged', tree);
      this.scheduleAutosave();
    });

    this.sceneManager.on('selectionChanged', (id) => {
      this.interaction?.syncSelection(this.sceneManager.selectedNode);
      this.emit('selectionChanged', id);
    });

    // Note: Do NOT trigger autosave or duplicate environment apply on every nodeChanged tick.
    // Commits (drag end / discrete edits / undo / redo) schedule autosave explicitly.
    this.sceneManager.on('nodeChanged', (node) => {
      this.emit('nodeChanged', node);
    });

    this.history.on('change', (state) => {
      this.emit('historyChanged', state);
      this.scheduleAutosave();
    });
  }

  public get isReady(): boolean {
    return this.initialized;
  }

  public get currentPlayState(): PlayState {
    return this.playState;
  }

  public get currentBackend(): 'WebGPU' | 'WebGL2' | 'Initializing' {
    return this.backend;
  }

  public async mount(container: HTMLElement): Promise<void> {
    if (this.disposed) return;
    this.container = container;

    const width = Math.max(320, container.clientWidth);
    const height = Math.max(200, container.clientHeight);

    EngineLogger.info('Engine', 'Initializing Dinamika WebGPU Renderer...');

    const renderer = new THREE.WebGPURenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.toneMappingExposure = 1.08;

    try {
      await renderer.init();
    } catch (err) {
      EngineLogger.error('Engine', 'WebGPURenderer initialization failed', err);
      this.emit('error', String(err));
      return;
    }

    if (this.disposed) {
      renderer.dispose();
      return;
    }

    this.renderer = renderer;
    const backendObj = renderer.backend as { isWebGPUBackend?: boolean };
    this.backend = backendObj?.isWebGPUBackend ? 'WebGPU' : 'WebGL2';

    renderer.domElement.style.display = 'block';
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    renderer.domElement.style.outline = 'none';
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    // Editor perspective camera framed on the hero Golden Hour proving ground
    const editorCamera = new THREE.PerspectiveCamera(50, width / height, 0.2, 3500);
    this.editorCamera = editorCamera;

    const cameraController = new EditorCameraController(editorCamera, renderer.domElement);
    cameraController.setPose([6.5, 2.8, 9.5], [0, 0.9, -2.0]);
    cameraController.on('speedChanged', (speed) => {
      this.emit('flySpeedChanged', speed);
    });
    this.cameraController = cameraController;

    // Viewport selection, BoxHelper outline, GridHelper, TransformControls
    const interaction = new ViewportInteraction(
      this.sceneManager,
      editorCamera,
      renderer.domElement,
      this.history,
      {
        onTransformLiveUpdate: (node) => {
          this.sceneManager.notifyNodeChanged(node);
        },
        onGizmoDraggingChanged: (dragging) => {
          cameraController.setEnabled(!dragging);
        },
      },
    );
    this.interaction = interaction;

    // Native WebGPU RenderPipeline + TSL Bloom + Vignette
    const pipeline = new RenderPipelineManager(renderer, this.sceneManager.threeScene, editorCamera);
    this.pipeline = pipeline;

    // Physically-based Sky, Volumetric Clouds, Height Fog, PMREM IBL
    const envSystem = new EnvironmentSystem(renderer, this.sceneManager.threeScene, pipeline);
    this.environmentSystem = envSystem;

    // Build Default Golden Hour Showcase Scene
    buildDefaultShowcaseScene(this.sceneManager);

    const envNode = this.sceneManager.environmentNode;
    if (envNode) {
      envSystem.apply(envNode.params, this.sceneManager.sunLightNode, 'immediate');
      this.emit('environmentChanged', { ...envNode.params });
    }

    this.syncCloudShadowsToTerrain();
    interaction.syncSelection(this.sceneManager.selectedNode);

    this.initialized = true;
    EngineLogger.info('Engine', `Ready on ${this.backend} backend (${width}×${height}). Showcase scene loaded.`);
    this.emit('ready', { backend: this.backend });
    this.emit('hierarchyChanged', this.sceneManager.getTreeSnapshot());
    this.emit('selectionChanged', this.sceneManager.selectedNodeId);
    this.emit('transformStateChanged', {
      mode: interaction.getMode(),
      space: interaction.getSpace(),
      snap: interaction.isSnapEnabled(),
    });
    this.emit('shadingModeChanged', pipeline.getShadingMode());
    this.emit('gridVisibleChanged', interaction.isGridVisible());
    this.emit('flySpeedChanged', cameraController.speed);
    this.emit('historyChanged', this.history.getSnapshot());

    this.lastFrameTime = performance.now();
    this.bindDriveInputs();
    this.startLoop();
  }

  private bindDriveInputs(): void {
    window.addEventListener('keydown', this.onDriveKeyDown);
    window.addEventListener('keyup', this.onDriveKeyUp);
    window.addEventListener('blur', this.onDriveBlur);
    const el = this.renderer?.domElement;
    if (el) {
      el.addEventListener('pointerdown', this.onPlayPointerDown);
      window.addEventListener('pointermove', this.onPlayPointerMove);
      window.addEventListener('pointerup', this.onPlayPointerUp);
      el.addEventListener('dblclick', this.onPlayDoubleClick);
      el.addEventListener('wheel', this.onPlayWheel, { passive: false });
      el.addEventListener('contextmenu', this.onPlayContextMenu);
    }
  }

  private resetCameraLook(): void {
    this.camLookYaw = 0;
    this.camLookPitch = 0;
    this.camOrbitZoom = 1.0;
    this.camDragging = false;
  }

  private onPlayContextMenu = (e: MouseEvent): void => {
    if (this.playState === 'playing' && this.vehicleCameraMode !== 'free') {
      e.preventDefault();
    }
  };

  private onPlayPointerDown = (e: PointerEvent): void => {
    if (this.playState !== 'playing' || !this.sceneManager.activeVehicle || this.vehicleCameraMode === 'free') {
      return;
    }
    if (e.button === 0 || e.button === 2) {
      this.camDragging = true;
      this.camLastX = e.clientX;
      this.camLastY = e.clientY;
    }
  };

  private onPlayPointerMove = (e: PointerEvent): void => {
    if (!this.camDragging || this.playState !== 'playing' || this.vehicleCameraMode === 'free') {
      return;
    }
    const dx = e.clientX - this.camLastX;
    const dy = e.clientY - this.camLastY;
    this.camLastX = e.clientX;
    this.camLastY = e.clientY;

    const sens = this.vehicleCameraMode === 'cockpit' ? 0.0045 : 0.0055;
    this.camLookYaw -= dx * sens;
    this.camLookPitch += dy * sens;

    if (this.vehicleCameraMode === 'cockpit' || this.vehicleCameraMode === 'hood') {
      this.camLookYaw = Math.max(-2.35, Math.min(2.35, this.camLookYaw));
      this.camLookPitch = Math.max(-0.65, Math.min(0.65, this.camLookPitch));
    } else if (this.vehicleCameraMode === 'wheel') {
      this.camLookPitch = Math.max(-0.08, Math.min(0.85, this.camLookPitch));
    } else {
      // Chase cam full 360° yaw orbit
      this.camLookPitch = Math.max(-0.12, Math.min(1.05, this.camLookPitch));
    }
  };

  private onPlayPointerUp = (): void => {
    this.camDragging = false;
  };

  private onPlayDoubleClick = (): void => {
    if (this.playState === 'playing' && this.vehicleCameraMode !== 'free') {
      this.resetCameraLook();
    }
  };

  private onPlayWheel = (e: WheelEvent): void => {
    if (
      this.playState !== 'playing' ||
      !this.sceneManager.activeVehicle ||
      (this.vehicleCameraMode !== 'chase' && this.vehicleCameraMode !== 'wheel')
    ) {
      return;
    }
    e.preventDefault();
    this.camOrbitZoom = Math.max(0.65, Math.min(1.65, this.camOrbitZoom + e.deltaY * 0.001));
  };

  private getWheelCamCorner(): 'FL' | 'FR' | 'RL' | 'RR' {
    const corners = ['FL', 'FR', 'RL', 'RR'] as const;
    return corners[this.wheelCamIndex];
  }

  private onDriveKeyDown = (e: KeyboardEvent): void => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    this.driveKeys.add(e.code);

    if (this.playState === 'playing' && this.sceneManager.activeVehicle) {
      if (e.code === 'KeyC' && !e.repeat) {
        this.cycleVehicleCamera();
      } else if (e.code === 'KeyV' && !e.repeat) {
        this.resetCameraLook();
      } else if (e.code === 'KeyX' && !e.repeat && this.vehicleCameraMode === 'wheel') {
        this.wheelCamIndex = ((this.wheelCamIndex + 1) % 4) as 0 | 1 | 2 | 3;
        this.resetCameraLook();
        EngineLogger.info('Camera', `Wheel cam corner: ${this.getWheelCamCorner()}`);
      } else if (e.code === 'KeyR' && !e.repeat) {
        this.sceneManager.activeVehicle.resetPhysicsAndDamage();
        this.pedalThrottle = 0;
        this.pedalBrake = 0;
        EngineLogger.info('Vehicle', 'Reset vehicle to start grid & repaired damage.');
      }
      if (
        e.code === 'ArrowUp' ||
        e.code === 'ArrowDown' ||
        e.code === 'ArrowLeft' ||
        e.code === 'ArrowRight' ||
        e.code === 'Space'
      ) {
        e.preventDefault();
      }
    }
  };

  private onDriveKeyUp = (e: KeyboardEvent): void => {
    this.driveKeys.delete(e.code);
  };

  private onDriveBlur = (): void => {
    this.driveKeys.clear();
  };

  public resize(width: number, height: number): void {
    if (!this.renderer || !this.editorCamera) return;
    const w = Math.max(100, Math.floor(width));
    const h = Math.max(100, Math.floor(height));
    this.editorCamera.aspect = w / h;
    this.editorCamera.updateProjectionMatrix();
    this.sceneManager.activeGameCamera?.setAspect(w / h);
    this.renderer.setSize(w, h);
  }

  private startLoop(): void {
    const tick = (now: number) => {
      if (this.disposed) return;
      this.rafId = requestAnimationFrame(tick);

      const rawDtMs = now - this.lastFrameTime;
      this.lastFrameTime = now;
      const dt = Math.min(0.05, Math.max(0.0001, rawDtMs / 1000));

      // Fixed-timestep simulation accumulator (120Hz ready for future non-vehicle physics;
      // VehicleController owns its own deterministic 360Hz accumulator + pose interpolation)
      if (this.playState === 'playing' && !this.sceneManager.activeVehicle) {
        this.physicsAccumulator += dt;
        while (this.physicsAccumulator >= FIXED_DT) {
          this.fixedUpdate(FIXED_DT);
          this.physicsAccumulator -= FIXED_DT;
          this.physicsStepsCounter++;
        }
      }

      this.renderUpdate(dt);

      // Accumulate throttled telemetry (~4Hz)
      this.frameAccumMs += rawDtMs;
      if (rawDtMs > this.peakFrameMs) this.peakFrameMs = rawDtMs;
      this.frameCount++;
      this.statsTimer += dt;
      this.frameHistory.push(Math.min(60, rawDtMs));
      if (this.frameHistory.length > FRAME_HISTORY_LENGTH) {
        this.frameHistory.shift();
      }

      if (this.statsTimer >= 0.25) {
        const avgMs = this.frameAccumMs / Math.max(1, this.frameCount);
        const peakMs = this.peakFrameMs;
        const fps = Math.round(1000 / Math.max(0.1, avgMs));
        const activeVehicle = this.playState === 'playing' ? this.sceneManager.activeVehicle : null;
        this.physicsStepsPerSec = activeVehicle
          ? activeVehicle.telemetry.substepsPerSec
          : Math.round(this.physicsStepsCounter / this.statsTimer);
        this.physicsStepsCounter = 0;
        this.frameAccumMs = 0;
        this.peakFrameMs = 0;
        this.frameCount = 0;
        this.statsTimer = 0;

        const info = this.renderer?.info;
        const renderInfo = info?.render as
          | { drawCalls?: number; frameCalls?: number; calls?: number; triangles?: number }
          | undefined;
        const perfMem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
        const memoryMB = perfMem ? Math.round(perfMem.usedJSHeapSize / (1024 * 1024)) : null;

        this.emit('stats', {
          backend: this.backend,
          fps,
          frameTimeMs: Number(avgMs.toFixed(2)),
          peakFrameTimeMs: Number(peakMs.toFixed(2)),
          frameTimeHistory: [...this.frameHistory],
          drawCalls: renderInfo?.drawCalls ?? renderInfo?.frameCalls ?? 0,
          triangles: renderInfo?.triangles ?? 0,
          geometries: info?.memory?.geometries ?? 0,
          textures: info?.memory?.textures ?? 0,
          nodeCount: this.sceneManager.nodeCount,
          memoryMB,
          physicsStepsPerSec: this.physicsStepsPerSec,
        });
      }
    };

    this.rafId = requestAnimationFrame(tick);
  }

  private getDriveInput(dt: number) {
    const targetThrottle =
      this.driveKeys.has('KeyW') || this.driveKeys.has('ArrowUp') ? 1 : 0;
    const targetBrake =
      this.driveKeys.has('KeyS') || this.driveKeys.has('ArrowDown') ? 1 : 0;
    const left =
      this.driveKeys.has('KeyA') || this.driveKeys.has('ArrowLeft') ? 1 : 0;
    const right =
      this.driveKeys.has('KeyD') || this.driveKeys.has('ArrowRight') ? 1 : 0;
    const handbrake = this.driveKeys.has('Space') ? 1 : 0;
    const shiftUp = this.driveKeys.has('KeyE');
    const shiftDown = this.driveKeys.has('KeyQ');

    // Progressive keyboard pedal ramping for realistic weight transfer & trail-braking
    const tRate = targetThrottle > this.pedalThrottle ? 9.0 : 14.0;
    const bRate = targetBrake > this.pedalBrake ? 9.0 : 14.0;
    this.pedalThrottle += Math.max(-tRate * dt, Math.min(tRate * dt, targetThrottle - this.pedalThrottle));
    this.pedalBrake += Math.max(-bRate * dt, Math.min(bRate * dt, targetBrake - this.pedalBrake));

    return {
      throttle: this.pedalThrottle,
      brake: this.pedalBrake,
      steer: left - right, // +1 = left (+X), -1 = right (-X)
      handbrake,
      shiftUp,
      shiftDown,
    };
  }

  private fixedUpdate(_fixedDt: number): void {
    // Reserved for future 120Hz non-vehicle rigid-body physics modules
  }

  private updateVehicleCamera(_dt: number, cam: THREE.PerspectiveCamera, vehicle: VehicleNode): void {
    const vPos = vehicle.object3D.position;
    const vQuat = vehicle.object3D.quaternion;

    if (this.vehicleCameraMode === 'chase') {
      // Rigidly locked to car chassis (zero lerp/inertia lag) with 360° mouse look-around
      const dist = 5.9 * this.camOrbitZoom;
      const basePitch = 0.15 + this.camLookPitch;
      const cosP = Math.cos(basePitch);
      this.sCamOffset.set(
        -Math.sin(this.camLookYaw) * cosP * dist,
        1.05 + Math.sin(basePitch) * dist,
        -Math.cos(this.camLookYaw) * cosP * dist,
      ).applyQuaternion(vQuat);

      cam.position.copy(vPos).add(this.sCamOffset);
      cam.position.y = Math.max(cam.position.y, vPos.y + 0.35);

      const lookAheadZ = Math.abs(this.camLookYaw) > 0.05 ? 0.0 : 2.2;
      this.sCamTarget.set(0, 0.95, lookAheadZ).applyQuaternion(vQuat).add(vPos);
      this.sCamUp.set(0, 1, 0).applyQuaternion(vQuat);
      cam.up.copy(this.sCamUp);
      cam.lookAt(this.sCamTarget);

      if (Math.abs(cam.fov - 54) > 0.05 || cam.near !== 0.2) {
        cam.fov = 54;
        cam.near = 0.2;
        cam.updateProjectionMatrix();
      }
    } else if (this.vehicleCameraMode === 'cockpit') {
      // Driver eye rigidly locked inside cabin with free head look-around
      this.sCamOffset.set(0.309, 1.01, -0.34).applyQuaternion(vQuat);
      cam.position.copy(vPos).add(this.sCamOffset);

      this.sCamYawQ.setFromAxisAngle(this.sCamYAxis, this.camLookYaw);
      this.sCamPitchQ.setFromAxisAngle(this.sCamXAxis, this.camLookPitch);
      cam.quaternion
        .copy(vQuat)
        .multiply(this.sCamYawQ)
        .multiply(this.sCamBaseLook)
        .multiply(this.sCamPitchQ);

      if (Math.abs(cam.fov - 62) > 0.05 || cam.near !== 0.05) {
        cam.fov = 62;
        cam.near = 0.05;
        cam.updateProjectionMatrix();
      }
    } else if (this.vehicleCameraMode === 'wheel') {
      // Close-up tire flex camera rigidly mounted relative to selected wheel hub
      const hubs: ReadonlyArray<[number, number, number, number]> = [
        [0.84, 0.34, 1.58, 1], // FL
        [-0.84, 0.34, 1.58, -1], // FR
        [0.84, 0.34, -1.34, 1], // RL
        [-0.84, 0.34, -1.34, -1], // RR
      ];
      const [hx, _hy, hz, sideSign] = hubs[this.wheelCamIndex];
      const baseAngle = sideSign > 0 ? Math.PI * 0.72 : -Math.PI * 0.72;
      const orbitYaw = baseAngle + this.camLookYaw;
      const orbitPitch = 0.11 + this.camLookPitch;
      const dist = 1.45 * this.camOrbitZoom;
      const cosP = Math.cos(orbitPitch);

      this.sCamTarget.set(hx, 0.2, hz);
      this.sCamOffset.set(
        this.sCamTarget.x + Math.sin(orbitYaw) * cosP * dist,
        Math.max(0.14, this.sCamTarget.y + Math.sin(orbitPitch) * dist),
        this.sCamTarget.z + Math.cos(orbitYaw) * cosP * dist,
      ).applyQuaternion(vQuat);

      cam.position.copy(vPos).add(this.sCamOffset);
      cam.position.y = Math.max(cam.position.y, vPos.y + 0.1);

      const worldTarget = this.sCamTarget.applyQuaternion(vQuat).add(vPos);
      this.sCamUp.set(0, 1, 0).applyQuaternion(vQuat);
      cam.up.copy(this.sCamUp);
      cam.lookAt(worldTarget);

      if (Math.abs(cam.fov - 46) > 0.05 || cam.near !== 0.05) {
        cam.fov = 46;
        cam.near = 0.05;
        cam.updateProjectionMatrix();
      }
    } else if (this.vehicleCameraMode === 'hood') {
      this.sCamOffset.set(0, 1.08, 0.85).applyQuaternion(vQuat);
      cam.position.copy(vPos).add(this.sCamOffset);

      this.sCamYawQ.setFromAxisAngle(this.sCamYAxis, this.camLookYaw);
      this.sCamPitchQ.setFromAxisAngle(this.sCamXAxis, this.camLookPitch);
      cam.quaternion
        .copy(vQuat)
        .multiply(this.sCamYawQ)
        .multiply(this.sCamBaseLook)
        .multiply(this.sCamPitchQ);

      if (Math.abs(cam.fov - 58) > 0.05 || cam.near !== 0.15) {
        cam.fov = 58;
        cam.near = 0.15;
        cam.updateProjectionMatrix();
      }
    }
  }

  private renderUpdate(dt: number): void {
    if (!this.pipeline || !this.editorCamera || !this.environmentSystem) return;

    const activeCam = this.getActiveRenderCamera();
    const vehicle = this.sceneManager.activeVehicle;

    if (this.playState === 'playing' && vehicle && this.vehicleCameraMode !== 'free') {
      if (vehicle.isLoaded) {
        vehicle.updateFrame(dt, this.getDriveInput(dt));
      }
      this.updateVehicleCamera(dt, activeCam as THREE.PerspectiveCamera, vehicle);

      // Emit vehicle telemetry at ~20Hz
      this.telemetryTimer += dt;
      if (this.telemetryTimer >= 0.05) {
        this.telemetryTimer = 0;
        this.emit('vehicleTelemetry', {
          ...vehicle.telemetry,
          cameraMode: this.vehicleCameraMode,
          wheelCamCorner: this.getWheelCamCorner(),
        });
      }
    } else if (this.playState === 'playing' && activeCam !== this.editorCamera) {
      this.cameraController?.update(dt, activeCam as THREE.PerspectiveCamera);
    } else if (this.playState !== 'playing') {
      this.cameraController?.update(dt);
    }

    this.interaction?.update();
    this.environmentSystem.update(this.playState === 'paused' ? 0 : dt, activeCam);
    this.pipeline.render();
  }

  private getActiveRenderCamera(): THREE.Camera {
    if (this.playState === 'playing' || this.playState === 'paused') {
      const gameCam = this.sceneManager.activeGameCamera;
      if (gameCam) return gameCam.camera;
    }
    return this.editorCamera!;
  }

  // ==================== Scene Actions ====================

  public loadShowcaseScene(): void {
    this.stop();
    buildDefaultShowcaseScene(this.sceneManager);
    this.history.clear();
    this.syncEnvironmentImmediate();
    this.syncCloudShadowsToTerrain();
    this.cameraController?.setPose([6.5, 2.8, 9.5], [0, 0.9, -2.0]);
    this.pipeline?.refreshShadingMode();
    EngineLogger.info('Scene', 'Loaded Golden Hour Showcase scene.');
  }

  public newEmptyScene(): void {
    this.stop();
    this.sceneManager.clear(true);

    const env = new WorldEnvironmentNode('World Environment', ATMOSPHERE_PRESETS['Golden Hour']);
    const sun = new LightNode('Sun Light', {
      lightType: 'directional',
      color: '#ffab60',
      intensity: 4.0,
      castShadow: true,
      isSunLight: true,
    });
    const ground = new MeshNode('Ground Plane', {
      primitiveType: 'plane',
      geometryParams: { planeWidth: 160, planeHeight: 160 },
      material: { color: '#2b2f38', roughness: 0.78, metalness: 0.05 },
      castShadow: false,
      receiveShadow: true,
    });
    const cube = new MeshNode('Starter Cube', {
      primitiveType: 'box',
      material: { color: '#c4cbd6', roughness: 0.35, metalness: 0.45 },
    });
    cube.setPosition(0, 0.5, 0);

    const cam = new CameraNode('Main Camera', { isActiveGameCamera: true });
    cam.setPosition(5, 2.4, 6);
    cam.object3D.lookAt(0, 0.5, 0);

    this.sceneManager.addNode(env, null, true);
    this.sceneManager.addNode(sun, null, true);
    this.sceneManager.addNode(ground, null, true);
    this.sceneManager.addNode(cube, null, true);
    this.sceneManager.addNode(cam, null, true);
    this.sceneManager.notifyHierarchyChanged();
    this.sceneManager.selectNode(cube.id);

    this.history.clear();
    this.syncEnvironmentImmediate();
    this.cameraController?.setPose([6, 3.2, 7.5], [0, 0.5, 0]);
    this.pipeline?.refreshShadingMode();
    EngineLogger.info('Scene', 'Created new empty scene.');
  }

  public saveSceneJSON(): void {
    Serializer.downloadSceneJSON(this.sceneManager, 'dinamika-scene.dinamika.json');
  }

  public async loadSceneFile(file: File): Promise<void> {
    try {
      const text = await file.text();
      const data = Serializer.parseJSON(text);
      this.stop();
      Serializer.loadIntoSceneManager(this.sceneManager, data);
      this.history.clear();
      this.syncEnvironmentImmediate();
      this.pipeline?.refreshShadingMode();
      EngineLogger.info('Serializer', `Loaded "${file.name}" (${data.roots.length} root nodes).`);
    } catch (err) {
      EngineLogger.error('Serializer', `Failed to load "${file.name}"`, err);
    }
  }

  public async importAssetFile(file: File): Promise<void> {
    const ext = file.name.split('.').pop()?.toLowerCase();
    if (ext === 'json') {
      await this.loadSceneFile(file);
      return;
    }
    if (ext !== 'glb' && ext !== 'gltf') {
      EngineLogger.warn('AssetLoader', `Unsupported file type: .${ext ?? 'unknown'}. Use .glb, .gltf, or .dinamika.json.`);
      return;
    }

    try {
      const node = await this.assetLoader.loadGLTFFromFile(file);
      // Place slightly in front of camera on ground
      if (this.editorCamera) {
        const fwd = new THREE.Vector3();
        this.editorCamera.getWorldDirection(fwd);
        const pos = this.editorCamera.position.clone().addScaledVector(fwd, 6.5);
        pos.y = 0;
        node.setPosition(pos.x, pos.y, pos.z);
      }
      this.executeAddNode(node, null);
      this.pipeline?.refreshShadingMode();
    } catch (err) {
      EngineLogger.error('AssetLoader', `Failed to import "${file.name}"`, err);
    }
  }

  public createNode(
    kind: 'group' | 'box' | 'sphere' | 'plane' | 'cylinder' | 'torus' | 'directional' | 'point' | 'spot' | 'camera' | 'terrain' | 'track',
    materialOverride?: Partial<PBRMaterialParams>,
    spawnAtOrigin = false,
  ): SceneNode {
    let node: SceneNode;
    switch (kind) {
      case 'group':
        node = new GroupNode('Group');
        break;
      case 'box':
        node = new MeshNode('Box', { primitiveType: 'box', material: materialOverride });
        break;
      case 'sphere':
        node = new MeshNode('Sphere', { primitiveType: 'sphere', material: materialOverride });
        break;
      case 'plane':
        node = new MeshNode('Plane', {
          primitiveType: 'plane',
          geometryParams: { planeWidth: 6, planeHeight: 6 },
          material: materialOverride,
        });
        break;
      case 'cylinder':
        node = new MeshNode('Cylinder', { primitiveType: 'cylinder', material: materialOverride });
        break;
      case 'torus':
        node = new MeshNode('Torus', { primitiveType: 'torus', material: materialOverride });
        break;
      case 'directional':
      case 'point':
      case 'spot':
        node = new LightNode(`${kind[0].toUpperCase() + kind.slice(1)} Light`, {
          lightType: kind as LightType,
        });
        break;
      case 'camera':
        node = new CameraNode('Camera');
        break;
      case 'terrain':
        node = new TerrainNode('Terrain');
        break;
      case 'track':
        node = new TrackNode(
          'Prototype Track',
          {},
          undefined,
          () => this.sceneManager.terrainNode?.params ?? { mode: 'circuit', size: 680, segments: 112, heightScale: 28, padRadius: 22, roughnessAsphalt: 0.68, roughnessGrass: 0.9, roughnessRock: 0.8 },
        );
        break;
    }

    if (!spawnAtOrigin && this.editorCamera && kind !== 'terrain' && kind !== 'plane' && kind !== 'track') {
      const fwd = new THREE.Vector3();
      this.editorCamera.getWorldDirection(fwd);
      const p = this.editorCamera.position.clone().addScaledVector(fwd, 7);
      p.y = Math.max(0.75, p.y);
      node.setPosition(Number(p.x.toFixed(2)), Number(p.y.toFixed(2)), Number(p.z.toFixed(2)));
    } else if (kind === 'box' || kind === 'sphere' || kind === 'cylinder' || kind === 'torus') {
      node.setPosition(0, 0.75, 0);
    }

    const parent = this.sceneManager.selectedNode;
    const validParent =
      parent && parent.type === 'group' ? parent : null;

    this.executeAddNode(node, validParent);
    this.pipeline?.refreshShadingMode();
    return node;
  }

  private executeAddNode(node: SceneNode, parent: SceneNode | null): void {
    this.history.execute(
      new LambdaCommand(
        `Add ${node.name}`,
        () => {
          this.sceneManager.addNode(node, parent);
          this.sceneManager.selectNode(node.id);
        },
        () => {
          this.sceneManager.removeNode(node.id);
        },
      ),
    );
  }

  public deleteNode(nodeId: string): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!node || node instanceof WorldEnvironmentNode) return;
    const parent = node.parent;

    this.history.execute(
      new LambdaCommand(
        `Delete ${node.name}`,
        () => {
          this.sceneManager.removeNode(node.id);
        },
        () => {
          this.sceneManager.addNode(node, parent);
          this.sceneManager.selectNode(node.id);
        },
      ),
    );
  }

  public duplicateNode(nodeId: string): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!node || node instanceof WorldEnvironmentNode || node instanceof TerrainNode) return;
    const serialized = node.serialize();
    serialized.name = `${node.name} Copy`;
    const copy = Serializer.deserializeNode(serialized, true);
    copy.setPosition(node.position.x + 1.2, node.position.y, node.position.z);
    this.executeAddNode(copy, node.parent);
    this.pipeline?.refreshShadingMode();
  }

  public renameNode(nodeId: string, newName: string): void {
    const node = this.sceneManager.getNodeById(nodeId);
    const trimmed = newName.trim();
    if (!node || !trimmed || node.name === trimmed) return;
    const oldName = node.name;
    this.history.execute(
      new LambdaCommand(
        `Rename ${oldName}`,
        () => {
          node.setName(trimmed);
          this.sceneManager.notifyHierarchyChanged();
          this.sceneManager.notifyNodeChanged(node);
        },
        () => {
          node.setName(oldName);
          this.sceneManager.notifyHierarchyChanged();
          this.sceneManager.notifyNodeChanged(node);
        },
      ),
    );
  }

  public toggleNodeVisibility(nodeId: string): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!node) return;
    node.visible = !node.visible;
    this.sceneManager.notifyHierarchyChanged();
    this.sceneManager.notifyNodeChanged(node);
  }

  public reparentNode(nodeId: string, newParentId: string | null): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!node || node instanceof WorldEnvironmentNode) return;
    const oldParentId = node.parent?.id ?? null;
    if (oldParentId === newParentId) return;

    this.history.execute(
      new LambdaCommand(
        `Reparent ${node.name}`,
        () => {
          this.sceneManager.reparentNode(nodeId, newParentId, true);
        },
        () => {
          this.sceneManager.reparentNode(nodeId, oldParentId, true);
        },
      ),
    );
  }

  public updateNodeTransform(
    nodeId: string,
    field: 'position' | 'rotationDeg' | 'scale',
    values: [number, number, number],
    recordHistory = false,
  ): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!node) return;
    const before = node.getTransformSnapshot();

    const applyValues = () => {
      if (field === 'position') node.setPosition(values[0], values[1], values[2]);
      else if (field === 'rotationDeg') node.setRotationDegrees(values[0], values[1], values[2]);
      else node.setScale(values[0], values[1], values[2]);
      this.sceneManager.notifyNodeChanged(node);
    };

    applyValues();
    if (recordHistory) {
      const after = node.getTransformSnapshot();
      this.history.pushAlreadyExecuted(
        new LambdaCommand(
          `Edit ${node.name} ${field}`,
          () => {
            node.applyTransformSnapshot(after);
            this.sceneManager.notifyNodeChanged(node);
          },
          () => {
            node.applyTransformSnapshot(before);
            this.sceneManager.notifyNodeChanged(node);
          },
        ),
      );
    }
  }

  public resetNodeTransform(nodeId: string): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!node) return;
    const before = node.getTransformSnapshot();
    const after = {
      position: [0, 0, 0] as [number, number, number],
      rotation: [0, 0, 0] as [number, number, number],
      scale: [1, 1, 1] as [number, number, number],
    };
    this.history.execute(
      new LambdaCommand(
        `Reset Transform ${node.name}`,
        () => {
          node.applyTransformSnapshot(after);
          this.sceneManager.notifyNodeChanged(node);
        },
        () => {
          node.applyTransformSnapshot(before);
          this.sceneManager.notifyNodeChanged(node);
        },
      ),
    );
  }

  public updateTrack(nodeId: string, patch: Partial<TrackParams>, rebuild = true): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!(node instanceof TrackNode)) return;

    const geometryAffecting =
      (patch.trackWidth !== undefined && patch.trackWidth !== node.params.trackWidth) ||
      (patch.bankingScale !== undefined && patch.bankingScale !== node.params.bankingScale);

    node.updateParams(patch, rebuild);
    if (rebuild && geometryAffecting) {
      this.sceneManager.terrainNode?.rebuildGeometry();
    }
    if (rebuild) {
      this.pipeline?.refreshShadingMode();
      this.scheduleAutosave();
    }
    this.emit('nodeChanged', node);
  }

  public regenerateTrack(nodeId: string): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!(node instanceof TrackNode)) return;
    node.regenerate();
    this.sceneManager.terrainNode?.rebuildGeometry();
    this.pipeline?.refreshShadingMode();
    this.scheduleAutosave();
    this.emit('nodeChanged', node);
    EngineLogger.info('Track', `Regenerated "${node.name}" (seed: ${node.params.seed}).`);
  }

  public updateMeshMaterial(
    nodeId: string,
    patch: Partial<PBRMaterialParams>,
    options: { commit?: boolean; beforeSnapshot?: PBRMaterialParams } = {},
  ): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!(node instanceof MeshNode)) return;
    const { commit = true, beforeSnapshot } = options;

    node.updateMaterial(patch);
    this.emit('nodeChanged', node);

    if (commit) {
      if (beforeSnapshot) {
        const afterSnapshot = { ...node.materialParams };
        if (JSON.stringify(beforeSnapshot) !== JSON.stringify(afterSnapshot)) {
          this.history.pushAlreadyExecuted(
            new LambdaCommand(
              `Edit ${node.name} material`,
              () => {
                node.updateMaterial(afterSnapshot);
                this.emit('nodeChanged', node);
              },
              () => {
                node.updateMaterial(beforeSnapshot);
                this.emit('nodeChanged', node);
              },
            ),
          );
          return;
        }
      }
      this.scheduleAutosave();
    }
  }

  public applyAtmospherePreset(preset: AtmospherePresetName): void {
    const envNode = this.sceneManager.environmentNode;
    if (!envNode) return;
    const before = { ...envNode.params };
    envNode.applyPreset(preset);
    const after = { ...envNode.params };

    const applyState = (state: WorldEnvironmentParams) => {
      envNode.params = { ...state };
      this.environmentSystem?.apply(envNode.params, this.sceneManager.sunLightNode, 'immediate');
      this.emit('environmentChanged', { ...envNode.params });
      this.emit('nodeChanged', envNode);
    };

    this.history.execute(
      new LambdaCommand(
        `Preset: ${preset}`,
        () => applyState(after),
        () => applyState(before),
      ),
    );
    EngineLogger.info('Atmosphere', `Applied preset: ${preset}`);
  }

  public updateEnvironment(
    patch: Partial<WorldEnvironmentParams>,
    options: { commit?: boolean; beforeSnapshot?: WorldEnvironmentParams } = {},
  ): void {
    const envNode = this.sceneManager.environmentNode;
    if (!envNode) return;
    const { commit = true, beforeSnapshot } = options;

    envNode.updateParams(patch);
    // Defer PMREM IBL entirely during live slider drags; schedule debounced bake on release
    this.environmentSystem?.apply(
      envNode.params,
      this.sceneManager.sunLightNode,
      commit ? 'debounced' : 'defer',
    );
    this.emit('environmentChanged', { ...envNode.params });

    if (commit) {
      if (beforeSnapshot) {
        const afterSnapshot = { ...envNode.params };
        if (JSON.stringify(beforeSnapshot) !== JSON.stringify(afterSnapshot)) {
          const applyState = (state: WorldEnvironmentParams) => {
            envNode.params = { ...state };
            this.environmentSystem?.apply(envNode.params, this.sceneManager.sunLightNode, 'debounced');
            this.emit('environmentChanged', { ...envNode.params });
          };
          this.history.pushAlreadyExecuted(
            new LambdaCommand(
              'Edit World Environment',
              () => applyState(afterSnapshot),
              () => applyState(beforeSnapshot),
            ),
          );
          return;
        }
      }
      this.scheduleAutosave();
    }
  }

  public recordPropertyUndo(label: string, applyBefore: () => void, applyAfter: () => void): void {
    this.history.pushAlreadyExecuted(
      new LambdaCommand(label, applyAfter, applyBefore),
    );
  }

  public syncEnvironmentImmediate(): void {
    const envNode = this.sceneManager.environmentNode;
    if (!envNode) return;
    this.environmentSystem?.apply(envNode.params, this.sceneManager.sunLightNode, 'immediate');
    this.emit('environmentChanged', { ...envNode.params });
  }

  private syncCloudShadowsToTerrain(): void {
    const terrain = this.sceneManager.terrainNode;
    const clouds = this.environmentSystem?.clouds;
    if (!terrain || !clouds) return;
    terrain.attachCloudShadowFactory((worldPos) => clouds.createCloudShadowNode(worldPos));
  }

  private buildObstacleQuery(): ObstacleQueryFn {
    interface CachedOBB {
      invMat: THREE.Matrix4;
      worldMat: THREE.Matrix4;
      centerLocal: THREE.Vector3;
      halfExtents: THREE.Vector3;
    }

    const boxes: CachedOBB[] = [];
    for (const node of this.sceneManager.getAllNodes()) {
      if (!(node instanceof MeshNode) || !node.visible) continue;
      // Skip flat ground planes from being treated as vertical crash walls
      if (node.primitiveType === 'plane') continue;
      node.object3D.updateMatrixWorld(true);
      node.object3D.traverse((child) => {
        if (!(child as THREE.Mesh).isMesh) return;
        const mesh = child as THREE.Mesh;
        if (!mesh.geometry || mesh.userData?.isEditorHelper) return;
        mesh.geometry.computeBoundingBox();
        const bb = mesh.geometry.boundingBox;
        if (!bb) return;

        const size = new THREE.Vector3();
        const centerLocal = new THREE.Vector3();
        bb.getSize(size);
        bb.getCenter(centerLocal);
        const halfExtents = size.multiplyScalar(0.5);
        // Skip tiny/degenerate meshes
        if (halfExtents.x < 0.05 && halfExtents.y < 0.05 && halfExtents.z < 0.05) return;

        boxes.push({
          invMat: mesh.matrixWorld.clone().invert(),
          worldMat: mesh.matrixWorld.clone(),
          centerLocal,
          halfExtents,
        });
      });
    }

    const tmpLocal = new THREE.Vector3();
    const tmpNormalLocal = new THREE.Vector3();
    const tmpNormalWorld = new THREE.Vector3();

    return (worldPoint: PhysVec3) => {
      let bestPen = 0;
      let bestNx = 0;
      let bestNy = 0;
      let bestNz = 0;

      for (let i = 0; i < boxes.length; i++) {
        const b = boxes[i];
        tmpLocal.set(worldPoint.x, worldPoint.y, worldPoint.z).applyMatrix4(b.invMat);
        const dx = tmpLocal.x - b.centerLocal.x;
        const dy = tmpLocal.y - b.centerLocal.y;
        const dz = tmpLocal.z - b.centerLocal.z;

        const px = b.halfExtents.x - Math.abs(dx);
        if (px <= 0) continue;
        const py = b.halfExtents.y - Math.abs(dy);
        if (py <= 0) continue;
        const pz = b.halfExtents.z - Math.abs(dz);
        if (pz <= 0) continue;

        let pen = px;
        tmpNormalLocal.set(dx >= 0 ? 1 : -1, 0, 0);
        if (py < pen) {
          pen = py;
          tmpNormalLocal.set(0, dy >= 0 ? 1 : -1, 0);
        }
        if (pz < pen) {
          pen = pz;
          tmpNormalLocal.set(0, 0, dz >= 0 ? 1 : -1);
        }

        if (pen > bestPen) {
          tmpNormalWorld.copy(tmpNormalLocal).transformDirection(b.worldMat).normalize();
          bestPen = pen;
          bestNx = tmpNormalWorld.x;
          bestNy = tmpNormalWorld.y;
          bestNz = tmpNormalWorld.z;
        }
      }

      if (bestPen <= 0) return null;
      return {
        penetration: bestPen,
        normalWorld: new PhysVec3(bestNx, bestNy, bestNz),
      };
    };
  }

  public selectEnvironmentNode(): void {
    const envNode = this.sceneManager.environmentNode;
    if (envNode) {
      this.sceneManager.selectNode(envNode.id);
    }
  }

  public focusSelectedNode(): void {
    const node = this.sceneManager.selectedNode;
    if (!node || !this.cameraController || node instanceof WorldEnvironmentNode) return;
    this.cameraController.focusObject(node.object3D);
  }

  // ==================== Viewport & Tool Actions ====================

  public setTransformMode(mode: TransformMode): void {
    if (!this.interaction) return;
    this.interaction.setMode(mode);
    this.emit('transformStateChanged', {
      mode: this.interaction.getMode(),
      space: this.interaction.getSpace(),
      snap: this.interaction.isSnapEnabled(),
    });
  }

  public toggleTransformSpace(): void {
    if (!this.interaction) return;
    const next: TransformSpace = this.interaction.getSpace() === 'world' ? 'local' : 'world';
    this.interaction.setSpace(next);
    this.emit('transformStateChanged', {
      mode: this.interaction.getMode(),
      space: next,
      snap: this.interaction.isSnapEnabled(),
    });
  }

  public toggleSnap(): void {
    if (!this.interaction) return;
    const next = !this.interaction.isSnapEnabled();
    this.interaction.setSnapEnabled(next);
    this.emit('transformStateChanged', {
      mode: this.interaction.getMode(),
      space: this.interaction.getSpace(),
      snap: next,
    });
  }

  public setGridVisible(visible: boolean): void {
    this.interaction?.setGridVisible(visible);
    this.emit('gridVisibleChanged', visible);
  }

  public setShadingMode(mode: ShadingMode): void {
    this.pipeline?.setShadingMode(mode);
    this.emit('shadingModeChanged', mode);
  }

  public getFlySpeed(): number {
    return this.cameraController?.speed ?? 14;
  }

  public getIsFlying(): boolean {
    return this.cameraController?.isFlying ?? false;
  }

  // ==================== Play-in-Editor (PIE) ====================

  public updateVehicleParams(
    nodeId: string,
    patch: Partial<VehiclePhysicsParams>,
    options: { commit?: boolean } = {},
  ): void {
    const node = this.sceneManager.getNodeById(nodeId);
    if (!(node instanceof VehicleNode)) return;
    node.updateParams(patch);
    this.emit('nodeChanged', node);
    if (options.commit) {
      this.scheduleAutosave();
    }
  }

  public resetVehicleFactory(nodeId?: string): void {
    const node = nodeId
      ? this.sceneManager.getNodeById(nodeId)
      : this.sceneManager.activeVehicle;
    if (!(node instanceof VehicleNode)) return;
    node.resetToFactoryBMWM4GT3();
    this.emit('nodeChanged', node);
    this.scheduleAutosave();
    EngineLogger.info('Vehicle', `Restored BMW M4 GT3 factory setup on "${node.name}".`);
  }

  public resetVehicle(nodeId?: string): void {
    const node = nodeId
      ? this.sceneManager.getNodeById(nodeId)
      : this.sceneManager.activeVehicle;
    if (!(node instanceof VehicleNode)) return;
    node.resetPhysicsAndDamage();
    this.emit('nodeChanged', node);
    EngineLogger.info('Vehicle', `Reset "${node.name}" to spawn & cleared deformation.`);
  }

  public cycleVehicleCamera(): void {
    const order: VehicleCameraMode[] = ['chase', 'cockpit', 'wheel', 'hood', 'free'];
    const nextIdx = (order.indexOf(this.vehicleCameraMode) + 1) % order.length;
    this.vehicleCameraMode = order[nextIdx];
    this.resetCameraLook();
    this.cameraController?.setEnabled(this.playState !== 'playing' || this.vehicleCameraMode === 'free');
    EngineLogger.info(
      'Camera',
      `Vehicle camera: ${this.vehicleCameraMode.toUpperCase()}${this.vehicleCameraMode === 'wheel' ? ` (${this.getWheelCamCorner()})` : ''}`,
    );
    const v = this.sceneManager.activeVehicle;
    if (v && this.playState === 'playing') {
      this.emit('vehicleTelemetry', {
        ...v.telemetry,
        cameraMode: this.vehicleCameraMode,
        wheelCamCorner: this.getWheelCamCorner(),
      });
    }
  }

  public play(): void {
    if (this.playState === 'playing') return;

    const vehicle = this.sceneManager.activeVehicle;
    if (this.playState === 'stopped') {
      // Snapshot ALL scene node transforms & game camera so every editor edit persists into Play
      // and restores cleanly on Stop (without discarding user moves, rotations, or added obstacles).
      this.pieNodeSnapshots.clear();
      for (const n of this.sceneManager.getAllNodes()) {
        this.pieNodeSnapshots.set(n.id, n.getTransformSnapshot());
      }
      const gameCamSnap = this.sceneManager.activeGameCamera;
      this.pieCamSnapshot = gameCamSnap
        ? { fov: gameCamSnap.camera.fov, near: gameCamSnap.camera.near }
        : null;

      // Sync environment immediately so shadows, clouds, fog & motion blur match editor 1:1
      this.syncEnvironmentImmediate();

      if (vehicle) {
        vehicle.setObstacleQuery(this.buildObstacleQuery());
        vehicle.syncSpawnFromTransform();
        this.vehicleCameraMode = 'chase';
        this.pedalThrottle = 0;
        this.pedalBrake = 0;
        this.resetCameraLook();
        this.cameraController?.setEnabled(false);
      } else {
        this.pieSnapshot = Serializer.serializeScene(this.sceneManager, 'PIE_Snapshot');
      }

      this.interaction?.setEnabled(false);
      this.sceneManager.setEditorHelpersVisible(false);

      const gameCam = this.sceneManager.activeGameCamera;
      if (gameCam && this.editorCamera) {
        gameCam.setAspect(this.editorCamera.aspect);
        this.pipeline?.setCamera(gameCam.camera);
        EngineLogger.info('PIE', `Started Play-in-Editor using "${gameCam.name}". WASD/Arrows to drive, C = camera, R = reset.`);
      } else {
        EngineLogger.info('PIE', 'Started Play-in-Editor.');
      }
    } else {
      EngineLogger.info('PIE', 'Resumed Play-in-Editor.');
    }

    this.playState = 'playing';
    this.emit('playStateChanged', this.playState);
    if (vehicle) {
      this.emit('vehicleTelemetry', {
        ...vehicle.telemetry,
        cameraMode: this.vehicleCameraMode,
        wheelCamCorner: this.getWheelCamCorner(),
      });
    }
  }

  public pause(): void {
    if (this.playState !== 'playing') return;
    this.playState = 'paused';
    EngineLogger.info('PIE', 'Paused Play-in-Editor.');
    this.emit('playStateChanged', this.playState);
  }

  public stop(): void {
    if (this.playState === 'stopped') return;
    this.playState = 'stopped';
    this.driveKeys.clear();
    this.pedalThrottle = 0;
    this.pedalBrake = 0;
    this.resetCameraLook();

    const gameCam = this.sceneManager.activeGameCamera;
    if (gameCam && this.pieCamSnapshot) {
      gameCam.camera.fov = this.pieCamSnapshot.fov;
      gameCam.camera.near = this.pieCamSnapshot.near;
      gameCam.camera.up.set(0, 1, 0);
      gameCam.camera.updateProjectionMatrix();
      this.pieCamSnapshot = null;
    }

    if (this.editorCamera) {
      this.pipeline?.setCamera(this.editorCamera);
    }

    const vehicle = this.sceneManager.activeVehicle;
    if (vehicle) {
      vehicle.setObstacleQuery(null);
    }

    if (this.pieNodeSnapshots.size > 0 && !this.pieSnapshot) {
      for (const n of this.sceneManager.getAllNodes()) {
        const snap = this.pieNodeSnapshots.get(n.id);
        if (snap) {
          n.applyTransformSnapshot(snap);
        }
      }
      this.pieNodeSnapshots.clear();
      if (vehicle) {
        vehicle.syncSpawnFromTransform();
        vehicle.resetPhysicsAndDamage();
      }
    } else if (this.pieSnapshot) {
      Serializer.loadIntoSceneManager(this.sceneManager, this.pieSnapshot);
      this.pieSnapshot = null;
      this.syncEnvironmentImmediate();
      this.syncCloudShadowsToTerrain();
      this.pipeline?.refreshShadingMode();
    }

    this.cameraController?.setEnabled(true);
    this.sceneManager.setEditorHelpersVisible(true);
    this.interaction?.setEnabled(true);
    this.physicsAccumulator = 0;

    this.emit('vehicleTelemetry', null);
    EngineLogger.info('PIE', 'Stopped Play-in-Editor. Scene state restored.');
    this.emit('playStateChanged', this.playState);
  }

  private scheduleAutosave(): void {
    if (this.playState !== 'stopped') return;
    if (this.autosaveTimer !== null) {
      window.clearTimeout(this.autosaveTimer);
    }
    this.autosaveTimer = window.setTimeout(() => {
      this.autosaveTimer = null;
      Serializer.saveToLocalStorage(this.sceneManager);
    }, 1500);
  }

  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.autosaveTimer !== null) {
      window.clearTimeout(this.autosaveTimer);
      this.autosaveTimer = null;
    }

    window.removeEventListener('keydown', this.onDriveKeyDown);
    window.removeEventListener('keyup', this.onDriveKeyUp);
    window.removeEventListener('blur', this.onDriveBlur);
    window.removeEventListener('pointermove', this.onPlayPointerMove);
    window.removeEventListener('pointerup', this.onPlayPointerUp);
    const el = this.renderer?.domElement;
    if (el) {
      el.removeEventListener('pointerdown', this.onPlayPointerDown);
      el.removeEventListener('dblclick', this.onPlayDoubleClick);
      el.removeEventListener('wheel', this.onPlayWheel);
      el.removeEventListener('contextmenu', this.onPlayContextMenu);
    }

    this.interaction?.dispose();
    this.cameraController?.dispose();
    this.environmentSystem?.dispose();
    this.pipeline?.dispose();
    this.sceneManager.clear(true);
    this.renderer?.dispose();
    this.clear();

    if (this.container) {
      this.container.innerHTML = '';
    }
  }
}
