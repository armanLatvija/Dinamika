import React, { useRef } from 'react';
import {
  Camera,
  Car,
  Cloud,
  Compass,
  Contrast,
  Flag,
  Gauge,
  Globe,
  Layers,
  Lightbulb,
  Mountain,
  Move3D,
  Palette,
  RefreshCw,
  RotateCcw,
  Settings2,
  Sliders,
  Sparkles,
  Sun,
  Volume2,
  Wind,
  Zap,
} from 'lucide-react';
import {
  AtmospherePresetName,
  CameraNode,
  CameraParams,
  CloudQuality,
  Engine,
  LightNode,
  LightParams,
  MATERIAL_PRESETS,
  MeshNode,
  PBRMaterialParams,
  SceneNode,
  ShadowMapSize,
  ShadowTypeMode,
  SmokeQuality,
  TerrainNode,
  TerrainParams,
  ToneMappingMode,
  TrackNode,
  VehicleNode,
  WorldEnvironmentNode,
  WorldEnvironmentParams,
} from '@/engine';
import { CollapsibleSection } from './ui/CollapsibleSection';
import { ScrubInput } from './ui/ScrubInput';
import { SliderField } from './ui/SliderField';

interface InspectorPanelProps {
  engineRef: React.RefObject<Engine | null>;
  selectedNode: SceneNode | null;
  selectedVersion: number;
  environment: WorldEnvironmentParams | null;
}

const PRESETS: AtmospherePresetName[] = [
  'Golden Hour',
  'Alpine Noon',
  'Clear Noon',
  'Rally Storm',
  'Baltic Overcast',
  'Dawn Mist',
  'Twilight',
];

const CLOUD_QUALITIES: CloudQuality[] = ['low', 'medium', 'high'];
const SMOKE_QUALITIES: SmokeQuality[] = ['low', 'medium', 'high', 'ultra'];
const SHADOW_MAP_SIZES: ShadowMapSize[] = [512, 1024, 2048, 4096];

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  engineRef,
  selectedNode,
  selectedVersion,
  environment,
}) => {
  // Force reading live values whenever selectedVersion ticks
  void selectedVersion;

  // Snapshots captured on slider/color drag start for single-step Undo/Redo commits on release
  const envBeforeRef = useRef<WorldEnvironmentParams | null>(null);
  const matBeforeRef = useRef<PBRMaterialParams | null>(null);
  const lightBeforeRef = useRef<LightParams | null>(null);
  const cameraBeforeRef = useRef<CameraParams | null>(null);
  const terrainBeforeRef = useRef<TerrainParams | null>(null);

  const renderVec3Row = (
    label: string,
    values: [number, number, number],
    step: number,
    onChange: (next: [number, number, number], commit: boolean) => void,
  ) => (
    <div className="grid grid-cols-[54px_1fr_1fr_1fr] items-center gap-1">
      <span className="text-[10.5px] text-[#9aa3b2] truncate">{label}</span>
      <ScrubInput
        label="X"
        axisColor="#f43f5e"
        value={values[0]}
        step={step}
        onChange={(v) => onChange([v, values[1], values[2]], false)}
        onCommit={(v) => onChange([v, values[1], values[2]], true)}
      />
      <ScrubInput
        label="Y"
        axisColor="#22c55e"
        value={values[1]}
        step={step}
        onChange={(v) => onChange([values[0], v, values[2]], false)}
        onCommit={(v) => onChange([values[0], v, values[2]], true)}
      />
      <ScrubInput
        label="Z"
        axisColor="#3b82f6"
        value={values[2]}
        step={step}
        onChange={(v) => onChange([values[0], values[1], v], false)}
        onCommit={(v) => onChange([values[0], values[1], v], true)}
      />
    </div>
  );

  const renderEnvironmentControls = (env: WorldEnvironmentParams) => {
    const startEnvDrag = () => {
      const node = engineRef.current?.sceneManager.environmentNode;
      envBeforeRef.current = node ? { ...node.params } : { ...env };
    };

    const previewEnv = (patch: Partial<WorldEnvironmentParams>) => {
      engineRef.current?.updateEnvironment(patch, { commit: false });
    };

    const commitEnv = (patch: Partial<WorldEnvironmentParams>) => {
      const before = envBeforeRef.current ?? undefined;
      envBeforeRef.current = null;
      engineRef.current?.updateEnvironment(patch, { commit: true, beforeSnapshot: before });
    };

    const applyDiscreteEnv = (patch: Partial<WorldEnvironmentParams>) => {
      engineRef.current?.updateEnvironment(patch, {
        commit: true,
        beforeSnapshot: { ...env },
      });
    };

  return (
      <>
        <CollapsibleSection title="Atmosphere Presets" icon={<Sparkles className="w-3 h-3" />}>
          <div className="grid grid-cols-2 gap-1">
            {PRESETS.map((p) => {
              const active = env.preset === p;
            return (
                <button
                  key={p}
                  onClick={() => engineRef.current?.applyAtmospherePreset(p)}
                  className={`h-6 px-2 rounded-[3px] text-[10.5px] font-medium border transition-colors ${
                    active
                      ? 'bg-amber-500/20 border-amber-400/70 text-amber-200'
                      : 'bg-[#0e1117] border-[#252b37] text-[#b4bcc9] hover:border-[#3c4658] hover:text-white'
                  }`}
                >
                  {p}
                </button>
              );
            })}
          </div>
        </CollapsibleSection>

        <CollapsibleSection title="Sky & Sun Scattering" icon={<Sun className="w-3 h-3" />}>
          <SliderField
            label="Time of Day (Elev)"
            value={env.sunElevation}
            min={-8}
            max={82}
            step={0.25}
            precision={1}
            suffix="°"
            onDragStart={startEnvDrag}
            onChange={(sunElevation) => previewEnv({ sunElevation })}
            onCommit={(sunElevation) => commitEnv({ sunElevation })}
          />
          <SliderField
            label="Sun Azimuth"
            value={env.sunAzimuth}
            min={0}
            max={360}
            step={0.5}
            precision={0}
            suffix="°"
            onDragStart={startEnvDrag}
            onChange={(sunAzimuth) => previewEnv({ sunAzimuth })}
            onCommit={(sunAzimuth) => commitEnv({ sunAzimuth })}
          />
          <SliderField
            label="Turbidity"
            value={env.turbidity}
            min={1}
            max={12}
            step={0.1}
            precision={1}
            onDragStart={startEnvDrag}
            onChange={(turbidity) => previewEnv({ turbidity })}
            onCommit={(turbidity) => commitEnv({ turbidity })}
          />
          <SliderField
            label="Rayleigh"
            value={env.rayleigh}
            min={0.1}
            max={4}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(rayleigh) => previewEnv({ rayleigh })}
            onCommit={(rayleigh) => commitEnv({ rayleigh })}
          />
          <SliderField
            label="Mie Coefficient"
            value={env.mieCoefficient}
            min={0.0005}
            max={0.035}
            step={0.0005}
            precision={4}
            onDragStart={startEnvDrag}
            onChange={(mieCoefficient) => previewEnv({ mieCoefficient })}
            onCommit={(mieCoefficient) => commitEnv({ mieCoefficient })}
          />
          <SliderField
            label="Mie Directional G"
            value={env.mieDirectionalG}
            min={0.5}
            max={0.96}
            step={0.01}
            onDragStart={startEnvDrag}
            onChange={(mieDirectionalG) => previewEnv({ mieDirectionalG })}
            onCommit={(mieDirectionalG) => commitEnv({ mieDirectionalG })}
          />
          <SliderField
            label="Sun Intensity"
            value={env.sunIntensityScale}
            min={0.2}
            max={2.4}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(sunIntensityScale) => previewEnv({ sunIntensityScale })}
            onCommit={(sunIntensityScale) => commitEnv({ sunIntensityScale })}
          />
          <SliderField
            label="Sky IBL Intensity"
            value={env.iblIntensity}
            min={0.1}
            max={2.4}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(iblIntensity) => previewEnv({ iblIntensity })}
            onCommit={(iblIntensity) => commitEnv({ iblIntensity })}
          />
        </CollapsibleSection>

        <CollapsibleSection
          title="Shadows (Sun & Renderer)"
          icon={<Contrast className="w-3 h-3" />}
          rightSlot={
            <input
              type="checkbox"
              checked={env.shadowsEnabled}
              onChange={(e) => applyDiscreteEnv({ shadowsEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          }
        >
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10.5px] text-[#9aa3b2]">Map Resolution</span>
            <div className="flex gap-0.5 bg-[#0e1117] p-0.5 rounded-[3px] border border-[#252b37]">
              {SHADOW_MAP_SIZES.map((sz) => (
                <button
                  key={sz}
                  onClick={() => applyDiscreteEnv({ shadowMapSize: sz })}
                  className={`px-1.5 py-0.5 rounded-[2px] text-[9.5px] font-mono-num font-semibold transition-colors ${
                    env.shadowMapSize === sz
                      ? 'bg-amber-500 text-[#0c0e12]'
                      : 'text-[#8e98aa] hover:text-white'
                  }`}
                >
                  {sz}
                </button>
              ))}
            </div>
          </div>
          <div className="flex items-center justify-between py-0.5">
            <span className="text-[11px] text-[#a6afc0]">Filter Type</span>
            <select
              value={env.shadowType}
              onChange={(e) => applyDiscreteEnv({ shadowType: e.target.value as ShadowTypeMode })}
              className="h-6 px-1.5 rounded-[3px] bg-[#0e1117] border border-[#252b37] text-[10.5px] text-[#e4e7ec] outline-none"
            >
              <option value="PCFSoft">PCF Soft</option>
              <option value="PCF">PCF</option>
              <option value="Basic">Basic (Hard)</option>
              <option value="VSM">VSM</option>
            </select>
          </div>
          <SliderField
            label="Shadow Distance"
            value={env.shadowDistance}
            min={15}
            max={120}
            step={1}
            precision={0}
            suffix="m"
            onDragStart={startEnvDrag}
            onChange={(shadowDistance) => previewEnv({ shadowDistance })}
            onCommit={(shadowDistance) => commitEnv({ shadowDistance })}
          />
          <SliderField
            label="Shadow Intensity"
            value={env.shadowIntensity}
            min={0}
            max={1}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(shadowIntensity) => previewEnv({ shadowIntensity })}
            onCommit={(shadowIntensity) => commitEnv({ shadowIntensity })}
          />
          <SliderField
            label="Blur Radius"
            value={env.shadowRadius}
            min={0}
            max={6}
            step={0.1}
            precision={1}
            onDragStart={startEnvDrag}
            onChange={(shadowRadius) => previewEnv({ shadowRadius })}
            onCommit={(shadowRadius) => commitEnv({ shadowRadius })}
          />
          <SliderField
            label="Depth Bias"
            value={env.shadowBias}
            min={-0.003}
            max={0.001}
            step={0.0001}
            precision={4}
            onDragStart={startEnvDrag}
            onChange={(shadowBias) => previewEnv({ shadowBias })}
            onCommit={(shadowBias) => commitEnv({ shadowBias })}
          />
          <SliderField
            label="Normal Bias"
            value={env.shadowNormalBias}
            min={0}
            max={0.15}
            step={0.002}
            precision={3}
            onDragStart={startEnvDrag}
            onChange={(shadowNormalBias) => previewEnv({ shadowNormalBias })}
            onCommit={(shadowNormalBias) => commitEnv({ shadowNormalBias })}
          />
          <div className="flex items-center justify-between pt-1.5 border-t border-[#222834]">
            <span className="text-[10.5px] text-[#9aa3b2]">WebGPU GTAO</span>
            <input
              type="checkbox"
              checked={env.gtaoEnabled}
              onChange={(e) => applyDiscreteEnv({ gtaoEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          </div>
          <SliderField
            label="GTAO Intensity"
            value={env.gtaoIntensity}
            min={0.1}
            max={2.2}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(gtaoIntensity) => previewEnv({ gtaoIntensity })}
            onCommit={(gtaoIntensity) => commitEnv({ gtaoIntensity })}
          />
          <SliderField
            label="GTAO Radius"
            value={env.gtaoRadius}
            min={0.2}
            max={2.2}
            step={0.05}
            suffix="m"
            onDragStart={startEnvDrag}
            onChange={(gtaoRadius) => previewEnv({ gtaoRadius })}
            onCommit={(gtaoRadius) => commitEnv({ gtaoRadius })}
          />
          <SliderField
            label="Under-Car Contact AO"
            value={env.contactShadowStrength}
            min={0}
            max={1}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(contactShadowStrength) => previewEnv({ contactShadowStrength })}
            onCommit={(contactShadowStrength) => commitEnv({ contactShadowStrength })}
          />
        </CollapsibleSection>

        <CollapsibleSection
          title="Volumetric Clouds (TSL)"
          icon={<Cloud className="w-3 h-3" />}
          rightSlot={
            <input
              type="checkbox"
              checked={env.cloudsEnabled}
              onChange={(e) => applyDiscreteEnv({ cloudsEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          }
        >
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10.5px] text-[#9aa3b2]">Raymarch Quality</span>
            <div className="flex gap-0.5 bg-[#0e1117] p-0.5 rounded-[3px] border border-[#252b37]">
              {CLOUD_QUALITIES.map((q) => (
                <button
                  key={q}
                  onClick={() => applyDiscreteEnv({ cloudQuality: q })}
                  className={`px-2 py-0.5 rounded-[2px] text-[9.5px] uppercase font-semibold transition-colors ${
                    env.cloudQuality === q
                      ? 'bg-amber-500 text-[#0c0e12]'
                      : 'text-[#8e98aa] hover:text-white'
                  }`}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
          <SliderField
            label="Coverage"
            value={env.cloudCoverage}
            min={0.05}
            max={0.95}
            step={0.01}
            onDragStart={startEnvDrag}
            onChange={(cloudCoverage) => previewEnv({ cloudCoverage })}
            onCommit={(cloudCoverage) => commitEnv({ cloudCoverage })}
          />
          <SliderField
            label="Density"
            value={env.cloudDensity}
            min={0.15}
            max={2.5}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(cloudDensity) => previewEnv({ cloudDensity })}
            onCommit={(cloudDensity) => commitEnv({ cloudDensity })}
          />
          <SliderField
            label="Base Altitude"
            value={env.cloudBaseAltitude}
            min={800}
            max={4000}
            step={50}
            precision={0}
            suffix="m"
            onDragStart={startEnvDrag}
            onChange={(cloudBaseAltitude) => previewEnv({ cloudBaseAltitude })}
            onCommit={(cloudBaseAltitude) => commitEnv({ cloudBaseAltitude })}
          />
          <SliderField
            label="Cloud Thickness"
            value={env.cloudThickness}
            min={500}
            max={3400}
            step={50}
            precision={0}
            suffix="m"
            onDragStart={startEnvDrag}
            onChange={(cloudThickness) => previewEnv({ cloudThickness })}
            onCommit={(cloudThickness) => commitEnv({ cloudThickness })}
          />
          <SliderField
            label="Wind Speed"
            value={env.cloudWindSpeed}
            min={0}
            max={3.5}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(cloudWindSpeed) => previewEnv({ cloudWindSpeed })}
            onCommit={(cloudWindSpeed) => commitEnv({ cloudWindSpeed })}
          />
          <SliderField
            label="Detail Erosion"
            value={env.cloudDetailErosion}
            min={0}
            max={1}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(cloudDetailErosion) => previewEnv({ cloudDetailErosion })}
            onCommit={(cloudDetailErosion) => commitEnv({ cloudDetailErosion })}
          />
          <SliderField
            label="Sharpness"
            value={env.cloudSharpness}
            min={0}
            max={1}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(cloudSharpness) => previewEnv({ cloudSharpness })}
            onCommit={(cloudSharpness) => commitEnv({ cloudSharpness })}
          />
          <div className="flex items-center justify-between pt-1 border-t border-[#222834]">
            <span className="text-[10.5px] text-[#9aa3b2]">Cast Cloud Shadows</span>
            <input
              type="checkbox"
              checked={env.cloudShadowsEnabled}
              onChange={(e) => applyDiscreteEnv({ cloudShadowsEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          </div>
          <SliderField
            label="Shadow Strength"
            value={env.cloudShadowStrength}
            min={0}
            max={1}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(cloudShadowStrength) => previewEnv({ cloudShadowStrength })}
            onCommit={(cloudShadowStrength) => commitEnv({ cloudShadowStrength })}
          />
        </CollapsibleSection>

        <CollapsibleSection
          title="Height Fog & Perspective"
          icon={<Globe className="w-3 h-3" />}
          rightSlot={
            <input
              type="checkbox"
              checked={env.fogEnabled}
              onChange={(e) => applyDiscreteEnv({ fogEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          }
        >
          <SliderField
            label="Density"
            value={env.fogDensity}
            min={0}
            max={0.018}
            step={0.0002}
            precision={4}
            onDragStart={startEnvDrag}
            onChange={(fogDensity) => previewEnv({ fogDensity })}
            onCommit={(fogDensity) => commitEnv({ fogDensity })}
          />
          <SliderField
            label="Height Falloff"
            value={env.fogHeightFalloff}
            min={0.005}
            max={0.22}
            step={0.005}
            precision={3}
            onDragStart={startEnvDrag}
            onChange={(fogHeightFalloff) => previewEnv({ fogHeightFalloff })}
            onCommit={(fogHeightFalloff) => commitEnv({ fogHeightFalloff })}
          />
          <SliderField
            label="Base Height"
            value={env.fogBaseHeight}
            min={-15}
            max={35}
            step={0.5}
            precision={1}
            suffix="m"
            onDragStart={startEnvDrag}
            onChange={(fogBaseHeight) => previewEnv({ fogBaseHeight })}
            onCommit={(fogBaseHeight) => commitEnv({ fogBaseHeight })}
          />
          <SliderField
            label="Aerial Haze"
            value={env.aerialHazeStrength}
            min={0}
            max={0.85}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(aerialHazeStrength) => previewEnv({ aerialHazeStrength })}
            onCommit={(aerialHazeStrength) => commitEnv({ aerialHazeStrength })}
          />
          <SliderField
            label="Mud Puddle Wetness"
            value={env.mudWetness}
            min={0}
            max={1}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(mudWetness) => previewEnv({ mudWetness })}
            onCommit={(mudWetness) => commitEnv({ mudWetness })}
          />
        </CollapsibleSection>

        <CollapsibleSection
          title="Reflections"
          icon={<Sparkles className="w-3 h-3" />}
        >
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10.5px] text-[#9aa3b2]">Dynamic Car Reflection Probe</span>
            <input
              type="checkbox"
              checked={env.carReflectionProbeEnabled ?? true}
              onChange={(e) => applyDiscreteEnv({ carReflectionProbeEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          </div>
          {(env.carReflectionProbeEnabled ?? true) && (
            <SliderField
              label="Probe Intensity"
              value={env.carReflectionIntensity ?? 1.15}
              min={0}
              max={2.5}
              step={0.05}
              onDragStart={startEnvDrag}
              onChange={(carReflectionIntensity) => previewEnv({ carReflectionIntensity })}
              onCommit={(carReflectionIntensity) => commitEnv({ carReflectionIntensity })}
            />
          )}
          <div className="flex items-center justify-between pt-1.5 mt-1 border-t border-[#222834]">
            <span className="text-[10.5px] text-[#9aa3b2]">Ray Tracing Reflections (Car 360°)</span>
            <input
              type="checkbox"
              checked={env.rayTracedReflectionsEnabled ?? false}
              onChange={(e) => applyDiscreteEnv({ rayTracedReflectionsEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          </div>
          {env.rayTracedReflectionsEnabled && (
            <SliderField
              label="RT Reflection Boost"
              value={env.rayTracedReflectionsStrength ?? 0.65}
              min={0}
              max={1.5}
              step={0.05}
              onDragStart={startEnvDrag}
              onChange={(rayTracedReflectionsStrength) => previewEnv({ rayTracedReflectionsStrength })}
              onCommit={(rayTracedReflectionsStrength) => commitEnv({ rayTracedReflectionsStrength })}
            />
          )}
          <div className="text-[9.5px] text-[#7f899a] leading-snug pt-1">
            Dynamic 360° off-screen probe on the car body, glass &amp; rims (reflects surroundings not visible in the camera view).
          </div>
        </CollapsibleSection>

        <CollapsibleSection
          title="Tire Smoke & Kickup FX"
          icon={<Wind className="w-3 h-3" />}
          rightSlot={
            <input
              type="checkbox"
              checked={env.particlesEnabled}
              onChange={(e) => applyDiscreteEnv({ particlesEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          }
        >
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10.5px] text-[#9aa3b2]">Smoke Quality</span>
            <div className="flex gap-0.5 bg-[#0e1117] p-0.5 rounded-[3px] border border-[#252b37]">
              {SMOKE_QUALITIES.map((q) => (
                <button
                  key={q}
                  onClick={() => applyDiscreteEnv({ particleQuality: q })}
                  className={`px-1.5 py-0.5 rounded-[2px] text-[9px] uppercase font-semibold transition-colors ${
                    env.particleQuality === q
                      ? 'bg-amber-500 text-[#0c0e12]'
                      : 'text-[#8e98aa] hover:text-white'
                  }`}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
          <SliderField
            label="Amount"
            value={env.particleAmount}
            min={0}
            max={2.5}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(particleAmount) => previewEnv({ particleAmount })}
            onCommit={(particleAmount) => commitEnv({ particleAmount })}
          />
          <SliderField
            label="Smoke Density"
            value={env.particleDensity}
            min={0.2}
            max={2.5}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(particleDensity) => previewEnv({ particleDensity })}
            onCommit={(particleDensity) => commitEnv({ particleDensity })}
          />
          <div className="flex items-center justify-between pt-1 border-t border-[#222834]">
            <span className="text-[10.5px] text-[#9aa3b2]">3D Volumetric Fluid Smoke</span>
            <input
              type="checkbox"
              checked={env.volumetricSmokeEnabled ?? false}
              onChange={(e) => applyDiscreteEnv({ volumetricSmokeEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          </div>
          <div className="flex items-center justify-between pt-1 border-t border-[#222834]">
            <span className="text-[10.5px] text-[#9aa3b2]">Cast Shadows</span>
            <input
              type="checkbox"
              checked={env.particleCastShadows}
              onChange={(e) => applyDiscreteEnv({ particleCastShadows: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          </div>
        </CollapsibleSection>

        <CollapsibleSection
          title="Deformable Rut Subdivision"
          icon={<Layers className="w-3 h-3" />}
        >
          <div className="flex items-center justify-between mb-1">
            <span className="text-[10.5px] text-[#9aa3b2]">Adaptive Detail</span>
            <div className="flex gap-0.5 bg-[#0e1117] p-0.5 rounded-[3px] border border-[#252b37]">
              {CLOUD_QUALITIES.map((q) => (
                <button
                  key={q}
                  onClick={() => applyDiscreteEnv({ rutSubdivisionQuality: q })}
                  className={`px-2 py-0.5 rounded-[2px] text-[9.5px] uppercase font-semibold transition-colors ${
                    env.rutSubdivisionQuality === q
                      ? 'bg-amber-500 text-[#0c0e12]'
                      : 'text-[#8e98aa] hover:text-white'
                  }`}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
          <div className="text-[10px] text-[#7f899a] leading-snug mb-1.5">
            {env.rutSubdivisionQuality === 'high'
              ? 'Quadtree refines carved ruts to ~9 cm 3D vertices while keeping smooth ground coarse.'
              : env.rutSubdivisionQuality === 'medium'
                ? 'Balanced quadtree refines carved ruts to ~18 cm 3D vertices.'
                : 'Lightweight quadtree refines carved ruts to ~36 cm 3D vertices.'}
          </div>
          <button
            onClick={() => engineRef.current?.clearSoftSurfaceRuts()}
            className="w-full h-6 px-2 rounded-[3px] bg-[#171c26] hover:bg-[#1f2633] border border-[#283040] text-[10.5px] text-[#d5dce8] flex items-center justify-center gap-1.5 transition-colors"
          >
            <RotateCcw className="w-3 h-3 text-amber-400" />
            Reset Carved 3D Ruts
          </button>
        </CollapsibleSection>

        <CollapsibleSection
          title="Engine Audio & 8D Acoustics"
          icon={<Volume2 className="w-3 h-3" />}
          rightSlot={
            <input
              type="checkbox"
              checked={env.audioEnabled}
              onChange={(e) => applyDiscreteEnv({ audioEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          }
        >
          <SliderField
            label="Master Volume"
            value={env.audioVolume}
            min={0}
            max={1.5}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(audioVolume) => previewEnv({ audioVolume })}
            onCommit={(audioVolume) => commitEnv({ audioVolume })}
          />
          <SliderField
            label="Exhaust Acoustics"
            value={env.exhaustAcoustics}
            min={0}
            max={1.5}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(exhaustAcoustics) => previewEnv({ exhaustAcoustics })}
            onCommit={(exhaustAcoustics) => commitEnv({ exhaustAcoustics })}
          />
          <div className="flex items-center justify-between pt-1 border-t border-[#222834]">
            <span className="text-[10.5px] text-[#9aa3b2]">8D Spatial Audio (HRTF)</span>
            <input
              type="checkbox"
              checked={env.audio8DEnabled}
              onChange={(e) => applyDiscreteEnv({ audio8DEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          </div>
          <SliderField
            label="8D Surround Depth"
            value={env.audio8DIntensity}
            min={0}
            max={1.2}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(audio8DIntensity) => previewEnv({ audio8DIntensity })}
            onCommit={(audio8DIntensity) => commitEnv({ audio8DIntensity })}
          />
        </CollapsibleSection>

        <CollapsibleSection title="Post-Processing (Pipeline)" icon={<Sparkles className="w-3 h-3" />}>
          <div className="flex items-center justify-between py-0.5">
            <span className="text-[11px] text-[#a6afc0]">Tone Mapping</span>
            <select
              value={env.toneMapping}
              onChange={(e) => applyDiscreteEnv({ toneMapping: e.target.value as ToneMappingMode })}
              className="h-6 px-1.5 rounded-[3px] bg-[#0e1117] border border-[#252b37] text-[10.5px] text-[#e4e7ec] outline-none"
            >
              <option value="AgX">AgX (Default)</option>
              <option value="ACESFilmic">ACES Filmic</option>
            </select>
          </div>
          <SliderField
            label="Exposure"
            value={env.exposure}
            min={0.35}
            max={2.4}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(exposure) => previewEnv({ exposure })}
            onCommit={(exposure) => commitEnv({ exposure })}
          />
          <div className="flex items-center justify-between pt-1">
            <span className="text-[10.5px] text-[#9aa3b2]">TSL Bloom</span>
            <input
              type="checkbox"
              checked={env.bloomEnabled}
              onChange={(e) => applyDiscreteEnv({ bloomEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          </div>
          <SliderField
            label="Bloom Strength"
            value={env.bloomStrength}
            min={0}
            max={1.4}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(bloomStrength) => previewEnv({ bloomStrength })}
            onCommit={(bloomStrength) => commitEnv({ bloomStrength })}
          />
          <SliderField
            label="Bloom Threshold"
            value={env.bloomThreshold}
            min={0.35}
            max={2.8}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(bloomThreshold) => previewEnv({ bloomThreshold })}
            onCommit={(bloomThreshold) => commitEnv({ bloomThreshold })}
          />
          <SliderField
            label="Bloom Radius"
            value={env.bloomRadius}
            min={0}
            max={1}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(bloomRadius) => previewEnv({ bloomRadius })}
            onCommit={(bloomRadius) => commitEnv({ bloomRadius })}
          />
          <SliderField
            label="Contrast"
            value={env.contrast}
            min={0.88}
            max={1.22}
            step={0.01}
            onDragStart={startEnvDrag}
            onChange={(contrast) => previewEnv({ contrast })}
            onCommit={(contrast) => commitEnv({ contrast })}
          />
          <SliderField
            label="Saturation"
            value={env.saturation}
            min={0.7}
            max={1.4}
            step={0.02}
            onDragStart={startEnvDrag}
            onChange={(saturation) => previewEnv({ saturation })}
            onCommit={(saturation) => commitEnv({ saturation })}
          />
          <SliderField
            label="Vignette"
            value={env.vignetteStrength}
            min={0}
            max={0.55}
            step={0.01}
            onDragStart={startEnvDrag}
            onChange={(vignetteStrength) => previewEnv({ vignetteStrength })}
            onCommit={(vignetteStrength) => commitEnv({ vignetteStrength })}
          />
          <div className="flex items-center justify-between pt-1 border-t border-[#222834]">
            <span className="text-[10.5px] text-[#9aa3b2]">Per-Pixel Motion Blur</span>
            <input
              type="checkbox"
              checked={env.motionBlurEnabled}
              onChange={(e) => applyDiscreteEnv({ motionBlurEnabled: e.target.checked })}
              className="accent-amber-500 w-3 h-3 cursor-pointer"
            />
          </div>
          <SliderField
            label="Blur Strength"
            value={env.motionBlurStrength}
            min={0}
            max={1.5}
            step={0.05}
            onDragStart={startEnvDrag}
            onChange={(motionBlurStrength) => previewEnv({ motionBlurStrength })}
            onCommit={(motionBlurStrength) => commitEnv({ motionBlurStrength })}
          />
          <div className="flex items-center justify-between py-0.5">
            <span className="text-[10.5px] text-[#9aa3b2]">Blur Samples</span>
            <div className="flex gap-0.5 bg-[#0e1117] p-0.5 rounded-[3px] border border-[#252b37]">
              {[4, 8, 12, 16].map((cnt) => (
                <button
                  key={cnt}
                  onClick={() => applyDiscreteEnv({ motionBlurSamples: cnt })}
                  className={`px-1.5 py-0.5 rounded-[2px] text-[9.5px] font-mono-num font-semibold transition-colors ${
                    env.motionBlurSamples === cnt
                      ? 'bg-amber-500 text-[#0c0e12]'
                      : 'text-[#8e98aa] hover:text-white'
                  }`}
                >
                  {cnt}
                </button>
              ))}
            </div>
          </div>
        </CollapsibleSection>
      </>
    );
  };

  const renderMeshControls = (meshNode: MeshNode) => {
    const startMatDrag = () => {
      matBeforeRef.current = { ...meshNode.materialParams };
    };
    const previewMat = (patch: Partial<PBRMaterialParams>) => {
      engineRef.current?.updateMeshMaterial(meshNode.id, patch, { commit: false });
    };
    const commitMat = (patch: Partial<PBRMaterialParams>) => {
      const before = matBeforeRef.current ?? undefined;
      matBeforeRef.current = null;
      engineRef.current?.updateMeshMaterial(meshNode.id, patch, {
        commit: true,
        beforeSnapshot: before,
      });
    };

  return (
      <CollapsibleSection title="PBR Material (Node)" icon={<Palette className="w-3 h-3" />}>
        <div className="flex items-center justify-between py-0.5">
          <span className="text-[11px] text-[#a6afc0]">Base Color</span>
          <div className="flex items-center gap-1.5">
            <span className="text-[10px] font-mono-num text-[#7c8799]">
              {meshNode.materialParams.color.toUpperCase()}
            </span>
            <input
              type="color"
              className="studio-color w-7 h-5"
              value={meshNode.materialParams.color}
              onPointerDown={startMatDrag}
              onChange={(e) => previewMat({ color: e.target.value })}
              onBlur={(e) => commitMat({ color: e.target.value })}
            />
          </div>
        </div>
        <SliderField
          label="Roughness"
          value={meshNode.materialParams.roughness}
          min={0}
          max={1}
          step={0.01}
          onDragStart={startMatDrag}
          onChange={(roughness) => previewMat({ roughness })}
          onCommit={(roughness) => commitMat({ roughness })}
        />
        <SliderField
          label="Metalness"
          value={meshNode.materialParams.metalness}
          min={0}
          max={1}
          step={0.01}
          onDragStart={startMatDrag}
          onChange={(metalness) => previewMat({ metalness })}
          onCommit={(metalness) => commitMat({ metalness })}
        />
        <SliderField
          label="Clearcoat"
          value={meshNode.materialParams.clearcoat}
          min={0}
          max={1}
          step={0.01}
          onDragStart={startMatDrag}
          onChange={(clearcoat) => previewMat({ clearcoat })}
          onCommit={(clearcoat) => commitMat({ clearcoat })}
        />
        <SliderField
          label="Clearcoat Rough"
          value={meshNode.materialParams.clearcoatRoughness}
          min={0}
          max={1}
          step={0.01}
          onDragStart={startMatDrag}
          onChange={(clearcoatRoughness) => previewMat({ clearcoatRoughness })}
          onCommit={(clearcoatRoughness) => commitMat({ clearcoatRoughness })}
        />
        <div className="flex items-center justify-between pt-1">
          <span className="text-[11px] text-[#a6afc0]">Emissive</span>
          <div className="flex items-center gap-1.5">
            <span className="text-[10px] font-mono-num text-[#7c8799]">
              {meshNode.materialParams.emissive.toUpperCase()}
            </span>
            <input
              type="color"
              className="studio-color w-7 h-5"
              value={meshNode.materialParams.emissive}
              onPointerDown={startMatDrag}
              onChange={(e) => previewMat({ emissive: e.target.value })}
              onBlur={(e) => commitMat({ emissive: e.target.value })}
            />
          </div>
        </div>
        <SliderField
          label="Emissive Int"
          value={meshNode.materialParams.emissiveIntensity}
          min={0}
          max={6}
          step={0.05}
          onDragStart={startMatDrag}
          onChange={(emissiveIntensity) => previewMat({ emissiveIntensity })}
          onCommit={(emissiveIntensity) => commitMat({ emissiveIntensity })}
        />

        <div className="flex items-center gap-4 pt-1.5 border-t border-[#222834]">
          <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
            <input
              type="checkbox"
              checked={meshNode.castShadow}
              onChange={(e) => {
                const prevCast = meshNode.castShadow;
                const nextCast = e.target.checked;
                meshNode.setShadows(nextCast, meshNode.receiveShadow);
                engineRef.current?.sceneManager.notifyNodeChanged(meshNode);
                engineRef.current?.recordPropertyUndo(
                  `Shadow ${meshNode.name}`,
                  () => {
                    meshNode.setShadows(prevCast, meshNode.receiveShadow);
                    engineRef.current?.sceneManager.notifyNodeChanged(meshNode);
                  },
                  () => {
                    meshNode.setShadows(nextCast, meshNode.receiveShadow);
                    engineRef.current?.sceneManager.notifyNodeChanged(meshNode);
                  },
                );
              }}
              className="accent-amber-500 w-3 h-3"
            />
            Cast Shadow
          </label>
          <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
            <input
              type="checkbox"
              checked={meshNode.receiveShadow}
              onChange={(e) => {
                const prevRecv = meshNode.receiveShadow;
                const nextRecv = e.target.checked;
                meshNode.setShadows(meshNode.castShadow, nextRecv);
                engineRef.current?.sceneManager.notifyNodeChanged(meshNode);
                engineRef.current?.recordPropertyUndo(
                  `Receive Shadow ${meshNode.name}`,
                  () => {
                    meshNode.setShadows(meshNode.castShadow, prevRecv);
                    engineRef.current?.sceneManager.notifyNodeChanged(meshNode);
                  },
                  () => {
                    meshNode.setShadows(meshNode.castShadow, nextRecv);
                    engineRef.current?.sceneManager.notifyNodeChanged(meshNode);
                  },
                );
              }}
              className="accent-amber-500 w-3 h-3"
            />
            Receive Shadow
          </label>
        </div>

        {/* Quick Material Swatches */}
        <div className="pt-1.5 border-t border-[#222834]">
          <div className="text-[9.5px] uppercase tracking-wider text-[#6f7b90] mb-1">
            Apply Material Preset
          </div>
          <div className="grid grid-cols-4 gap-1">
            {MATERIAL_PRESETS.map((preset) => (
              <button
                key={preset.id}
                title={preset.name}
                onClick={() =>
                  engineRef.current?.updateMeshMaterial(meshNode.id, preset.params, {
                    commit: true,
                    beforeSnapshot: { ...meshNode.materialParams },
                  })
                }
                className="h-6 rounded-[3px] border border-[#2d3544] hover:border-amber-400 transition-colors"
                style={{ backgroundColor: preset.previewColor }}
              />
            ))}
          </div>
        </div>
      </CollapsibleSection>
    );
  };

  const renderLightControls = (lightNode: LightNode) => {
    const startLightDrag = () => {
      lightBeforeRef.current = { ...lightNode.params };
    };
    const commitLight = () => {
      const before = lightBeforeRef.current;
      lightBeforeRef.current = null;
      if (!before) return;
      const after = { ...lightNode.params };
      if (JSON.stringify(before) === JSON.stringify(after)) return;
      engineRef.current?.recordPropertyUndo(
        `Edit ${lightNode.name}`,
        () => {
          lightNode.updateParams(before);
          engineRef.current?.sceneManager.notifyNodeChanged(lightNode);
        },
        () => {
          lightNode.updateParams(after);
          engineRef.current?.sceneManager.notifyNodeChanged(lightNode);
        },
      );
    };

  return (
      <CollapsibleSection title={`Light (${lightNode.params.lightType})`} icon={<Lightbulb className="w-3 h-3" />}>
        <div className="flex items-center justify-between py-0.5">
          <span className="text-[11px] text-[#a6afc0]">Color</span>
          <input
            type="color"
            className="studio-color w-8 h-5"
            value={lightNode.params.color}
            onPointerDown={startLightDrag}
            onChange={(e) => {
              lightNode.updateParams({ color: e.target.value });
              engineRef.current?.sceneManager.notifyNodeChanged(lightNode);
            }}
            onBlur={commitLight}
          />
        </div>
        <SliderField
          label="Intensity"
          value={lightNode.params.intensity}
          min={0}
          max={lightNode.params.lightType === 'directional' ? 12 : 120}
          step={lightNode.params.lightType === 'directional' ? 0.1 : 1}
          onDragStart={startLightDrag}
          onChange={(intensity) => {
            lightNode.updateParams({ intensity });
            engineRef.current?.sceneManager.notifyNodeChanged(lightNode);
          }}
          onCommit={commitLight}
        />
        {lightNode.params.lightType !== 'directional' && (
          <SliderField
            label="Distance"
            value={lightNode.params.distance}
            min={1}
            max={120}
            step={1}
            precision={0}
            suffix="m"
            onDragStart={startLightDrag}
            onChange={(distance) => {
              lightNode.updateParams({ distance });
              engineRef.current?.sceneManager.notifyNodeChanged(lightNode);
            }}
            onCommit={commitLight}
          />
        )}
        <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] pt-1 cursor-pointer">
          <input
            type="checkbox"
            checked={lightNode.params.castShadow}
            onChange={(e) => {
              const prev = lightNode.params.castShadow;
              const next = e.target.checked;
              lightNode.updateParams({ castShadow: next });
              engineRef.current?.sceneManager.notifyNodeChanged(lightNode);
              engineRef.current?.recordPropertyUndo(
                `Light Shadow ${lightNode.name}`,
                () => {
                  lightNode.updateParams({ castShadow: prev });
                  engineRef.current?.sceneManager.notifyNodeChanged(lightNode);
                },
                () => {
                  lightNode.updateParams({ castShadow: next });
                  engineRef.current?.sceneManager.notifyNodeChanged(lightNode);
                },
              );
            }}
            className="accent-amber-500 w-3 h-3"
          />
          Cast Shadows
        </label>
      </CollapsibleSection>
    );
  };

  const renderCameraControls = (camNode: CameraNode) => {
    const startCamDrag = () => {
      cameraBeforeRef.current = { ...camNode.params };
    };
    const commitCam = () => {
      const before = cameraBeforeRef.current;
      cameraBeforeRef.current = null;
      if (!before) return;
      const after = { ...camNode.params };
      if (JSON.stringify(before) === JSON.stringify(after)) return;
      engineRef.current?.recordPropertyUndo(
        `Edit ${camNode.name}`,
        () => {
          camNode.updateParams(before);
          engineRef.current?.sceneManager.notifyNodeChanged(camNode);
        },
        () => {
          camNode.updateParams(after);
          engineRef.current?.sceneManager.notifyNodeChanged(camNode);
        },
      );
    };

  return (
      <CollapsibleSection title="Camera Settings" icon={<Camera className="w-3 h-3" />}>
        <SliderField
          label="Field of View"
          value={camNode.params.fov}
          min={20}
          max={110}
          step={1}
          precision={0}
          suffix="°"
          onDragStart={startCamDrag}
          onChange={(fov) => {
            camNode.updateParams({ fov });
            engineRef.current?.sceneManager.notifyNodeChanged(camNode);
          }}
          onCommit={commitCam}
        />
        <SliderField
          label="Near Clip"
          value={camNode.params.near}
          min={0.05}
          max={5}
          step={0.05}
          onDragStart={startCamDrag}
          onChange={(near) => {
            camNode.updateParams({ near });
            engineRef.current?.sceneManager.notifyNodeChanged(camNode);
          }}
          onCommit={commitCam}
        />
        <button
          onClick={() => engineRef.current?.sceneManager.setActiveGameCamera(camNode)}
          className={`w-full h-6 mt-1 rounded-[3px] text-[10.5px] font-medium border transition-colors ${
            camNode.params.isActiveGameCamera
              ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-200'
              : 'bg-[#0e1117] border-[#252b37] text-[#b4bcc9] hover:border-cyan-400/50'
          }`}
        >
          {camNode.params.isActiveGameCamera
            ? 'Active Game Camera (PIE)'
            : 'Set as Active Game Camera'}
        </button>
      </CollapsibleSection>
    );
  };

  const renderTerrainControls = (terrainNode: TerrainNode) => {
    const startTerrainDrag = () => {
      terrainBeforeRef.current = { ...terrainNode.params };
    };
    const commitTerrain = () => {
      const before = terrainBeforeRef.current;
      terrainBeforeRef.current = null;
      if (!before) return;
      const after = { ...terrainNode.params };
      if (JSON.stringify(before) === JSON.stringify(after)) return;
      engineRef.current?.recordPropertyUndo(
        `Edit ${terrainNode.name}`,
        () => {
          terrainNode.updateParams(before);
          engineRef.current?.sceneManager.notifyNodeChanged(terrainNode);
        },
        () => {
          terrainNode.updateParams(after);
          engineRef.current?.sceneManager.notifyNodeChanged(terrainNode);
        },
      );
    };

  return (
      <CollapsibleSection title="TSL Terrain Parameters" icon={<Mountain className="w-3 h-3" />}>
        <SliderField
          label="Height Scale"
          value={terrainNode.params.heightScale}
          min={4}
          max={80}
          step={0.5}
          precision={1}
          suffix="m"
          onDragStart={startTerrainDrag}
          onChange={(heightScale) => {
            terrainNode.updateParams({ heightScale });
            engineRef.current?.sceneManager.notifyNodeChanged(terrainNode);
          }}
          onCommit={commitTerrain}
        />
        <SliderField
          label="Pad Radius"
          value={terrainNode.params.padRadius}
          min={10}
          max={360}
          step={5}
          precision={0}
          suffix="m"
          onDragStart={startTerrainDrag}
          onChange={(padRadius) => {
            terrainNode.updateParams({ padRadius });
            engineRef.current?.sceneManager.notifyNodeChanged(terrainNode);
          }}
          onCommit={commitTerrain}
        />
        <SliderField
          label="Asphalt Rough"
          value={terrainNode.params.roughnessAsphalt}
          min={0.25}
          max={0.95}
          step={0.01}
          onDragStart={startTerrainDrag}
          onChange={(roughnessAsphalt) => {
            terrainNode.updateParams({ roughnessAsphalt });
            engineRef.current?.sceneManager.notifyNodeChanged(terrainNode);
          }}
          onCommit={commitTerrain}
        />
        <SliderField
          label="Grass Rough"
          value={terrainNode.params.roughnessGrass}
          min={0.5}
          max={0.98}
          step={0.01}
          onDragStart={startTerrainDrag}
          onChange={(roughnessGrass) => {
            terrainNode.updateParams({ roughnessGrass });
            engineRef.current?.sceneManager.notifyNodeChanged(terrainNode);
          }}
          onCommit={commitTerrain}
        />
        <SliderField
          label="Rock Rough"
          value={terrainNode.params.roughnessRock}
          min={0.4}
          max={0.98}
          step={0.01}
          onDragStart={startTerrainDrag}
          onChange={(roughnessRock) => {
            terrainNode.updateParams({ roughnessRock });
            engineRef.current?.sceneManager.notifyNodeChanged(terrainNode);
          }}
          onCommit={commitTerrain}
        />
        {terrainNode.params.mode === 'proving_ground' && (
          <button
            onClick={() => engineRef.current?.clearSoftSurfaceRuts()}
            className="w-full h-7 mt-1.5 rounded-[3px] bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-amber-200 text-[10.5px] font-medium flex items-center justify-center gap-1.5 transition-colors"
          >
            <RotateCcw className="w-3 h-3" />
            Smooth Soft-Surface Ruts
          </button>
        )}
      </CollapsibleSection>
    );
  };

  const renderTrackControls = (trackNode: TrackNode) => {
    const p = trackNode.params;
    return (
      <CollapsibleSection
        title="Prototype Track & PCG"
        icon={<Flag className="w-3 h-3" />}
      >
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 pb-1.5 border-b border-[#222834]">
          <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
            <input
              type="checkbox"
              checked={p.showBarriers}
              onChange={(e) => engineRef.current?.updateTrack(trackNode.id, { showBarriers: e.target.checked }, true)}
              className="accent-amber-500 w-3 h-3"
            />
            Safety Barriers
          </label>
          <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
            <input
              type="checkbox"
              checked={p.showProps}
              onChange={(e) => engineRef.current?.updateTrack(trackNode.id, { showProps: e.target.checked }, true)}
              className="accent-amber-500 w-3 h-3"
            />
            Trackside Props
          </label>
          <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
            <input
              type="checkbox"
              checked={p.showFoliage}
              onChange={(e) => engineRef.current?.updateTrack(trackNode.id, { showFoliage: e.target.checked }, true)}
              className="accent-amber-500 w-3 h-3"
            />
            PCG Foliage &amp; Rocks
          </label>
        </div>

        <SliderField
          label="Track Width"
          value={p.trackWidth}
          min={10}
          max={20}
          step={0.5}
          precision={1}
          suffix="m"
          onChange={(trackWidth) => engineRef.current?.updateTrack(trackNode.id, { trackWidth }, false)}
          onCommit={(trackWidth) => engineRef.current?.updateTrack(trackNode.id, { trackWidth }, true)}
        />
        <SliderField
          label="Banking Scale"
          value={p.bankingScale}
          min={0}
          max={2}
          step={0.05}
          onChange={(bankingScale) => engineRef.current?.updateTrack(trackNode.id, { bankingScale }, false)}
          onCommit={(bankingScale) => engineRef.current?.updateTrack(trackNode.id, { bankingScale }, true)}
        />
        <SliderField
          label="PCG Trees"
          value={p.treeCount}
          min={0}
          max={800}
          step={20}
          precision={0}
          onChange={(treeCount) => engineRef.current?.updateTrack(trackNode.id, { treeCount }, false)}
          onCommit={(treeCount) => engineRef.current?.updateTrack(trackNode.id, { treeCount }, true)}
        />
        <SliderField
          label="PCG Rocks"
          value={p.rockCount}
          min={0}
          max={400}
          step={10}
          precision={0}
          onChange={(rockCount) => engineRef.current?.updateTrack(trackNode.id, { rockCount }, false)}
          onCommit={(rockCount) => engineRef.current?.updateTrack(trackNode.id, { rockCount }, true)}
        />
        <SliderField
          label="PCG Bushes"
          value={p.bushCount}
          min={0}
          max={500}
          step={10}
          precision={0}
          onChange={(bushCount) => engineRef.current?.updateTrack(trackNode.id, { bushCount }, false)}
          onCommit={(bushCount) => engineRef.current?.updateTrack(trackNode.id, { bushCount }, true)}
        />
        <SliderField
          label="PCG Seed"
          value={p.seed}
          min={1}
          max={999}
          step={1}
          precision={0}
          onChange={(seed) => engineRef.current?.updateTrack(trackNode.id, { seed }, false)}
          onCommit={(seed) => engineRef.current?.updateTrack(trackNode.id, { seed }, true)}
        />

        <button
          onClick={() => {
            const nextSeed = Math.floor(Math.random() * 999) + 1;
            engineRef.current?.updateTrack(trackNode.id, { seed: nextSeed }, true);
          }}
          className="w-full h-7 mt-1.5 rounded-[3px] bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-amber-200 text-[10.5px] font-medium flex items-center justify-center gap-1.5 transition-colors"
        >
          <RefreshCw className="w-3 h-3" />
          Regenerate PCG (New Seed)
        </button>
      </CollapsibleSection>
    );
  };

  const renderVehicleControls = (vehicleNode: VehicleNode) => {
    const p = vehicleNode.params;
    const preview = (patch: Partial<typeof p>) => {
      engineRef.current?.updateVehicleParams(vehicleNode.id, patch, { commit: false });
    };
    const commit = (patch: Partial<typeof p>) => {
      engineRef.current?.updateVehicleParams(vehicleNode.id, patch, { commit: true });
    };
    const applyToggle = (patch: Partial<typeof p>) => {
      engineRef.current?.updateVehicleParams(vehicleNode.id, patch, { commit: true });
    };

    return (
      <>
        <CollapsibleSection title="BMW M4 GT3 — Electronics & Aids" icon={<Zap className="w-3 h-3" />}>
          <div className="grid grid-cols-2 gap-x-2 gap-y-1.5 pb-1.5 border-b border-[#222834]">
            <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
              <input
                type="checkbox"
                checked={p.absEnabled}
                onChange={(e) => applyToggle({ absEnabled: e.target.checked })}
                className="accent-amber-500 w-3 h-3"
              />
              ABS Active
            </label>
            <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
              <input
                type="checkbox"
                checked={p.tcEnabled}
                onChange={(e) => applyToggle({ tcEnabled: e.target.checked })}
                className="accent-amber-500 w-3 h-3"
              />
              TC Active
            </label>
            <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
              <input
                type="checkbox"
                checked={p.autoShift}
                onChange={(e) => applyToggle({ autoShift: e.target.checked })}
                className="accent-amber-500 w-3 h-3"
              />
              Auto Shift
            </label>
            <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
              <input
                type="checkbox"
                checked={p.tireWarmers}
                onChange={(e) => applyToggle({ tireWarmers: e.target.checked })}
                className="accent-amber-500 w-3 h-3"
              />
              Tire Warmers
            </label>
            <label className="flex items-center gap-1.5 text-[10.5px] text-[#b4bcc9] cursor-pointer">
              <input
                type="checkbox"
                checked={p.damageEnabled}
                onChange={(e) => applyToggle({ damageEnabled: e.target.checked })}
                className="accent-amber-500 w-3 h-3"
              />
              Bone Damage
            </label>
          </div>
          <SliderField
            label="TC Level"
            value={p.tcLevel}
            min={0}
            max={10}
            step={1}
            precision={0}
            onChange={(tcLevel) => preview({ tcLevel })}
            onCommit={(tcLevel) => commit({ tcLevel })}
          />
          <SliderField
            label="ABS Level"
            value={p.absLevel}
            min={0}
            max={10}
            step={1}
            precision={0}
            onChange={(absLevel) => preview({ absLevel })}
            onCommit={(absLevel) => commit({ absLevel })}
          />
          <SliderField
            label="Brake Bias (F)"
            value={p.brakeBiasFront * 100}
            min={48}
            max={72}
            step={0.5}
            precision={1}
            suffix="%"
            onChange={(v) => preview({ brakeBiasFront: v / 100 })}
            onCommit={(v) => commit({ brakeBiasFront: v / 100 })}
          />
          <SliderField
            label="Engine Map"
            value={p.engineMap}
            min={1}
            max={4}
            step={1}
            precision={0}
            onChange={(engineMap) => preview({ engineMap })}
            onCommit={(engineMap) => commit({ engineMap })}
          />
          <SliderField
            label="Max Brake Force"
            value={p.maxBrakeForce}
            min={8000}
            max={36000}
            step={500}
            precision={0}
            suffix="N"
            onChange={(maxBrakeForce) => preview({ maxBrakeForce })}
            onCommit={(maxBrakeForce) => commit({ maxBrakeForce })}
          />
          <SliderField
            label="Steer Assist"
            value={p.steerAssist}
            min={0}
            max={1}
            step={0.05}
            onChange={(steerAssist) => preview({ steerAssist })}
            onCommit={(steerAssist) => commit({ steerAssist })}
          />
          <SliderField
            label="Steering Smoothing"
            value={p.steeringSmoothing}
            min={0}
            max={1}
            step={0.05}
            onChange={(steeringSmoothing) => preview({ steeringSmoothing })}
            onCommit={(steeringSmoothing) => commit({ steeringSmoothing })}
          />
          <SliderField
            label="Throttle Smoothing"
            value={p.throttleSmoothing}
            min={0}
            max={1}
            step={0.05}
            onChange={(throttleSmoothing) => preview({ throttleSmoothing })}
            onCommit={(throttleSmoothing) => commit({ throttleSmoothing })}
          />
          <SliderField
            label="Brake Smoothing"
            value={p.brakeSmoothing}
            min={0}
            max={1}
            step={0.05}
            onChange={(brakeSmoothing) => preview({ brakeSmoothing })}
            onCommit={(brakeSmoothing) => commit({ brakeSmoothing })}
          />
        </CollapsibleSection>

        <CollapsibleSection title="Chassis & Weight Balance" icon={<Car className="w-3 h-3" />}>
          <SliderField
            label="Mass"
            value={p.mass}
            min={1050}
            max={1600}
            step={5}
            precision={0}
            suffix="kg"
            onChange={(mass) => preview({ mass })}
            onCommit={(mass) => commit({ mass })}
          />
          <SliderField
            label="Weight Dist (F)"
            value={p.weightDistFront * 100}
            min={42}
            max={58}
            step={0.5}
            precision={1}
            suffix="%"
            onChange={(v) => preview({ weightDistFront: v / 100 })}
            onCommit={(v) => commit({ weightDistFront: v / 100 })}
          />
          <SliderField
            label="CoM Height"
            value={p.cgHeight}
            min={0.35}
            max={0.62}
            step={0.01}
            suffix="m"
            onChange={(cgHeight) => preview({ cgHeight })}
            onCommit={(cgHeight) => commit({ cgHeight })}
          />
          <SliderField
            label="Ambient Temp"
            value={p.ambientTempC}
            min={5}
            max={45}
            step={1}
            precision={0}
            suffix="°C"
            onChange={(ambientTempC) => preview({ ambientTempC })}
            onCommit={(ambientTempC) => commit({ ambientTempC })}
          />
          <SliderField
            label="Track Temp"
            value={p.trackTempC}
            min={10}
            max={60}
            step={1}
            precision={0}
            suffix="°C"
            onChange={(trackTempC) => preview({ trackTempC })}
            onCommit={(trackTempC) => commit({ trackTempC })}
          />
        </CollapsibleSection>

        <CollapsibleSection title="Tires & Pressures (Pirelli DHF)" icon={<Gauge className="w-3 h-3" />}>
          <SliderField
            label="Base Mu"
            value={p.tireBaseMu}
            min={1.1}
            max={1.9}
            step={0.02}
            onChange={(tireBaseMu) => preview({ tireBaseMu })}
            onCommit={(tireBaseMu) => commit({ tireBaseMu })}
          />
          <SliderField
            label="Grip Multiplier"
            value={p.gripMultiplier}
            min={0.5}
            max={1.6}
            step={0.02}
            onChange={(gripMultiplier) => preview({ gripMultiplier })}
            onCommit={(gripMultiplier) => commit({ gripMultiplier })}
          />
          <SliderField
            label="Load Sensitivity"
            value={p.loadSensitivity}
            min={0.02}
            max={0.3}
            step={0.01}
            onChange={(loadSensitivity) => preview({ loadSensitivity })}
            onCommit={(loadSensitivity) => commit({ loadSensitivity })}
          />
          <SliderField
            label="Cold PSI Front"
            value={p.coldPressureFrontPsi}
            min={18}
            max={30}
            step={0.1}
            precision={1}
            onChange={(coldPressureFrontPsi) => preview({ coldPressureFrontPsi })}
            onCommit={(coldPressureFrontPsi) => commit({ coldPressureFrontPsi })}
          />
          <SliderField
            label="Cold PSI Rear"
            value={p.coldPressureRearPsi}
            min={18}
            max={30}
            step={0.1}
            precision={1}
            onChange={(coldPressureRearPsi) => preview({ coldPressureRearPsi })}
            onCommit={(coldPressureRearPsi) => commit({ coldPressureRearPsi })}
          />
          <SliderField
            label="Relaxation Len"
            value={p.relaxationLengthM}
            min={0.15}
            max={0.65}
            step={0.01}
            suffix="m"
            onChange={(relaxationLengthM) => preview({ relaxationLengthM })}
            onCommit={(relaxationLengthM) => commit({ relaxationLengthM })}
          />
        </CollapsibleSection>

        <CollapsibleSection title="Suspension & ARBs" icon={<Sliders className="w-3 h-3" />} defaultOpen={false}>
          <SliderField
            label="Front Wheel Rate"
            value={p.frontSpringRate}
            min={90000}
            max={220000}
            step={2500}
            precision={0}
            suffix="N/m"
            onChange={(frontSpringRate) => preview({ frontSpringRate })}
            onCommit={(frontSpringRate) => commit({ frontSpringRate })}
          />
          <SliderField
            label="Rear Wheel Rate"
            value={p.rearSpringRate}
            min={80000}
            max={200000}
            step={2500}
            precision={0}
            suffix="N/m"
            onChange={(rearSpringRate) => preview({ rearSpringRate })}
            onCommit={(rearSpringRate) => commit({ rearSpringRate })}
          />
          <SliderField
            label="Front ARB"
            value={p.frontArbRate}
            min={10000}
            max={90000}
            step={1000}
            precision={0}
            suffix="N/m"
            onChange={(frontArbRate) => preview({ frontArbRate })}
            onCommit={(frontArbRate) => commit({ frontArbRate })}
          />
          <SliderField
            label="Rear ARB"
            value={p.rearArbRate}
            min={10000}
            max={90000}
            step={1000}
            precision={0}
            suffix="N/m"
            onChange={(rearArbRate) => preview({ rearArbRate })}
            onCommit={(rearArbRate) => commit({ rearArbRate })}
          />
          <SliderField
            label="Damper Scale"
            value={p.damperScale}
            min={0.4}
            max={2.0}
            step={0.05}
            onChange={(damperScale) => preview({ damperScale })}
            onCommit={(damperScale) => commit({ damperScale })}
          />
          <SliderField
            label="Front Ride Ht"
            value={p.frontRideHeightMm}
            min={45}
            max={85}
            step={1}
            precision={0}
            suffix="mm"
            onChange={(frontRideHeightMm) => preview({ frontRideHeightMm })}
            onCommit={(frontRideHeightMm) => commit({ frontRideHeightMm })}
          />
          <SliderField
            label="Rear Ride Ht"
            value={p.rearRideHeightMm}
            min={48}
            max={95}
            step={1}
            precision={0}
            suffix="mm"
            onChange={(rearRideHeightMm) => preview({ rearRideHeightMm })}
            onCommit={(rearRideHeightMm) => commit({ rearRideHeightMm })}
          />
        </CollapsibleSection>

        <CollapsibleSection title="Alignment" icon={<Compass className="w-3 h-3" />} defaultOpen={false}>
          <SliderField
            label="Front Camber"
            value={p.frontCamberDeg}
            min={-5.0}
            max={-0.5}
            step={0.1}
            precision={1}
            suffix="°"
            onChange={(frontCamberDeg) => preview({ frontCamberDeg })}
            onCommit={(frontCamberDeg) => commit({ frontCamberDeg })}
          />
          <SliderField
            label="Rear Camber"
            value={p.rearCamberDeg}
            min={-4.5}
            max={-0.5}
            step={0.1}
            precision={1}
            suffix="°"
            onChange={(rearCamberDeg) => preview({ rearCamberDeg })}
            onCommit={(rearCamberDeg) => commit({ rearCamberDeg })}
          />
          <SliderField
            label="Front Toe"
            value={p.frontToeDeg}
            min={-0.6}
            max={0.4}
            step={0.02}
            precision={2}
            suffix="°"
            onChange={(frontToeDeg) => preview({ frontToeDeg })}
            onCommit={(frontToeDeg) => commit({ frontToeDeg })}
          />
          <SliderField
            label="Rear Toe"
            value={p.rearToeDeg}
            min={-0.2}
            max={0.6}
            step={0.02}
            precision={2}
            suffix="°"
            onChange={(rearToeDeg) => preview({ rearToeDeg })}
            onCommit={(rearToeDeg) => commit({ rearToeDeg })}
          />
          <SliderField
            label="Caster"
            value={p.casterDeg}
            min={6}
            max={16}
            step={0.2}
            precision={1}
            suffix="°"
            onChange={(casterDeg) => preview({ casterDeg })}
            onCommit={(casterDeg) => commit({ casterDeg })}
          />
        </CollapsibleSection>

        <CollapsibleSection title="Aerodynamics" icon={<Wind className="w-3 h-3" />} defaultOpen={false}>
          <SliderField
            label="Front Splitter"
            value={p.frontSplitterLevel}
            min={1}
            max={4}
            step={1}
            precision={0}
            onChange={(frontSplitterLevel) => preview({ frontSplitterLevel })}
            onCommit={(frontSplitterLevel) => commit({ frontSplitterLevel })}
          />
          <SliderField
            label="Rear Wing"
            value={p.rearWingAngleDeg}
            min={1}
            max={8}
            step={1}
            precision={0}
            suffix="°"
            onChange={(rearWingAngleDeg) => preview({ rearWingAngleDeg })}
            onCommit={(rearWingAngleDeg) => commit({ rearWingAngleDeg })}
          />
          <SliderField
            label="Downforce Scale"
            value={p.downforceScale}
            min={0}
            max={2.2}
            step={0.05}
            onChange={(downforceScale) => preview({ downforceScale })}
            onCommit={(downforceScale) => commit({ downforceScale })}
          />
        </CollapsibleSection>

        <CollapsibleSection title="Powertrain & 1.5-Way LSD" icon={<Settings2 className="w-3 h-3" />} defaultOpen={false}>
          <SliderField
            label="Max Power"
            value={p.maxPowerKw}
            min={260}
            max={620}
            step={5}
            precision={0}
            suffix="kW"
            onChange={(maxPowerKw) => preview({ maxPowerKw })}
            onCommit={(maxPowerKw) => commit({ maxPowerKw })}
          />
          <SliderField
            label="Final Drive"
            value={p.finalDrive}
            min={2.9}
            max={4.2}
            step={0.05}
            onChange={(finalDrive) => preview({ finalDrive })}
            onCommit={(finalDrive) => commit({ finalDrive })}
          />
          <SliderField
            label="LSD Preload"
            value={p.lsdPreloadNm}
            min={20}
            max={250}
            step={5}
            precision={0}
            suffix="Nm"
            onChange={(lsdPreloadNm) => preview({ lsdPreloadNm })}
            onCommit={(lsdPreloadNm) => commit({ lsdPreloadNm })}
          />
          <SliderField
            label="LSD Power Lock"
            value={p.lsdPowerLock * 100}
            min={10}
            max={90}
            step={5}
            precision={0}
            suffix="%"
            onChange={(v) => preview({ lsdPowerLock: v / 100 })}
            onCommit={(v) => commit({ lsdPowerLock: v / 100 })}
          />
          <SliderField
            label="LSD Coast Lock"
            value={p.lsdCoastLock * 100}
            min={10}
            max={90}
            step={5}
            precision={0}
            suffix="%"
            onChange={(v) => preview({ lsdCoastLock: v / 100 })}
            onCommit={(v) => commit({ lsdCoastLock: v / 100 })}
          />
        </CollapsibleSection>

        <div className="px-2.5 py-2 space-y-1.5 border-b border-[#222834]">
          <button
            onClick={() => engineRef.current?.resetVehicleFactory(vehicleNode.id)}
            className="w-full h-7 rounded-[3px] bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/40 text-cyan-200 text-[10.5px] font-medium flex items-center justify-center gap-1.5 transition-colors"
          >
            <RefreshCw className="w-3 h-3" />
            Reset BMW M4 GT3 Factory Setup
          </button>
          <button
            onClick={() => engineRef.current?.resetVehicle(vehicleNode.id)}
            className="w-full h-7 rounded-[3px] bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-amber-200 text-[10.5px] font-medium flex items-center justify-center gap-1.5 transition-colors"
          >
            <RotateCcw className="w-3 h-3" />
            Repair &amp; Reset Car
          </button>
        </div>
      </>
    );
  };

  return (
    <aside className="h-full flex flex-col bg-[#13161d] border-l border-[#252b37] overflow-hidden">
      {/* Header */}
      <div className="h-8 px-2.5 bg-[#171b23] border-b border-[#222834] flex items-center justify-between shrink-0">
        <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[#cfd5df]">
          Details / Inspector
        </span>
        {selectedNode && (
          <span className="text-[9.5px] font-mono-num uppercase px-1.5 py-0.5 rounded bg-[#222836] text-amber-300">
            {selectedNode.type.replace('_', ' ')}
          </span>
        )}
      </div>

      <div className="flex-1 overflow-y-auto">
        {!selectedNode ? (
          <div className="p-4 text-center space-y-3">
            <div className="text-[11px] text-[#7a8599]">
              Select a node in the Viewport or Scene Tree to inspect properties.
            </div>
            <button
              onClick={() => engineRef.current?.selectEnvironmentNode()}
              className="h-7 px-3 rounded-[4px] bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-amber-200 text-[11px] font-medium inline-flex items-center gap-1.5"
            >
              <Sun className="w-3.5 h-3.5" />
              Edit World Environment
            </button>
          </div>
        ) : (
          <>
            {/* Node identity bar */}
            <div className="px-2.5 py-2 border-b border-[#222834] bg-[#101319] space-y-1.5">
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={selectedNode.name}
                  onChange={(e) => engineRef.current?.renameNode(selectedNode.id, e.target.value)}
                  className="flex-1 h-6 px-2 rounded-[3px] bg-[#0e1117] border border-[#252b37] focus:border-amber-500/70 text-[11.5px] font-medium text-[#eef1f5] outline-none"
                />
                <label className="flex items-center gap-1 text-[10px] text-[#9aa3b2] cursor-pointer shrink-0">
                  <input
                    type="checkbox"
                    checked={selectedNode.visible}
                    onChange={() => engineRef.current?.toggleNodeVisibility(selectedNode.id)}
                    className="accent-amber-500 w-3 h-3"
                  />
                  Vis
                </label>
              </div>
              <div className="text-[9.5px] font-mono-num text-[#5c6678] truncate">
                UUID: {selectedNode.id}
              </div>
            </div>

            {/* Transform Section (hidden for singleton WorldEnvironmentNode) */}
            {!(selectedNode instanceof WorldEnvironmentNode) && (
              <CollapsibleSection
                title="Transform"
                icon={<Move3D className="w-3 h-3" />}
                rightSlot={
                  <button
                    onClick={() => engineRef.current?.resetNodeTransform(selectedNode.id)}
                    title="Reset Transform"
                    className="p-0.5 rounded hover:bg-[#252c3a] text-[#8893a6] hover:text-amber-300"
                  >
                    <RotateCcw className="w-3 h-3" />
                  </button>
                }
              >
                {renderVec3Row(
                  'Position',
                  [selectedNode.position.x, selectedNode.position.y, selectedNode.position.z],
                  0.05,
                  (next, commit) =>
                    engineRef.current?.updateNodeTransform(selectedNode.id, 'position', next, commit),
                )}
                {renderVec3Row(
                  'Rotation',
                  selectedNode.getRotationDegrees(),
                  0.5,
                  (next, commit) =>
                    engineRef.current?.updateNodeTransform(selectedNode.id, 'rotationDeg', next, commit),
                )}
                {renderVec3Row(
                  'Scale',
                  [selectedNode.scale.x, selectedNode.scale.y, selectedNode.scale.z],
                  0.02,
                  (next, commit) =>
                    engineRef.current?.updateNodeTransform(selectedNode.id, 'scale', next, commit),
                )}
              </CollapsibleSection>
            )}

            {selectedNode instanceof MeshNode && renderMeshControls(selectedNode)}
            {selectedNode instanceof LightNode && renderLightControls(selectedNode)}
            {selectedNode instanceof CameraNode && renderCameraControls(selectedNode)}
            {selectedNode instanceof TerrainNode && renderTerrainControls(selectedNode)}
            {selectedNode instanceof TrackNode && renderTrackControls(selectedNode)}
            {selectedNode instanceof VehicleNode && renderVehicleControls(selectedNode)}
            {selectedNode instanceof WorldEnvironmentNode && environment && (
              renderEnvironmentControls(environment)
            )}
          </>
        )}
      </div>
    </aside>
  );
};
