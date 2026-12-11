import { useState } from 'react'
import { DEFAULT_MATERIAL_SPECS, MATERIALS, PRESETS } from '../utils/heatmap'

function SliderInputRow({ label, value, min, max, step, unit, onChange }) {
  return (
    <div className="space-y-0.5">
      <div className="flex items-center justify-between gap-1 text-xs">
        <span className="font-bold text-black">{label}</span>
        <div className="flex items-center gap-1">
          <input
            type="number"
            min={min}
            max={max}
            step={step}
            value={value}
            onChange={(e) => {
              const n = parseFloat(e.target.value)
              if (Number.isFinite(n)) onChange(n)
            }}
            className="w-[54px] border border-black px-1 py-0 text-right text-[11px] bg-white text-black tabular-nums"
          />
          <span className="text-[11px] text-black w-[24px]">{unit}</span>
        </div>
      </div>
      <input
        type="range"
        className="wibo-slider"
        min={min}
        max={max}
        step={step}
        value={Math.max(min, Math.min(max, Number(value) || min))}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
    </div>
  )
}

export default function ControlPanel({
  params,
  wireOverrides,
  selectedWire,
  selectedSide,
  editScope,
  onEditScopeChange,
  activePreset,
  health,
  isSimulating,
  isPlaying,
  isLoadingReplay,
  playSteps,
  onPlayStepsChange,
  frameIndex,
  totalFrames,
  onSelectPreset,
  onParamChange,
  onUpdateWireOverride,
  onTogglePlay,
}) {
  const [ctrlTab, setCtrlTab] = useState('load')
  const [showMore, setShowMore] = useState(false)

  const activeOv = wireOverrides[selectedWire] || {}
  const effectiveVal = (key) =>
    editScope === 'single' && activeOv[key] !== undefined ? activeOv[key] : params[key]

  const setField = (key, val) => {
    if (editScope === 'single') {
      onUpdateWireOverride(selectedWire, { [key]: val })
    } else {
      onParamChange(key, val)
    }
  }

  const handleMaterialPreset = (matId) => {
    const spec = DEFAULT_MATERIAL_SPECS[matId]
    if (!spec) return
    if (editScope === 'single') {
      onUpdateWireOverride(selectedWire, {
        material: matId,
        youngs_modulus_mpa: spec.youngs_modulus_mpa,
        yield_mpa: spec.yield_mpa,
        fracture_mpa: spec.fracture_mpa,
        wire_cte_ppm: spec.cte_ppm_c,
      })
    } else {
      onParamChange('material', matId)
      onParamChange('youngs_modulus_mpa', spec.youngs_modulus_mpa)
      onParamChange('yield_mpa', spec.yield_mpa)
      onParamChange('fracture_mpa', spec.fracture_mpa)
      onParamChange('wire_cte_ppm', spec.cte_ppm_c)
    }
  }

  const loadConfig = (() => {
    if (params.test_mode === 'thermal') {
      return { label: 'Thermal Shift', min: -30, max: 30, step: 1, unit: 'um' }
    }
    if (params.test_mode === 'sweep') {
      return { label: 'Sweep Force', min: -25, max: 25, step: 0.5, unit: 'mN' }
    }
    return { label: 'Pull Force', min: 0, max: 50, step: 0.5, unit: 'mN' }
  })()

  const statusText = (() => {
    if (isSimulating) return 'Running'
    if (!health) return 'Loading'
    if (health.runtime_engine === 'onnx-web') return 'ONNX Web'
    if (health.runtime_engine === 'onnx') return 'ONNX 85K'
    if (health.model_loaded) return 'WiBO PT'
    return 'Fallback'
  })()

  const curMat = effectiveVal('material')
  const curE = effectiveVal('youngs_modulus_mpa') ?? DEFAULT_MATERIAL_SPECS[curMat].youngs_modulus_mpa
  const curYield = effectiveVal('yield_mpa') ?? DEFAULT_MATERIAL_SPECS[curMat].yield_mpa
  const curFrac = effectiveVal('fracture_mpa') ?? DEFAULT_MATERIAL_SPECS[curMat].fracture_mpa
  const curCte = effectiveVal('wire_cte_ppm') ?? DEFAULT_MATERIAL_SPECS[curMat].cte_ppm_c

  const isCustomMat =
    Math.abs(curE - DEFAULT_MATERIAL_SPECS[curMat].youngs_modulus_mpa) > 1 ||
    Math.abs(curYield - DEFAULT_MATERIAL_SPECS[curMat].yield_mpa) > 0.5 ||
    Math.abs(curFrac - DEFAULT_MATERIAL_SPECS[curMat].fracture_mpa) > 0.5 ||
    Math.abs(curCte - DEFAULT_MATERIAL_SPECS[curMat].cte_ppm_c) > 0.05

  const curLoad = effectiveVal('load_magnitude')
  const curHeight = effectiveVal('loop_height_mm')
  const curSpan = effectiveVal('span_mm')
  const curDiam = effectiveVal('wire_diameter_um')
  const curHaz = effectiveVal('haz_weakness')
  const curHook = effectiveVal('hook_position')

  return (
    <aside className="fixed top-3 left-3 z-20 w-[262px] max-h-[calc(100vh-1.5rem)] overflow-y-auto wibo-scroll border border-black bg-white p-3 space-y-2.5 text-black">
      {/* Header */}
      <div className="flex items-center justify-between">
        <h1 className="text-base font-bold m-0 text-black">WiBOnet</h1>
        <span className="border border-black px-1.5 py-0.5 text-[11px] font-bold bg-white text-black">
          {statusText}
        </span>
      </div>

      {/* Presets */}
      <div className="border-t border-black pt-2 space-y-1.5">
        <div className="text-xs font-bold text-black">Presets</div>
        <div className="grid grid-cols-3 gap-1.5">
          {PRESETS.map((preset) => {
            const isActive = activePreset === preset.id
            return (
              <button
                key={preset.id}
                type="button"
                title={preset.label}
                onClick={() => onSelectPreset(preset)}
                className={`px-1.5 py-1 text-xs border border-black cursor-pointer ${
                  isActive
                    ? 'bg-black text-white font-bold'
                    : 'bg-white text-black hover:bg-[#eeeeee]'
                }`}
              >
                {preset.shortLabel}
              </button>
            )
          })}
        </div>
      </div>

      {/* Scope Switcher */}
      <div className="border-t border-black pt-2 flex items-center justify-between">
        <span className="text-xs font-bold text-black">Target</span>
        <div className="flex border border-black">
          <button
            type="button"
            onClick={() => onEditScopeChange('all')}
            className={`px-2 py-0.5 text-[11px] cursor-pointer ${
              editScope === 'all' ? 'bg-black text-white font-bold' : 'bg-white text-black hover:bg-[#eeeeee]'
            }`}
          >
            All
          </button>
          <button
            type="button"
            onClick={() => onEditScopeChange('single')}
            className={`px-2 py-0.5 text-[11px] border-l border-black cursor-pointer ${
              editScope === 'single' ? 'bg-black text-white font-bold' : 'bg-white text-black hover:bg-[#eeeeee]'
            }`}
          >
            W{selectedWire + 1} ({selectedSide})
          </button>
        </div>
      </div>

      {/* Control Category Tabs */}
      <div className="grid grid-cols-3 border border-black">
        {[
          { id: 'load', label: 'Load' },
          { id: 'material', label: 'Material' },
          { id: 'aging', label: 'Aging' },
        ].map((t, i) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setCtrlTab(t.id)}
            className={`py-1 text-xs cursor-pointer ${i > 0 ? 'border-l border-black' : ''} ${
              ctrlTab === t.id ? 'bg-black text-white font-bold' : 'bg-white text-black hover:bg-[#eeeeee]'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Tab 1: Load & Wire Geometry */}
      {ctrlTab === 'load' && (
        <div className="space-y-2 pt-0.5">
          <SliderInputRow
            label={loadConfig.label}
            value={curLoad}
            min={loadConfig.min}
            max={loadConfig.max}
            step={loadConfig.step}
            unit={loadConfig.unit}
            onChange={(v) => setField('load_magnitude', v)}
          />
          <SliderInputRow
            label="Loop Height"
            value={Number(curHeight).toFixed(2)}
            min={0.18}
            max={0.85}
            step={0.01}
            unit="mm"
            onChange={(v) => setField('loop_height_mm', v)}
          />
          <SliderInputRow
            label="Loop Span"
            value={Number(curSpan).toFixed(2)}
            min={1.0}
            max={3.2}
            step={0.05}
            unit="mm"
            onChange={(v) => setField('span_mm', v)}
          />
          <SliderInputRow
            label="Wire Width"
            value={curDiam}
            min={15}
            max={50}
            step={1}
            unit="um"
            onChange={(v) => setField('wire_diameter_um', v)}
          />
          <SliderInputRow
            label="HAZ Weakness"
            value={Number(curHaz).toFixed(2)}
            min={0.4}
            max={1.0}
            step={0.02}
            unit="x"
            onChange={(v) => setField('haz_weakness', v)}
          />

          <div className="border-t border-black pt-1.5">
            <button
              type="button"
              onClick={() => setShowMore((prev) => !prev)}
              className="w-full flex items-center justify-between text-xs font-bold text-black hover:bg-[#eeeeee] px-1 py-0.5 cursor-pointer"
            >
              <span>More geometry</span>
              <span>{showMore ? '-' : '+'}</span>
            </button>
            {showMore && (
              <div className="space-y-2 pt-2">
                {params.test_mode === 'pull' && (
                  <SliderInputRow
                    label="Hook Node"
                    value={curHook}
                    min={20}
                    max={44}
                    step={1}
                    unit="idx"
                    onChange={(v) => setField('hook_position', Math.round(v))}
                  />
                )}
                <SliderInputRow
                  label="Solver Steps"
                  value={params.num_steps}
                  min={10}
                  max={40}
                  step={1}
                  unit="it"
                  onChange={(v) => onParamChange('num_steps', Math.round(v))}
                />
              </div>
            )}
          </div>
        </div>
      )}

      {/* Tab 2: Material + Custom User Values */}
      {ctrlTab === 'material' && (
        <div className="space-y-2 pt-0.5">
          <div className="grid grid-cols-4 gap-1">
            {MATERIALS.map((mat) => {
              const selected = !isCustomMat && curMat === mat.id
              return (
                <button
                  key={mat.id}
                  type="button"
                  title={mat.full}
                  onClick={() => handleMaterialPreset(mat.id)}
                  className={`py-1 text-xs border border-black cursor-pointer ${
                    selected
                      ? 'bg-black text-white font-bold'
                      : 'bg-white text-black hover:bg-[#eeeeee]'
                  }`}
                >
                  {mat.symbol}
                </button>
              )
            })}
            <span
              className={`py-1 text-center text-[11px] border border-black ${
                isCustomMat ? 'bg-black text-white font-bold' : 'bg-[#f4f4f4] text-black'
              }`}
            >
              Custom
            </span>
          </div>

          <div className="grid grid-cols-2 gap-1.5 text-xs">
            <label className="space-y-0.5">
              <span className="text-[11px] font-bold block">Young E (GPa)</span>
              <input
                type="number"
                step="1"
                min="20"
                max="350"
                value={Math.round(curE / 1000)}
                onChange={(e) => {
                  const g = parseFloat(e.target.value)
                  if (Number.isFinite(g)) setField('youngs_modulus_mpa', Math.max(10000, Math.min(400000, g * 1000)))
                }}
                className="w-full border border-black px-1.5 py-0.5 bg-white text-black tabular-nums"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-[11px] font-bold block">Yield (MPa)</span>
              <input
                type="number"
                step="5"
                min="30"
                max="1200"
                value={Math.round(curYield)}
                onChange={(e) => {
                  const v = parseFloat(e.target.value)
                  if (Number.isFinite(v)) setField('yield_mpa', Math.max(20, Math.min(1500, v)))
                }}
                className="w-full border border-black px-1.5 py-0.5 bg-white text-black tabular-nums"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-[11px] font-bold block">Fracture (MPa)</span>
              <input
                type="number"
                step="10"
                min="80"
                max="2000"
                value={Math.round(curFrac)}
                onChange={(e) => {
                  const v = parseFloat(e.target.value)
                  if (Number.isFinite(v)) setField('fracture_mpa', Math.max(50, Math.min(2500, v)))
                }}
                className="w-full border border-black px-1.5 py-0.5 bg-white text-black tabular-nums"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-[11px] font-bold block">CTE (ppm/C)</span>
              <input
                type="number"
                step="0.2"
                min="2"
                max="40"
                value={curCte}
                onChange={(e) => {
                  const v = parseFloat(e.target.value)
                  if (Number.isFinite(v)) setField('wire_cte_ppm', Math.max(1, Math.min(50, v)))
                }}
                className="w-full border border-black px-1.5 py-0.5 bg-white text-black tabular-nums"
              />
            </label>
          </div>
          <SliderInputRow
            label="Wire Width"
            value={curDiam}
            min={15}
            max={50}
            step={1}
            unit="um"
            onChange={(v) => setField('wire_diameter_um', v)}
          />
        </div>
      )}

      {/* Tab 3: Epoxy EMC + Multi-Year Aging Simulation */}
      {ctrlTab === 'aging' && (
        <div className="space-y-2 pt-0.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-black">Epoxy EMC</span>
            <button
              type="button"
              onClick={() => onParamChange('epoxy_enabled', !params.epoxy_enabled)}
              className={`px-2.5 py-0.5 border border-black text-xs cursor-pointer ${
                params.epoxy_enabled
                  ? 'bg-black text-white font-bold'
                  : 'bg-white text-black hover:bg-[#eeeeee]'
              }`}
            >
              {params.epoxy_enabled ? 'Encapsulated' : 'Bare Wire'}
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5 text-xs">
            <label className="space-y-0.5">
              <span className="text-[11px] font-bold block">Epoxy E (GPa)</span>
              <input
                type="number"
                step="0.5"
                min="2"
                max="40"
                value={params.epoxy_modulus_gpa}
                onChange={(e) => {
                  const v = parseFloat(e.target.value)
                  if (Number.isFinite(v)) onParamChange('epoxy_modulus_gpa', Math.max(1, Math.min(45, v)))
                }}
                className="w-full border border-black px-1.5 py-0.5 bg-white text-black tabular-nums"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-[11px] font-bold block">Epoxy CTE</span>
              <input
                type="number"
                step="0.5"
                min="4"
                max="35"
                value={params.epoxy_cte_ppm}
                onChange={(e) => {
                  const v = parseFloat(e.target.value)
                  if (Number.isFinite(v)) onParamChange('epoxy_cte_ppm', Math.max(2, Math.min(40, v)))
                }}
                className="w-full border border-black px-1.5 py-0.5 bg-white text-black tabular-nums"
              />
            </label>
          </div>

          <SliderInputRow
            label="Service Years"
            value={params.service_years}
            min={0}
            max={20}
            step={0.5}
            unit="yr"
            onChange={(v) => onParamChange('service_years', Math.max(0, Math.min(25, v)))}
          />
          <SliderInputRow
            label="Temp Swing"
            value={params.delta_temp_c}
            min={20}
            max={180}
            step={5}
            unit="C"
            onChange={(v) => onParamChange('delta_temp_c', Math.max(10, Math.min(200, v)))}
          />
          <SliderInputRow
            label="Cycles / Day"
            value={params.cycles_per_day}
            min={0.5}
            max={12}
            step={0.5}
            unit="/d"
            onChange={(v) => onParamChange('cycles_per_day', Math.max(0.1, Math.min(24, v)))}
          />
        </div>
      )}

      {/* Play / Pause Step Replay with Configurable Play Steps */}
      <div className="border-t border-black pt-2 space-y-1.5">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onTogglePlay}
            disabled={isLoadingReplay}
            className="px-2.5 py-1 border border-black bg-white text-xs font-bold text-black hover:bg-[#eeeeee] disabled:opacity-40 cursor-pointer shrink-0"
          >
            {isLoadingReplay ? 'Loading' : isPlaying ? 'Pause' : 'Play'}
          </button>
          <input
            type="number"
            min="5"
            max="40"
            step="1"
            title="Play steps"
            value={playSteps}
            onChange={(e) => {
              const v = parseInt(e.target.value, 10)
              if (Number.isFinite(v)) onPlayStepsChange(Math.max(5, Math.min(40, v)))
            }}
            className="w-[42px] border border-black px-1 py-0.5 text-center text-[11px] bg-white text-black tabular-nums"
          />
          <span className="text-[11px] text-black">st</span>
          <span className="ml-auto text-[11px] text-black tabular-nums">
            {frameIndex} / {Math.max(0, totalFrames - 1)}
          </span>
        </div>
        <div className="w-full h-2 border border-black bg-white">
          <div
            className="h-full bg-black"
            style={{
              width:
                totalFrames > 1
                  ? `${Math.min(100, (frameIndex / (totalFrames - 1)) * 100)}%`
                  : '0%',
            }}
          />
        </div>
      </div>
    </aside>
  )
}
