import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import ColorLegend from './components/ColorLegend'
import ControlPanel from './components/ControlPanel'
import ICConfigIsland from './components/ICConfigIsland'
import MetricsPanel from './components/MetricsPanel'
import WireScene from './components/WireScene'
import { initBrowserSolver, simulateInBrowser } from './utils/browserSolver'
import { buildInstantDisplayWires, PRESETS } from './utils/heatmap'

function countTotalWires(params) {
  if (params.sides) {
    return Object.values(params.sides).reduce(
      (acc, sc) => acc + (sc.enabled ? Math.max(0, sc.count || 0) : 0),
      0
    )
  }
  return params.num_wires || 1
}

export default function App() {
  const [params, setParams] = useState(PRESETS[0].params)
  const [wireOverrides, setWireOverrides] = useState({})
  const [selectedWire, setSelectedWire] = useState(0)
  const [editScope, setEditScope] = useState('all')
  const [activePreset, setActivePreset] = useState(PRESETS[0].id)
  const [metricMode, setMetricMode] = useState('stress')
  const [health, setHealth] = useState(null)
  const [simData, setSimData] = useState(null)
  const [isSimulating, setIsSimulating] = useState(false)
  const [isLoadingReplay, setIsLoadingReplay] = useState(false)
  const [loadingLabel, setLoadingLabel] = useState('Loading stress')
  const [loadingProgress, setLoadingProgress] = useState(0)
  const [playSteps, setPlaySteps] = useState(20)
  const [isDragging, setIsDragging] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')
  const [frameFloat, setFrameFloat] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)

  const sceneRef = useRef(null)
  const abortRef = useRef(null)
  const reqIdRef = useRef(0)
  const isFirstRunRef = useRef(true)
  const replayKeyRef = useRef('')
  const runtimeModeRef = useRef('detecting')
  const readyPromiseRef = useRef(null)

  useEffect(() => {
    const isGithubOrFile =
      window.location.hostname.endsWith('github.io') || window.location.protocol === 'file:'
    const forceBrowser = !import.meta.env.DEV && !window.location.search.includes('backend=1')

    readyPromiseRef.current = (async () => {
      if (!isGithubOrFile && !forceBrowser) {
        try {
          const ctrl = new AbortController()
          const tid = setTimeout(() => ctrl.abort(), 1000)
          const res = await fetch('/api/health', { signal: ctrl.signal })
          clearTimeout(tid)
          if (res.ok) {
            const data = await res.json()
            if (data && data.status === 'ok') {
              runtimeModeRef.current = 'backend'
              setHealth(data)
              return 'backend'
            }
          }
        } catch {
          // Local backend unavailable, use in-browser ONNX Runtime Web solver
        }
      }

      runtimeModeRef.current = 'browser'
      const browserHealth = await initBrowserSolver()
      setHealth(browserHealth)
      return 'browser'
    })()
  }, [])

  // Smooth visual progress ramp when solving on backend API
  const activeLoading = isSimulating || isLoadingReplay
  useEffect(() => {
    if (!activeLoading) return undefined
    setLoadingProgress(14)
    if (runtimeModeRef.current === 'browser') return undefined
    const timer = setInterval(() => {
      setLoadingProgress((p) => (p < 90 ? Math.min(92, p + (94 - p) * 0.16) : p))
    }, 110)
    return () => clearInterval(timer)
  }, [activeLoading])

  const runSimulation = useCallback(async (nextParams, nextOverrides, opts = {}) => {
    const returnAll = Boolean(opts.returnAllFrames)
    const stepsToRun = opts.numSteps ?? nextParams.num_steps ?? 10
    const autoPlay = Boolean(opts.autoPlay)

    if (abortRef.current) {
      abortRef.current.abort()
    }
    const controller = new AbortController()
    abortRef.current = controller
    const myReqId = ++reqIdRef.current

    if (returnAll) {
      setIsLoadingReplay(true)
      setLoadingLabel(`Loading play (${stepsToRun} steps)`)
    } else {
      setIsSimulating(true)
      setLoadingLabel('Loading stress')
    }
    setErrorMsg('')

    const maxCount = Math.max(1, countTotalWires(nextParams))
    const overrideList = Object.entries(nextOverrides)
      .map(([idxStr, ov]) => ({ index: Number(idxStr), ...ov }))
      .filter((ov) => ov.index >= 0 && ov.index < maxCount)

    const currentKey = JSON.stringify({ nextParams, overrideList, stepsToRun })
    const simPayload = {
      ...nextParams,
      num_steps: stepsToRun,
      num_wires: maxCount,
      wire_overrides: overrideList.length > 0 ? overrideList : null,
      return_all_frames: returnAll,
    }

    try {
      const mode = readyPromiseRef.current ? await readyPromiseRef.current : runtimeModeRef.current
      if (controller.signal.aborted || myReqId !== reqIdRef.current) return

      let data = null
      if (mode === 'backend') {
        const res = await fetch('/api/simulate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(simPayload),
          signal: controller.signal,
        })
        if (res.status === 409) return
        if (!res.ok) {
          throw new Error(`Simulation failed (${res.status})`)
        }
        data = await res.json()
      } else {
        data = await simulateInBrowser(simPayload, {
          signal: controller.signal,
          onProgress: (pct) => {
            if (myReqId === reqIdRef.current) {
              setLoadingProgress(pct)
            }
          },
        })
      }

      if (myReqId === reqIdRef.current && data) {
        setLoadingProgress(100)
        setSimData(data)
        if (returnAll) {
          replayKeyRef.current = currentKey
        } else {
          replayKeyRef.current = ''
        }
        if (autoPlay && (data.step_frames?.length || 0) > 1) {
          setFrameFloat(0)
          setIsPlaying(true)
        } else {
          setIsPlaying(false)
          setFrameFloat(Math.max(0, (data.step_frames?.length || 1) - 1))
        }
        setSelectedWire((sw) => Math.min(sw, Math.max(0, (data.wires?.length || 1) - 1)))
      }
    } catch (err) {
      if (err.name !== 'AbortError' && myReqId === reqIdRef.current) {
        setErrorMsg('Solver error while computing wirebond deformation')
      }
    } finally {
      if (myReqId === reqIdRef.current) {
        setIsSimulating(false)
        setIsLoadingReplay(false)
      }
    }
  }, [])

  // Debounce physics AFTER user finishes interacting so 3D/2D view updates immediately first
  useEffect(() => {
    if (isDragging) return undefined
    const delay = isFirstRunRef.current ? 0 : 320
    isFirstRunRef.current = false
    const timer = setTimeout(() => {
      runSimulation(params, wireOverrides, { returnAllFrames: false })
    }, delay)
    return () => clearTimeout(timer)
  }, [params, wireOverrides, isDragging, runSimulation])

  // Smooth 60fps step interpolation playback
  useEffect(() => {
    const total = simData?.step_frames?.length || 0
    if (!isPlaying || total <= 1) return undefined

    let rafId = 0
    let lastTime = performance.now()
    const framesPerSec = Math.max(10, total / 1.4)

    const tick = (now) => {
      const dt = (now - lastTime) / 1000
      lastTime = now
      setFrameFloat((prev) => {
        const next = prev + dt * framesPerSec
        if (next >= total - 1) {
          setIsPlaying(false)
          return total - 1
        }
        return next
      })
      rafId = requestAnimationFrame(tick)
    }

    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [isPlaying, simData])

  const handleSelectPreset = (preset) => {
    setActivePreset(preset.id)
    setParams(JSON.parse(JSON.stringify(preset.params)))
    setWireOverrides({})
    setSelectedWire(0)
    setEditScope('all')
    setIsPlaying(false)
  }

  const handleParamChange = (key, val) => {
    setActivePreset(null)
    setIsPlaying(false)
    setParams((prev) => {
      const next = { ...prev, [key]: val }
      const total = Math.max(1, countTotalWires(next))
      setSelectedWire((sw) => Math.min(sw, total - 1))
      return next
    })
  }

  const handleSelectWire = useCallback((idx, switchToSingle = false) => {
    setSelectedWire(idx)
    if (switchToSingle) {
      setEditScope('single')
    }
  }, [])

  const handleApplyLayoutPreset = (kind) => {
    setActivePreset(null)
    setWireOverrides({})
    setSelectedWire(0)
    setIsPlaying(false)
    if (kind === 'one') {
      setParams((prev) => ({
        ...prev,
        sides: {
          N: { enabled: false, count: 0, pitch_mm: 0.30 },
          E: { enabled: true, count: 1, pitch_mm: 0.30 },
          S: { enabled: false, count: 0, pitch_mm: 0.30 },
          W: { enabled: false, count: 0, pitch_mm: 0.30 },
        },
      }))
    } else {
      setParams((prev) => ({
        ...prev,
        sides: {
          N: { enabled: true, count: 3, pitch_mm: 0.30 },
          E: { enabled: true, count: 3, pitch_mm: 0.30 },
          S: { enabled: true, count: 3, pitch_mm: 0.30 },
          W: { enabled: true, count: 3, pitch_mm: 0.30 },
        },
      }))
    }
  }

  const handleUpdateWireOverride = useCallback((wireIndex, patch) => {
    setActivePreset(null)
    setIsPlaying(false)
    setWireOverrides((prev) => ({
      ...prev,
      [wireIndex]: { ...(prev[wireIndex] || {}), ...patch },
    }))
  }, [])

  const handleResetOverrides = () => {
    setWireOverrides({})
  }

  const handleTogglePlay = () => {
    if (isPlaying) {
      setIsPlaying(false)
      return
    }
    const maxCount = Math.max(1, countTotalWires(params))
    const overrideList = Object.entries(wireOverrides)
      .map(([idxStr, ov]) => ({ index: Number(idxStr), ...ov }))
      .filter((ov) => ov.index >= 0 && ov.index < maxCount)
    const targetKey = JSON.stringify({ nextParams: params, overrideList, stepsToRun: playSteps })

    if (simData?.has_full_replay && replayKeyRef.current === targetKey && (simData.step_frames?.length || 0) > 1) {
      if (frameFloat >= simData.step_frames.length - 1.01) {
        setFrameFloat(0)
      }
      setIsPlaying(true)
      return
    }

    runSimulation(params, wireOverrides, {
      returnAllFrames: true,
      numSteps: playSteps,
      autoPlay: true,
    })
  }

  const handleExportJson = () => {
    if (!simData) return
    const payload = {
      params,
      wireOverrides,
      result: simData,
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `wibonet_${simData.batch_size}w_${params.material.toLowerCase()}_${params.test_mode}.json`
    link.click()
    URL.revokeObjectURL(url)
  }

  // Instant 0ms local display wires so view changes FIRST before background physics settles
  const displayWires = useMemo(
    () => buildInstantDisplayWires(params, wireOverrides, simData),
    [params, wireOverrides, simData]
  )

  const displaySimData = useMemo(
    () => (simData ? { ...simData, wires: displayWires } : { wires: displayWires }),
    [simData, displayWires]
  )

  const totalFrames = simData?.step_frames?.length || 0
  const frameIndex = Math.round(frameFloat)
  const selectedWireObj = displayWires.find((w) => w.index === selectedWire) || displayWires[0]

  const { minVal, maxVal } = useMemo(() => {
    if (displayWires.length === 0) return { minVal: 0, maxVal: 0 }
    let lo = Infinity
    let hi = -Infinity
    const isStress = metricMode === 'stress'
    for (const w of displayWires) {
      const frameArr = isStress ? w.frame_stresses_mpa : w.frame_strains
      const arr =
        frameArr && frameArr.length > 0
          ? frameArr[Math.min(frameIndex, frameArr.length - 1)]
          : isStress
          ? w.node_stresses_mpa
          : w.node_strains
      for (const v of arr || []) {
        if (v < lo) lo = v
        if (v > hi) hi = v
      }
    }
    if (!Number.isFinite(lo)) return { minVal: 0, maxVal: 0 }
    return { minVal: lo, maxVal: hi }
  }, [displayWires, frameIndex, metricMode])

  return (
    <main className="relative w-screen h-screen overflow-hidden bg-white select-none">
      {/* Full-Screen 3D IC Visualizer (updates instantaneously in 0ms) */}
      <WireScene
        ref={sceneRef}
        simData={displaySimData}
        params={params}
        wireOverrides={wireOverrides}
        selectedWire={selectedWire}
        onSelectWire={handleSelectWire}
        onUpdateWireOverride={handleUpdateWireOverride}
        onDragChange={setIsDragging}
        frameFloat={frameFloat}
        metricMode={metricMode}
      />

      {/* Island 1 (Left): Controls */}
      <ControlPanel
        params={params}
        wireOverrides={wireOverrides}
        selectedWire={selectedWire}
        selectedSide={selectedWireObj?.side || 'E'}
        editScope={editScope}
        onEditScopeChange={setEditScope}
        activePreset={activePreset}
        health={health}
        isSimulating={isSimulating}
        isPlaying={isPlaying}
        isLoadingReplay={isLoadingReplay}
        playSteps={playSteps}
        onPlayStepsChange={setPlaySteps}
        frameIndex={frameIndex}
        totalFrames={totalFrames}
        onSelectPreset={handleSelectPreset}
        onParamChange={handleParamChange}
        onUpdateWireOverride={handleUpdateWireOverride}
        onTogglePlay={handleTogglePlay}
      />

      {/* Right Column: Two Separated Floating Islands */}
      <div className="fixed top-3 right-3 bottom-3 z-20 w-[316px] flex flex-col gap-2.5 pointer-events-none">
        {/* Island 2 (Top-Right): Values, Status & Charts */}
        <MetricsPanel
          simData={simData}
          params={params}
          selectedWire={selectedWire}
          onSelectWire={handleSelectWire}
          metricMode={metricMode}
          onExportJson={handleExportJson}
        />

        {/* Island 3 (Lower-Right): IC View, 4-Side 2D Box & IC Size */}
        <ICConfigIsland
          wires={displayWires}
          params={params}
          wireOverrides={wireOverrides}
          selectedWire={selectedWire}
          metricMode={metricMode}
          onSelectWire={handleSelectWire}
          onUpdateWireOverride={handleUpdateWireOverride}
          onResetOverrides={handleResetOverrides}
          onParamChange={handleParamChange}
          onApplyLayoutPreset={handleApplyLayoutPreset}
          onDragChange={setIsDragging}
        />
      </div>

      {/* Bottom Legend, Loading Progress Bar & View Toggle */}
      <ColorLegend
        metricMode={metricMode}
        onMetricModeChange={setMetricMode}
        onResetView={() => sceneRef.current?.resetView()}
        minVal={minVal}
        maxVal={maxVal}
        isLoading={activeLoading}
        loadingLabel={loadingLabel}
        loadingProgress={loadingProgress}
      />

      {errorMsg && (
        <div className="fixed top-3 left-1/2 -translate-x-1/2 z-30 border border-black bg-white px-3 py-1 text-xs font-bold text-black">
          {errorMsg}
        </div>
      )}
    </main>
  )
}
