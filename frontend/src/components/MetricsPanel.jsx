import { useMemo, useState } from 'react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

const STATUS_BADGE = {
  Safe: 'bg-white text-black border-black',
  'Yield Warning': 'bg-[#eeeeee] text-black border-black',
  'Fracture Risk': 'bg-black text-white border-black',
}

export default function MetricsPanel({
  simData,
  params,
  selectedWire,
  onSelectWire,
  metricMode,
  onExportJson,
}) {
  const [showCharts, setShowCharts] = useState(false)

  const wires = simData?.wires || []
  const activeWire = wires.find((w) => w.index === selectedWire) || wires[0] || simData

  const profileData = useMemo(() => {
    if (!activeWire) return []
    const isStress = metricMode === 'stress'
    const arr = isStress ? activeWire.node_stresses_mpa : activeWire.node_strains
    return (arr || []).map((val, idx) => ({
      node: idx,
      value: Number(val.toFixed(3)),
    }))
  }, [activeWire, metricMode])

  const energyData = useMemo(() => {
    if (!activeWire?.energy_history) return []
    return activeWire.energy_history.map((e, idx) => ({
      step: idx,
      energy: Number(e.toFixed(4)),
    }))
  }, [activeWire])

  const agingData = useMemo(() => {
    if (!activeWire?.aging_curve) return []
    return activeWire.aging_curve
  }, [activeWire])

  const statusClass =
    STATUS_BADGE[activeWire?.safety_status] || 'bg-white text-black border-black'

  const statusLabel = (() => {
    if (!activeWire) return 'Ready'
    if (activeWire.safety_status === 'Yield Warning') return 'Warning'
    if (activeWire.safety_status === 'Fracture Risk') return 'Fracture'
    return 'Safe'
  })()

  const batchSize = simData?.batch_size || wires.length || 1
  const remLife = activeWire?.remaining_life_pct ?? 100.0

  return (
    <section className="pointer-events-auto border border-black bg-white p-2.5 space-y-2 text-black overflow-y-auto max-h-[52%] wibo-scroll">
      {/* Top Status & Parallel Compute Timing */}
      <div className="flex items-center justify-between gap-2">
        <span className={`inline-block px-2 py-0.5 border text-xs font-bold ${statusClass}`}>
          {statusLabel}
        </span>
        <span className="text-xs text-black tabular-nums">
          {simData
            ? `${batchSize}w | ${simData.runtime_ms.toFixed(0)} ms (${simData.ms_per_wire.toFixed(0)}/w)`
            : '0 ms'}
        </span>
      </div>

      {/* Selected Wire Switcher */}
      <div className="border-t border-black pt-1.5 flex items-center justify-between gap-1">
        <span className="text-xs font-bold text-black tabular-nums">
          Wire {selectedWire + 1} / {batchSize} ({activeWire?.side || 'E'})
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => onSelectWire(Math.max(0, selectedWire - 1))}
            disabled={selectedWire <= 0}
            className="px-2 py-0.5 border border-black bg-white text-xs text-black hover:bg-[#eeeeee] disabled:opacity-40 cursor-pointer"
          >
            &lt;
          </button>
          <button
            type="button"
            onClick={() => onSelectWire(Math.min(batchSize - 1, selectedWire + 1))}
            disabled={selectedWire >= batchSize - 1}
            className="px-2 py-0.5 border border-black bg-white text-xs text-black hover:bg-[#eeeeee] disabled:opacity-40 cursor-pointer"
          >
            &gt;
          </button>
          <button
            type="button"
            title="Jump to highest-stress wire"
            onClick={() => {
              if (simData?.ic_critical_wire !== undefined) {
                onSelectWire(simData.ic_critical_wire)
              }
            }}
            className="px-2 py-0.5 border border-black bg-white text-[11px] font-bold text-black hover:bg-[#eeeeee] cursor-pointer"
          >
            Peak
          </button>
        </div>
      </div>

      {/* 4 High-Contrast Values */}
      <div className="grid grid-cols-2 gap-1.5 border-t border-black pt-1.5">
        <div className="border border-black bg-white px-2 py-1">
          <div className="text-[10px] text-black">Peak Stress</div>
          <div className="text-sm font-bold text-black tabular-nums leading-tight">
            {activeWire ? activeWire.max_stress_mpa.toFixed(1) : '0.0'}{' '}
            <span className="text-[11px] font-normal">MPa</span>
          </div>
        </div>
        <div className="border border-black bg-white px-2 py-1">
          <div className="text-[10px] text-black">Peak Strain</div>
          <div className="text-sm font-bold text-black tabular-nums leading-tight">
            {activeWire ? activeWire.max_strain_pct.toFixed(2) : '0.00'}{' '}
            <span className="text-[11px] font-normal">%</span>
          </div>
        </div>
        <div className="border border-black bg-white px-2 py-1">
          <div className="text-[10px] text-black">Danger Zone</div>
          <div className="text-xs font-bold text-black truncate">
            {activeWire ? activeWire.critical_zone : 'Ball Neck / HAZ'}
          </div>
        </div>
        <div className="border border-black bg-white px-2 py-1">
          <div className="text-[10px] text-black">Life @ {params.service_years}y</div>
          <div className="text-sm font-bold text-black tabular-nums leading-tight">
            {remLife.toFixed(1)} <span className="text-[11px] font-normal">%</span>
          </div>
        </div>
      </div>

      {/* Action Buttons */}
      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          onClick={() => setShowCharts((prev) => !prev)}
          className={`px-2 py-1 border border-black text-xs cursor-pointer ${
            showCharts
              ? 'bg-black text-white font-bold'
              : 'bg-white text-black hover:bg-[#eeeeee]'
          }`}
        >
          {showCharts ? 'Hide charts' : 'Show charts'}
        </button>
        <button
          type="button"
          onClick={onExportJson}
          disabled={!simData}
          className="px-2 py-1 border border-black bg-white text-xs text-black hover:bg-[#eeeeee] disabled:opacity-40 cursor-pointer"
        >
          Export JSON
        </button>
      </div>

      {/* Expandable Charts */}
      {showCharts && activeWire && (
        <div className="space-y-2 pt-1.5 border-t border-black">
          <div className="border border-black bg-white p-1.5 space-y-1">
            <div className="flex items-center justify-between text-[10px] font-bold text-black">
              <span>{metricMode === 'stress' ? 'Stress Profile (MPa)' : 'Strain Profile (%)'}</span>
              <span>HAZ 2-8</span>
            </div>
            <div className="h-[92px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={profileData} margin={{ top: 4, right: 4, left: -24, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="2 2" stroke="#cccccc" />
                  <XAxis dataKey="node" tick={{ fontSize: 9, fill: '#000000' }} />
                  <YAxis tick={{ fontSize: 9, fill: '#000000' }} />
                  <Tooltip
                    contentStyle={{
                      fontSize: '10px',
                      borderRadius: '0px',
                      borderColor: '#000000',
                      color: '#000000',
                    }}
                  />
                  <ReferenceArea x1={2} x2={8} fill="#000000" fillOpacity={0.1} />
                  <Area
                    type="monotone"
                    dataKey="value"
                    stroke="#000000"
                    strokeWidth={1.4}
                    fill="#000000"
                    fillOpacity={0.08}
                    isAnimationActive={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="border border-black bg-white p-1.5 space-y-1">
            <div className="flex items-center justify-between text-[10px] font-bold text-black">
              <span>Over-the-Year Strain &amp; Life</span>
              <span>0-{Math.max(10, Math.ceil(params.service_years))} yr</span>
            </div>
            <div className="h-[92px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={agingData} margin={{ top: 4, right: 4, left: -24, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="2 2" stroke="#cccccc" />
                  <XAxis dataKey="year" tick={{ fontSize: 9, fill: '#000000' }} />
                  <YAxis yAxisId="left" tick={{ fontSize: 9, fill: '#000000' }} />
                  <YAxis yAxisId="right" orientation="right" domain={[0, 100]} hide />
                  <Tooltip
                    contentStyle={{
                      fontSize: '10px',
                      borderRadius: '0px',
                      borderColor: '#000000',
                      color: '#000000',
                    }}
                  />
                  <Line
                    yAxisId="left"
                    type="monotone"
                    dataKey="strain_pct"
                    name="Strain %"
                    stroke="#000000"
                    strokeWidth={1.5}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="remaining_life_pct"
                    name="Life %"
                    stroke="#888888"
                    strokeDasharray="3 2"
                    strokeWidth={1.4}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="border border-black bg-white p-1.5 space-y-1">
            <div className="flex items-center justify-between text-[10px] font-bold text-black">
              <span>Energy Convergence (uJ)</span>
              <span className="tabular-nums font-normal">{Math.max(0, energyData.length - 1)} steps</span>
            </div>
            <div className="h-[88px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={energyData} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="2 2" stroke="#cccccc" />
                  <XAxis dataKey="step" tick={{ fontSize: 9, fill: '#000000' }} />
                  <YAxis tick={{ fontSize: 9, fill: '#000000' }} domain={['auto', 'auto']} />
                  <Tooltip
                    contentStyle={{
                      fontSize: '10px',
                      borderRadius: '0px',
                      borderColor: '#000000',
                      color: '#000000',
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="energy"
                    stroke="#000000"
                    strokeWidth={1.4}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </section>
  )
}
