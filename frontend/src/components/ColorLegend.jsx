import { HEATMAP_CSS_GRADIENT } from '../utils/heatmap'

export default function ColorLegend({
  metricMode,
  onMetricModeChange,
  onResetView,
  minVal,
  maxVal,
  isLoading,
  loadingLabel,
  loadingProgress,
}) {
  const unit = metricMode === 'stress' ? 'MPa' : '%'
  const decimals = metricMode === 'stress' ? 1 : 2
  const midVal = (minVal + maxVal) * 0.5
  const pct = Math.max(0, Math.min(100, Math.round(loadingProgress || 0)))

  return (
    <div className="fixed bottom-3 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center gap-1.5 pointer-events-none">
      {/* Loading Progress Bar directly above Stress / Strain / Reset view */}
      {isLoading && (
        <div className="pointer-events-auto w-[300px] border border-black bg-white px-2.5 py-1.5 space-y-1">
          <div className="flex items-center justify-between text-[11px] font-bold text-black tabular-nums">
            <span>{loadingLabel || 'Loading stress'}</span>
            <span>{pct}%</span>
          </div>
          <div className="w-full h-2 border border-black bg-white">
            <div
              className="h-full bg-black transition-all duration-100"
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>
      )}

      {/* Mode Toggle + Reset View */}
      <div className="pointer-events-auto flex items-center border border-black bg-white">
        <button
          type="button"
          onClick={() => onMetricModeChange('stress')}
          className={`px-3 py-1 text-xs cursor-pointer ${
            metricMode === 'stress'
              ? 'bg-black text-white font-bold'
              : 'bg-white text-black hover:bg-[#eeeeee]'
          }`}
        >
          Stress (MPa)
        </button>
        <button
          type="button"
          onClick={() => onMetricModeChange('strain')}
          className={`px-3 py-1 text-xs border-l border-black cursor-pointer ${
            metricMode === 'strain'
              ? 'bg-black text-white font-bold'
              : 'bg-white text-black hover:bg-[#eeeeee]'
          }`}
        >
          Strain (%)
        </button>
        <button
          type="button"
          title="Reset View"
          aria-label="Reset View"
          onClick={onResetView}
          className="px-3 py-1 text-xs border-l border-black bg-white text-black hover:bg-[#eeeeee] cursor-pointer"
        >
          Reset view
        </button>
      </div>

      {/* Horizontal Color Bar Legend */}
      <div className="pointer-events-auto w-[300px] border border-black bg-white px-2.5 py-1.5 space-y-1">
        <div
          className="w-full h-2.5 border border-black"
          style={{ background: HEATMAP_CSS_GRADIENT }}
        />
        <div className="flex items-center justify-between text-[11px] text-black tabular-nums">
          <span>
            {minVal.toFixed(decimals)} {unit}
          </span>
          <span>
            {midVal.toFixed(decimals)} {unit}
          </span>
          <span className="font-bold">
            {maxVal.toFixed(decimals)} {unit}
          </span>
        </div>
      </div>
    </div>
  )
}
