import { useMemo, useRef, useState } from 'react'
import { applyOptimisticWirePreview, sampleHeatmapHex } from '../utils/heatmap'

const TOP_W = 280
const TOP_H = 192
const SIDE_W = 280
const SIDE_H = 152

export default function ICConfigIsland({
  wires,
  params,
  wireOverrides,
  selectedWire,
  metricMode,
  onSelectWire,
  onUpdateWireOverride,
  onResetOverrides,
  onParamChange,
  onApplyLayoutPreset,
  onDragChange,
}) {
  const [tab, setTab] = useState('top')
  const [dragState, setDragState] = useState(null)
  const svgRef = useRef(null)

  const effectiveList = useMemo(() => {
    return (wires || []).map((w) => {
      const ov = wireOverrides[w.index] || {}
      return {
        ...w,
        side: w.side || 'E',
        effOffset:
          ov.offset_mm !== undefined
            ? ov.offset_mm
            : ov.y_offset_mm !== undefined
            ? ov.y_offset_mm
            : w.offset_mm ?? 0,
        effSpan: ov.span_mm !== undefined ? ov.span_mm : w.span_mm,
        effHeight: ov.loop_height_mm !== undefined ? ov.loop_height_mm : w.loop_height_mm,
        effHook: ov.hook_position !== undefined ? ov.hook_position : (w.hook_node >= 0 ? w.hook_node : params.hook_position),
        previewDef: applyOptimisticWirePreview(w.deformed_positions || w.rest_positions, w, ov),
        previewRest: applyOptimisticWirePreview(w.rest_positions, w, ov),
      }
    })
  }, [wires, wireOverrides, params.hook_position])

  const { minVal, maxVal } = useMemo(() => {
    let lo = Infinity
    let hi = -Infinity
    for (const w of effectiveList) {
      const arr = metricMode === 'stress' ? w.node_stresses_mpa : w.node_strains
      for (const v of arr || []) {
        if (v < lo) lo = v
        if (v > hi) hi = v
      }
    }
    if (!Number.isFinite(lo)) return { minVal: 0, maxVal: 1 }
    return { minVal: lo, maxVal: hi }
  }, [effectiveList, metricMode])

  const selWire = effectiveList.find((w) => w.index === selectedWire) || effectiveList[0]

  const topScale = useMemo(() => {
    const dieW = params.die_width_mm || 2.0
    const dieL = params.die_length_mm || 2.0
    const maxSpan = effectiveList.reduce((acc, w) => Math.max(acc, w.effSpan), params.span_mm || 1.8)
    const worldW = dieW + 2 * (maxSpan + 0.55)
    const worldH = dieL + 2 * (maxSpan + 0.55)
    const pxPerMm = Math.min((TOP_W - 18) / worldW, (TOP_H - 18) / worldH)
    return {
      cx: TOP_W * 0.5,
      cy: TOP_H * 0.5,
      pxPerMm,
      dieW,
      dieL,
    }
  }, [effectiveList, params.die_width_mm, params.die_length_mm, params.span_mm])

  const sideBounds = useMemo(() => {
    const span = selWire ? selWire.effSpan : params.span_mm
    const dieH = selWire ? selWire.die_height_mm : params.die_height_mm
    const loopH = selWire ? selWire.effHeight : params.loop_height_mm
    const maxZ = Math.max(0.85, loopH + 0.22)
    const minZ = -Math.max(0.35, dieH + 0.14)
    return {
      xPadL: 34,
      xSpanW: 204,
      spanMax: Math.max(3.2, span + 0.4),
      zMin: minZ,
      zMax: maxZ,
    }
  }, [selWire, params.span_mm, params.die_height_mm, params.loop_height_mm])

  const toSvgCoords = (clientX, clientY, w, h) => {
    const svg = svgRef.current
    if (!svg) return { x: 0, y: 0 }
    const rect = svg.getBoundingClientRect()
    return {
      x: ((clientX - rect.left) / rect.width) * w,
      y: ((clientY - rect.top) / rect.height) * h,
    }
  }

  const worldToTopPx = (wx, wz) => ({
    x: topScale.cx + wx * topScale.pxPerMm,
    y: topScale.cy + wz * topScale.pxPerMm,
  })

  const wireLocalToWorld = (side, offsetMm, lx, ly) => {
    const dieW = topScale.dieW
    const dieL = topScale.dieL
    const hx = Math.max(0.25, dieW * 0.5 - 0.14)
    const hz = Math.max(0.25, dieL * 0.5 - 0.14)
    if (side === 'E') return { x: hx + lx, z: offsetMm + ly }
    if (side === 'W') return { x: -hx - lx, z: -offsetMm - ly }
    if (side === 'S') return { x: -offsetMm + ly, z: hz + lx }
    return { x: offsetMm - ly, z: -hz - lx }
  }

  const handlePointerDown = (kind, wire) => (e) => {
    e.stopPropagation()
    if (svgRef.current) {
      try {
        svgRef.current.setPointerCapture(e.pointerId)
      } catch {}
    }
    onSelectWire(wire.index, true)
    onDragChange(true)
    setDragState({ kind, wireIndex: wire.index, side: wire.side })
  }

  const handlePointerMove = (e) => {
    if (!dragState) return
    if (tab === 'top') {
      const pt = toSvgCoords(e.clientX, e.clientY, TOP_W, TOP_H)
      const wx = (pt.x - topScale.cx) / topScale.pxPerMm
      const wz = (pt.y - topScale.cy) / topScale.pxPerMm
      const side = dragState.side

      if (dragState.kind === 'top-pad') {
        let off = 0
        if (side === 'E') off = wz
        else if (side === 'W') off = -wz
        else if (side === 'N') off = wx
        else off = -wx
        const limit = Math.max(0.3, (side === 'N' || side === 'S' ? topScale.dieW : topScale.dieL) * 0.5 - 0.16)
        const clamped = Math.max(-limit, Math.min(limit, Number(off.toFixed(2))))
        onUpdateWireOverride(dragState.wireIndex, { offset_mm: clamped })
      } else if (dragState.kind === 'top-tip') {
        const hx = Math.max(0.25, topScale.dieW * 0.5 - 0.14)
        const hz = Math.max(0.25, topScale.dieL * 0.5 - 0.14)
        let spanMm = 1.8
        if (side === 'E') spanMm = wx - hx
        else if (side === 'W') spanMm = -wx - hx
        else if (side === 'S') spanMm = wz - hz
        else spanMm = -wz - hz
        const clamped = Math.max(1.0, Math.min(3.2, Number(spanMm.toFixed(2))))
        onUpdateWireOverride(dragState.wireIndex, { span_mm: clamped })
      }
    } else if (tab === 'side') {
      const pt = toSvgCoords(e.clientX, e.clientY, SIDE_W, SIDE_H)
      const { xPadL, xSpanW, spanMax, zMin, zMax } = sideBounds
      if (dragState.kind === 'side-apex') {
        const newSpan = ((pt.x - xPadL) / xSpanW) * spanMax * 2.5
        const newHeight = zMax - ((pt.y - 12) / (SIDE_H - 24)) * (zMax - zMin)
        const clampedH = Math.max(0.18, Math.min(0.85, Number(newHeight.toFixed(2))))
        const clampedS = Math.max(1.0, Math.min(3.2, Number(newSpan.toFixed(2))))
        onUpdateWireOverride(dragState.wireIndex, { loop_height_mm: clampedH, span_mm: clampedS })
      } else if (dragState.kind === 'side-hook') {
        const wSpan = selWire ? selWire.effSpan : params.span_mm
        const xMm = ((pt.x - xPadL) / xSpanW) * spanMax
        const frac = Math.max(0.25, Math.min(0.75, xMm / Math.max(wSpan, 0.5)))
        const node = Math.max(20, Math.min(44, Math.round(frac * 63)))
        onUpdateWireOverride(dragState.wireIndex, { hook_position: node })
      }
    }
  }

  const handlePointerUp = () => {
    if (dragState) {
      setDragState(null)
      onDragChange(false)
    }
  }

  const hasOverrides = Object.keys(wireOverrides).length > 0
  const sides = params.sides || {
    N: { enabled: false, count: 0, pitch_mm: 0.30 },
    E: { enabled: true, count: params.num_wires || 5, pitch_mm: params.wire_pitch_mm || 0.24 },
    S: { enabled: false, count: 0, pitch_mm: 0.30 },
    W: { enabled: false, count: 0, pitch_mm: 0.30 },
  }

  const totalEnabledWires = (['N', 'E', 'S', 'W']).reduce(
    (acc, k) => acc + (sides[k]?.enabled ? sides[k].count || 0 : 0),
    0
  )

  const updateSide = (sideKey, patch) => {
    const nextSides = {
      ...sides,
      [sideKey]: { ...sides[sideKey], ...patch },
    }
    const nextTotal = (['N', 'E', 'S', 'W']).reduce(
      (acc, k) => acc + (nextSides[k]?.enabled ? nextSides[k].count || 0 : 0),
      0
    )
    if (nextTotal < 1) return
    onParamChange('sides', nextSides)
  }

  return (
    <section className="pointer-events-auto border border-black bg-white p-2.5 space-y-2 text-black flex flex-col">
      {/* Island Header */}
      <div className="flex items-center justify-between gap-1">
        <span className="text-xs font-bold text-black">IC View &amp; 2D Box</span>
        <div className="flex items-center gap-1">
          {[
            { id: 'top', label: '2D Top' },
            { id: 'side', label: '2D Side' },
            { id: 'size', label: 'IC Size' },
          ].map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id)}
              className={`px-1.5 py-0.5 border border-black text-[11px] cursor-pointer ${
                tab === t.id ? 'bg-black text-white font-bold' : 'bg-white text-black hover:bg-[#eeeeee]'
              }`}
            >
              {t.label}
            </button>
          ))}
          <button
            type="button"
            onClick={onResetOverrides}
            disabled={!hasOverrides}
            className="px-1.5 py-0.5 border border-black text-[11px] bg-white text-black hover:bg-[#eeeeee] disabled:opacity-40 cursor-pointer"
          >
            Reset
          </button>
        </div>
      </div>

      {/* 2D Top (4-Side Interactive Schematic) */}
      {tab === 'top' && (
        <>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${TOP_W} ${TOP_H}`}
            className="w-full h-[182px] border border-black bg-white block touch-none select-none"
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
          >
            {(() => {
              const diePxW = topScale.dieW * topScale.pxPerMm
              const diePxH = topScale.dieL * topScale.pxPerMm
              const dx = topScale.cx - diePxW * 0.5
              const dy = topScale.cy - diePxH * 0.5
              return (
                <g>
                  <rect x={dx} y={dy} width={diePxW} height={diePxH} fill="#f4f4f4" stroke="#000000" strokeWidth="1.2" />
                  <rect x={dx + 3} y={dy + 3} width="5" height="5" fill="#000000" />
                  <text
                    x={topScale.cx}
                    y={topScale.cy + 3}
                    fontSize="9"
                    fontWeight="bold"
                    textAnchor="middle"
                    fill="#000000"
                  >
                    DIE {topScale.dieW.toFixed(1)}x{topScale.dieL.toFixed(1)}
                  </text>
                  <text x={topScale.cx} y="9" fontSize="8" fontWeight="bold" textAnchor="middle" fill="#666666">N</text>
                  <text x={topScale.cx} y={TOP_H - 3} fontSize="8" fontWeight="bold" textAnchor="middle" fill="#666666">S</text>
                  <text x="5" y={topScale.cy + 3} fontSize="8" fontWeight="bold" fill="#666666">W</text>
                  <text x={TOP_W - 11} y={topScale.cy + 3} fontSize="8" fontWeight="bold" fill="#666666">E</text>
                </g>
              )
            })()}

            {effectiveList.map((w) => {
              const isSel = w.index === (selWire?.index ?? 0)
              const vals = metricMode === 'stress' ? w.node_stresses_mpa : w.node_strains
              const spanVal = Math.max(maxVal - minVal, 1e-6)
              const pts = w.previewDef || []
              const segCount = 10

              const wPad = wireLocalToWorld(w.side, w.effOffset, 0, 0)
              const wTip = wireLocalToWorld(w.side, w.effOffset, w.effSpan, 0)
              const wFingerEnd = wireLocalToWorld(w.side, w.effOffset, w.effSpan + 0.45, 0)
              const pPad = worldToTopPx(wPad.x, wPad.z)
              const pTip = worldToTopPx(wTip.x, wTip.z)
              const pFinger = worldToTopPx(wFingerEnd.x, wFingerEnd.z)

              return (
                <g key={w.index} className="cursor-pointer" onClick={() => onSelectWire(w.index, true)}>
                  <line
                    x1={pTip.x}
                    y1={pTip.y}
                    x2={pFinger.x}
                    y2={pFinger.y}
                    stroke={isSel ? '#000000' : '#aaaaaa'}
                    strokeWidth={isSel ? '5.5' : '4'}
                    strokeLinecap="butt"
                  />

                  {pts.length >= 64 ? (
                    Array.from({ length: segCount }).map((_, sIdx) => {
                      const i0 = Math.floor((sIdx / segCount) * 63)
                      const i1 = Math.floor(((sIdx + 1) / segCount) * 63)
                      const pt0 = pts[i0]
                      const pt1 = pts[i1]
                      const l0 = wireLocalToWorld(w.side, w.effOffset, pt0[0], pt0[1])
                      const l1 = wireLocalToWorld(w.side, w.effOffset, pt1[0], pt1[1])
                      const px0 = worldToTopPx(l0.x, l0.z)
                      const px1 = worldToTopPx(l1.x, l1.z)
                      const v = vals?.[Math.floor((i0 + i1) * 0.5)] || 0
                      const norm = maxVal > 1e-5 ? (v - minVal) / spanVal : 0
                      return (
                        <line
                          key={sIdx}
                          x1={px0.x}
                          y1={px0.y}
                          x2={px1.x}
                          y2={px1.y}
                          stroke={sampleHeatmapHex(norm)}
                          strokeWidth={isSel ? '3' : '1.9'}
                          strokeLinecap="round"
                        />
                      )
                    })
                  ) : (
                    <line x1={pPad.x} y1={pPad.y} x2={pTip.x} y2={pTip.y} stroke="#2563EB" strokeWidth="2.2" />
                  )}

                  {/* Visible Pad Handle + 14x14 hit target */}
                  <rect
                    x={pPad.x - 3}
                    y={pPad.y - 3}
                    width="6"
                    height="6"
                    fill={isSel ? '#000000' : '#ffffff'}
                    stroke="#000000"
                    strokeWidth="1"
                  />
                  <rect
                    x={pPad.x - 7}
                    y={pPad.y - 7}
                    width="14"
                    height="14"
                    fill="transparent"
                    className="cursor-grab"
                    onPointerDown={handlePointerDown('top-pad', w)}
                  />

                  {/* Visible Wedge Tip Handle + 14x14 hit target */}
                  <rect
                    x={pTip.x - 2.5}
                    y={pTip.y - 2.5}
                    width="5"
                    height="5"
                    fill={isSel ? '#000000' : '#ffffff'}
                    stroke="#000000"
                    strokeWidth="1"
                  />
                  <rect
                    x={pTip.x - 7}
                    y={pTip.y - 7}
                    width="14"
                    height="14"
                    fill="transparent"
                    className="cursor-grab"
                    onPointerDown={handlePointerDown('top-tip', w)}
                  />
                </g>
              )
            })}
          </svg>
          <div className="text-[11px] text-black">
            Click wire on N/E/S/W, drag pad (spacing) or tip (span)
          </div>
        </>
      )}

      {/* 2D Side Cross-Section */}
      {tab === 'side' && selWire && (
        <>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${SIDE_W} ${SIDE_H}`}
            className="w-full h-[148px] border border-black bg-white block touch-none select-none"
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
          >
            {(() => {
              const { xPadL, xSpanW, spanMax, zMin, zMax } = sideBounds
              const mapX = (x) => xPadL + (x / spanMax) * xSpanW
              const mapZ = (z) => 12 + ((zMax - z) / (zMax - zMin)) * (SIDE_H - 24)

              const restPts = selWire.previewRest || []
              const defPts = selWire.previewDef || restPts
              const vals = metricMode === 'stress' ? selWire.node_stresses_mpa : selWire.node_strains
              const spanVal = Math.max(maxVal - minVal, 1e-6)

              const dieTopY = mapZ(0)
              const leadTopY = mapZ(-selWire.die_height_mm)
              const padEndX = mapX(0)
              const leadStartX = mapX(selWire.effSpan)

              const hazX1 = restPts[2] ? mapX(restPts[2][0]) : padEndX + 4
              const hazX2 = restPts[8] ? mapX(restPts[8][0]) : padEndX + 18

              let apexPt = defPts[25] || [selWire.effSpan * 0.4, 0, selWire.effHeight]
              for (const p of defPts) {
                if (p[2] > apexPt[2]) apexPt = p
              }
              const apexX = mapX(apexPt[0])
              const apexY = mapZ(apexPt[2])

              const hookIdx = selWire.effHook
              const hookPt = defPts[hookIdx]

              const restPath = restPts
                .map((p, i) => `${i === 0 ? 'M' : 'L'} ${mapX(p[0]).toFixed(1)} ${mapZ(p[2]).toFixed(1)}`)
                .join(' ')

              return (
                <>
                  <rect
                    x={Math.min(hazX1, hazX2)}
                    y="10"
                    width={Math.max(8, Math.abs(hazX2 - hazX1))}
                    height={SIDE_H - 20}
                    fill="#000000"
                    fillOpacity="0.08"
                  />
                  <text x={Math.min(hazX1, hazX2)} y="20" fontSize="8" fontWeight="bold" fill="#000000">
                    HAZ
                  </text>
                  <rect x="6" y={dieTopY} width={padEndX - 6} height={SIDE_H - dieTopY - 4} fill="#e5e5e5" stroke="#000000" strokeWidth="1" />
                  <rect x={leadStartX} y={leadTopY} width={SIDE_W - leadStartX - 6} height={SIDE_H - leadTopY - 4} fill="#d4d4d4" stroke="#000000" strokeWidth="1" />
                  {restPath && <path d={restPath} fill="none" stroke="#888888" strokeWidth="1" strokeDasharray="3 3" />}
                  {defPts.length > 1 &&
                    defPts.slice(0, -1).map((p, i) => {
                      const pNext = defPts[i + 1]
                      const norm = maxVal > 1e-5 ? ((vals?.[i] || 0) - minVal) / spanVal : 0
                      return (
                        <line
                          key={i}
                          x1={mapX(p[0])}
                          y1={mapZ(p[2])}
                          x2={mapX(pNext[0])}
                          y2={mapZ(pNext[2])}
                          stroke={sampleHeatmapHex(norm)}
                          strokeWidth="3"
                          strokeLinecap="round"
                        />
                      )
                    })}
                  <rect
                    x={apexX - 4.5}
                    y={apexY - 4.5}
                    width="9"
                    height="9"
                    fill="#000000"
                    stroke="#ffffff"
                    strokeWidth="1"
                  />
                  <rect
                    x={apexX - 10}
                    y={apexY - 10}
                    width="20"
                    height="20"
                    fill="transparent"
                    className="cursor-move"
                    onPointerDown={handlePointerDown('side-apex', selWire)}
                  />
                  {params.test_mode === 'pull' && hookPt && (
                    <g>
                      <circle
                        cx={mapX(hookPt[0])}
                        cy={mapZ(hookPt[2])}
                        r="4.5"
                        fill="#ffffff"
                        stroke="#000000"
                        strokeWidth="1.5"
                      />
                      <circle
                        cx={mapX(hookPt[0])}
                        cy={mapZ(hookPt[2])}
                        r="10"
                        fill="transparent"
                        className="cursor-ew-resize"
                        onPointerDown={handlePointerDown('side-hook', selWire)}
                      />
                    </g>
                  )}
                </>
              )
            })()}
          </svg>
          <div className="text-[11px] text-black">
            Drag black square (height/span) or circle (hook)
          </div>
        </>
      )}

      {/* IC Size & 4-Side Stepper Configuration */}
      {tab === 'size' && (
        <div className="space-y-2 text-xs">
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => onApplyLayoutPreset('one')}
              className="px-2 py-1 border border-black bg-white text-black hover:bg-[#eeeeee] cursor-pointer text-[11px] font-bold"
            >
              1-Wire
            </button>
            <button
              type="button"
              onClick={() => onApplyLayoutPreset('quad')}
              className="px-2 py-1 border border-black bg-white text-black hover:bg-[#eeeeee] cursor-pointer text-[11px] font-bold"
            >
              4-Side (12w)
            </button>
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            <label className="space-y-0.5">
              <span className="text-[11px] font-bold block">Die W (mm)</span>
              <input
                type="number"
                step="0.1"
                min="1.2"
                max="5.0"
                value={params.die_width_mm}
                onChange={(e) => {
                  const v = parseFloat(e.target.value)
                  if (Number.isFinite(v)) onParamChange('die_width_mm', Math.max(1.2, Math.min(5.0, v)))
                }}
                className="w-full border border-black px-1.5 py-0.5 text-xs bg-white text-black tabular-nums"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-[11px] font-bold block">Die L (mm)</span>
              <input
                type="number"
                step="0.1"
                min="1.2"
                max="5.0"
                value={params.die_length_mm}
                onChange={(e) => {
                  const v = parseFloat(e.target.value)
                  if (Number.isFinite(v)) onParamChange('die_length_mm', Math.max(1.2, Math.min(5.0, v)))
                }}
                className="w-full border border-black px-1.5 py-0.5 text-xs bg-white text-black tabular-nums"
              />
            </label>
            <label className="space-y-0.5">
              <span className="text-[11px] font-bold block">Die H (mm)</span>
              <input
                type="number"
                step="0.02"
                min="0.08"
                max="0.45"
                value={params.die_height_mm}
                onChange={(e) => {
                  const v = parseFloat(e.target.value)
                  if (Number.isFinite(v)) onParamChange('die_height_mm', Math.max(0.08, Math.min(0.45, v)))
                }}
                className="w-full border border-black px-1.5 py-0.5 text-xs bg-white text-black tabular-nums"
              />
            </label>
          </div>

          <div className="border-t border-black pt-1.5 space-y-1">
            <div className="grid grid-cols-4 gap-1 text-[10px] font-bold">
              <span>Side</span>
              <span>On</span>
              <span>Wires</span>
              <span>Pitch</span>
            </div>
            {(['N', 'E', 'S', 'W']).map((sk) => {
              const sc = sides[sk] || { enabled: false, count: 0, pitch_mm: 0.3 }
              const canDisable = !sc.enabled || totalEnabledWires - (sc.count || 0) >= 1
              const canDec = sc.count > 0 && (!sc.enabled || totalEnabledWires > 1)
              return (
                <div key={sk} className="grid grid-cols-4 gap-1 items-center text-[11px]">
                  <span className="font-bold">{sk}</span>
                  <button
                    type="button"
                    disabled={!canDisable}
                    onClick={() => updateSide(sk, { enabled: !sc.enabled })}
                    className={`border border-black py-0.5 text-[10px] cursor-pointer disabled:opacity-40 ${
                      sc.enabled ? 'bg-black text-white font-bold' : 'bg-white text-black'
                    }`}
                  >
                    {sc.enabled ? 'On' : 'Off'}
                  </button>
                  <div className="flex items-center border border-black bg-white">
                    <button
                      type="button"
                      disabled={!canDec}
                      onClick={() => updateSide(sk, { count: Math.max(0, sc.count - 1) })}
                      className="px-1.5 py-0.5 text-[10px] font-bold hover:bg-[#eeeeee] disabled:opacity-30 cursor-pointer"
                    >
                      -
                    </button>
                    <span className="flex-1 text-center tabular-nums font-bold">{sc.count}</span>
                    <button
                      type="button"
                      disabled={sc.count >= 6}
                      onClick={() => updateSide(sk, { count: Math.min(6, sc.count + 1), enabled: true })}
                      className="px-1.5 py-0.5 text-[10px] font-bold hover:bg-[#eeeeee] disabled:opacity-30 cursor-pointer"
                    >
                      +
                    </button>
                  </div>
                  <input
                    type="number"
                    min="0.12"
                    max="0.60"
                    step="0.02"
                    value={sc.pitch_mm}
                    onChange={(e) => {
                      const v = parseFloat(e.target.value)
                      if (Number.isFinite(v)) {
                        updateSide(sk, { pitch_mm: Math.max(0.12, Math.min(0.60, v)) })
                      }
                    }}
                    className="w-full border border-black px-1 py-0.5 bg-white text-black tabular-nums"
                  />
                </div>
              )
            })}
          </div>
        </div>
      )}
    </section>
  )
}
