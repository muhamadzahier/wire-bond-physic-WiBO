export const DEFAULT_MATERIAL_SPECS = {
  Gold: { symbol: 'Au', youngs_modulus_mpa: 78000, yield_mpa: 180, fracture_mpa: 520, cte_ppm_c: 14.2 },
  Copper: { symbol: 'Cu', youngs_modulus_mpa: 117000, yield_mpa: 250, fracture_mpa: 750, cte_ppm_c: 16.5 },
  Aluminum: { symbol: 'Al', youngs_modulus_mpa: 70000, yield_mpa: 120, fracture_mpa: 380, cte_ppm_c: 23.1 },
}

export const PRESETS = [
  {
    id: 'pull',
    label: 'Gold Pull Test',
    shortLabel: 'Pull Test',
    params: {
      test_mode: 'pull',
      material: 'Gold',
      youngs_modulus_mpa: 78000,
      yield_mpa: 180,
      fracture_mpa: 520,
      wire_cte_ppm: 14.2,
      load_magnitude: 24,
      span_mm: 1.8,
      loop_height_mm: 0.45,
      die_height_mm: 0.20,
      wire_diameter_um: 25,
      haz_weakness: 0.65,
      hook_position: 32,
      num_steps: 10,
      epoxy_enabled: false,
      epoxy_modulus_gpa: 16.0,
      epoxy_cte_ppm: 12.0,
      service_years: 0,
      delta_temp_c: 85,
      cycles_per_day: 2.0,
      die_width_mm: 2.0,
      die_length_mm: 2.0,
      sides: {
        N: { enabled: false, count: 0, pitch_mm: 0.30 },
        E: { enabled: true, count: 1, pitch_mm: 0.30 },
        S: { enabled: false, count: 0, pitch_mm: 0.30 },
        W: { enabled: false, count: 0, pitch_mm: 0.30 },
      },
      num_wires: 1,
      wire_pitch_mm: 0.30,
    },
  },
  {
    id: 'thermal',
    label: 'Copper Thermal',
    shortLabel: 'Thermal',
    params: {
      test_mode: 'thermal',
      material: 'Copper',
      youngs_modulus_mpa: 117000,
      yield_mpa: 250,
      fracture_mpa: 750,
      wire_cte_ppm: 16.5,
      load_magnitude: 18,
      span_mm: 1.9,
      loop_height_mm: 0.38,
      die_height_mm: 0.22,
      wire_diameter_um: 25,
      haz_weakness: 0.70,
      hook_position: 32,
      num_steps: 10,
      epoxy_enabled: true,
      epoxy_modulus_gpa: 16.0,
      epoxy_cte_ppm: 12.0,
      service_years: 5,
      delta_temp_c: 105,
      cycles_per_day: 3.0,
      die_width_mm: 2.0,
      die_length_mm: 2.0,
      sides: {
        N: { enabled: false, count: 0, pitch_mm: 0.30 },
        E: { enabled: true, count: 1, pitch_mm: 0.30 },
        S: { enabled: false, count: 0, pitch_mm: 0.30 },
        W: { enabled: false, count: 0, pitch_mm: 0.30 },
      },
      num_wires: 1,
      wire_pitch_mm: 0.30,
    },
  },
  {
    id: 'sweep',
    label: 'Epoxy Sweep',
    shortLabel: 'Sweep',
    params: {
      test_mode: 'sweep',
      material: 'Gold',
      youngs_modulus_mpa: 78000,
      yield_mpa: 180,
      fracture_mpa: 520,
      wire_cte_ppm: 14.2,
      load_magnitude: 12,
      span_mm: 2.0,
      loop_height_mm: 0.52,
      die_height_mm: 0.24,
      wire_diameter_um: 25,
      haz_weakness: 0.65,
      hook_position: 32,
      num_steps: 10,
      epoxy_enabled: true,
      epoxy_modulus_gpa: 18.0,
      epoxy_cte_ppm: 11.5,
      service_years: 2,
      delta_temp_c: 85,
      cycles_per_day: 2.0,
      die_width_mm: 2.0,
      die_length_mm: 2.0,
      sides: {
        N: { enabled: false, count: 0, pitch_mm: 0.30 },
        E: { enabled: true, count: 1, pitch_mm: 0.30 },
        S: { enabled: false, count: 0, pitch_mm: 0.30 },
        W: { enabled: false, count: 0, pitch_mm: 0.30 },
      },
      num_wires: 1,
      wire_pitch_mm: 0.30,
    },
  },
]

export const MATERIALS = [
  { id: 'Gold', symbol: 'Au', full: 'Gold (Au)' },
  { id: 'Copper', symbol: 'Cu', full: 'Copper (Cu)' },
  { id: 'Aluminum', symbol: 'Al', full: 'Aluminum (Al)' },
]

export function localToThree(pt) {
  return [pt[0], pt[2], pt[1]]
}

export function generateLocalBezierPositions(spanMm, loopHeightMm, dieHeightMm, numNodes = 64) {
  const apex = 0.40
  const p0 = [0, 0, 0]
  const p1 = [0, 0, 1.65 * (loopHeightMm + 0.05 * dieHeightMm)]
  const p2 = [apex * spanMm, 0, 1.10 * (loopHeightMm + 0.05 * dieHeightMm)]
  const p3 = [spanMm, 0, -dieHeightMm]

  const evalZ = (t, z1, z2) => {
    const omt = 1 - t
    return 3 * omt * omt * t * z1 + 3 * omt * t * t * z2 + t * t * t * p3[2]
  }

  let maxZ = 1e-4
  for (let i = 0; i <= 128; i++) {
    const z = evalZ(i / 128, p1[2], p2[2])
    if (z > maxZ) maxZ = z
  }
  const sc = loopHeightMm / maxZ
  p1[2] *= sc
  p2[2] *= sc

  const out = []
  for (let i = 0; i < numNodes; i++) {
    const t = i / (numNodes - 1)
    const omt = 1 - t
    const x =
      omt ** 3 * p0[0] +
      3 * omt ** 2 * t * p1[0] +
      3 * omt * t ** 2 * p2[0] +
      t ** 3 * p3[0]
    const z =
      omt ** 3 * p0[2] +
      3 * omt ** 2 * t * p1[2] +
      3 * omt * t ** 2 * p2[2] +
      t ** 3 * p3[2]
    out.push([x, 0, z])
  }
  return out
}

export function applyOptimisticWirePreview(positions, wire, ov) {
  if (!positions || !wire || !ov) return positions
  const spanScale =
    ov.span_mm !== undefined && wire.span_mm > 0.1
      ? ov.span_mm / wire.span_mm
      : 1
  const heightScale =
    ov.loop_height_mm !== undefined && wire.loop_height_mm > 0.05
      ? ov.loop_height_mm / wire.loop_height_mm
      : 1

  if (Math.abs(spanScale - 1) < 1e-4 && Math.abs(heightScale - 1) < 1e-4) {
    return positions
  }

  return positions.map((p) => [
    p[0] * spanScale,
    p[1],
    p[2] > 0 ? p[2] * heightScale : p[2],
  ])
}

export function buildInstantDisplayWires(params, wireOverrides, simData) {
  const solvedWires = simData?.wires || []
  const fallbackTemplate = solvedWires[0] || null
  const zeros64 = new Array(64).fill(0)

  const list = []
  const sidesObj = params.sides || {
    N: { enabled: false, count: 0, pitch_mm: 0.30 },
    E: { enabled: true, count: params.num_wires || 1, pitch_mm: params.wire_pitch_mm || 0.30 },
    S: { enabled: false, count: 0, pitch_mm: 0.30 },
    W: { enabled: false, count: 0, pitch_mm: 0.30 },
  }

  let idx = 0
  for (const sideKey of ['N', 'E', 'S', 'W']) {
    const sc = sidesObj[sideKey]
    if (!sc || !sc.enabled || (sc.count || 0) <= 0) continue
    const center = 0.5 * (sc.count - 1)
    for (let j = 0; j < sc.count; j++) {
      if (idx >= 24) break
      const ov = wireOverrides[idx] || {}
      const effOffset =
        ov.offset_mm !== undefined
          ? ov.offset_mm
          : ov.y_offset_mm !== undefined
          ? ov.y_offset_mm
          : (j - center) * (sc.pitch_mm || 0.30)
      const effSpan = ov.span_mm !== undefined ? ov.span_mm : params.span_mm
      const effHeight = ov.loop_height_mm !== undefined ? ov.loop_height_mm : params.loop_height_mm
      const effDieH = ov.die_height_mm !== undefined ? ov.die_height_mm : params.die_height_mm
      const effDiam = ov.wire_diameter_um !== undefined ? ov.wire_diameter_um : params.wire_diameter_um
      const effMat = ov.material !== undefined ? ov.material : params.material
      const effLoad = ov.load_magnitude !== undefined ? ov.load_magnitude : params.load_magnitude
      const effHook = ov.hook_position !== undefined ? ov.hook_position : params.hook_position

      const matched = solvedWires[idx] || fallbackTemplate
      const needsFreshCurve =
        !matched ||
        Math.abs(effDieH - (matched.die_height_mm || effDieH)) > 0.01

      const baseRest = needsFreshCurve
        ? generateLocalBezierPositions(effSpan, effHeight, effDieH)
        : applyOptimisticWirePreview(matched.rest_positions, matched, {
            span_mm: effSpan,
            loop_height_mm: effHeight,
          })

      const baseDef = needsFreshCurve
        ? baseRest
        : applyOptimisticWirePreview(matched.deformed_positions, matched, {
            span_mm: effSpan,
            loop_height_mm: effHeight,
          })

      const baseFrames = matched?.step_frames?.map((fr) =>
        applyOptimisticWirePreview(fr, matched, { span_mm: effSpan, loop_height_mm: effHeight })
      )

      list.push({
        ...(matched || {}),
        index: idx,
        side: sideKey,
        offset_mm: effOffset,
        y_offset_mm: effOffset,
        span_mm: effSpan,
        loop_height_mm: effHeight,
        die_height_mm: effDieH,
        wire_diameter_um: effDiam,
        material: effMat,
        load_magnitude: effLoad,
        hook_node: params.test_mode === 'pull' ? effHook : -1,
        rest_positions: baseRest,
        deformed_positions: baseDef,
        step_frames: baseFrames || [baseRest, baseDef],
        frame_stresses_mpa: matched?.frame_stresses_mpa || [zeros64, zeros64],
        frame_strains: matched?.frame_strains || [zeros64, zeros64],
        node_stresses_mpa: matched?.node_stresses_mpa || zeros64,
        node_strains: matched?.node_strains || zeros64,
      })
      idx += 1
    }
  }

  return list
}

const COLOR_STOPS = [
  [37, 99, 235],
  [6, 182, 212],
  [34, 197, 94],
  [234, 179, 8],
  [239, 68, 68],
]

export function sampleHeatmapColor(t) {
  const clamped = Math.max(0, Math.min(1, t))
  const scaled = clamped * (COLOR_STOPS.length - 1)
  const idx = Math.min(COLOR_STOPS.length - 2, Math.floor(scaled))
  const frac = scaled - idx
  const c0 = COLOR_STOPS[idx]
  const c1 = COLOR_STOPS[idx + 1]
  return [
    (c0[0] + (c1[0] - c0[0]) * frac) / 255,
    (c0[1] + (c1[1] - c0[1]) * frac) / 255,
    (c0[2] + (c1[2] - c0[2]) * frac) / 255,
  ]
}

export function sampleHeatmapHex(t) {
  const [r, g, b] = sampleHeatmapColor(t)
  const toHex = (v) => Math.round(v * 255).toString(16).padStart(2, '0')
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`
}

export function interpolateWireFrame(wire, frameFloat, metricMode) {
  if (!wire) return { positions: null, values: [] }
  const frames = wire.step_frames
  const valFrames = metricMode === 'stress' ? wire.frame_stresses_mpa : wire.frame_strains
  if (!frames || frames.length === 0) {
    return {
      positions: wire.deformed_positions,
      values: metricMode === 'stress' ? wire.node_stresses_mpa : wire.node_strains,
    }
  }
  const maxIdx = frames.length - 1
  const clamped = Math.max(0, Math.min(maxIdx, frameFloat))
  const lo = Math.floor(clamped)
  const hi = Math.min(maxIdx, lo + 1)
  const alpha = clamped - lo

  if (alpha < 1e-4 || lo === hi) {
    return {
      positions: frames[lo],
      values: valFrames?.[lo] || (metricMode === 'stress' ? wire.node_stresses_mpa : wire.node_strains),
    }
  }

  const p0 = frames[lo]
  const p1 = frames[hi]
  const positions = p0.map((pt, i) => [
    pt[0] + (p1[i][0] - pt[0]) * alpha,
    pt[1] + (p1[i][1] - pt[1]) * alpha,
    pt[2] + (p1[i][2] - pt[2]) * alpha,
  ])

  const v0 = valFrames?.[lo] || []
  const v1 = valFrames?.[hi] || []
  const values = v0.map((val, i) => val + ((v1[i] ?? val) - val) * alpha)

  return { positions, values }
}

export const HEATMAP_CSS_GRADIENT =
  'linear-gradient(90deg, #2563EB 0%, #06B6D4 25%, #22C55E 50%, #EAB308 75%, #EF4444 100%)'
