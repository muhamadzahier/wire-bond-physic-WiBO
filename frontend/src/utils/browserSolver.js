export const MATERIALS = {
  Gold: {
    symbol: 'Au',
    youngs_modulus_mpa: 78000.0,
    yield_mpa: 180.0,
    fracture_mpa: 520.0,
    cte_ppm_c: 14.2,
  },
  Copper: {
    symbol: 'Cu',
    youngs_modulus_mpa: 117000.0,
    yield_mpa: 250.0,
    fracture_mpa: 750.0,
    cte_ppm_c: 16.5,
  },
  Aluminum: {
    symbol: 'Al',
    youngs_modulus_mpa: 70000.0,
    yield_mpa: 120.0,
    fracture_mpa: 380.0,
    cte_ppm_c: 23.1,
  },
}

const DEFAULT_SOLVER_CONFIG = {
  model_name: 'WiBO v1.0 (85K)',
  num_parameters: 85125,
  num_nodes: 64,
  ax_weight: 0.83727348,
  max_line_search_halvings: 4,
}

let cachedGreens = null
let initPromise = null
let solverState = {
  initialized: false,
  session: null,
  config: { ...DEFAULT_SOLVER_CONFIG },
  health: null,
}

function getMaterialSpec(material) {
  return MATERIALS[material] || MATERIALS.Gold
}

function invertMatrixFloat64(mat, n) {
  const a = new Float64Array(n * n)
  const inv = new Float64Array(n * n)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      a[i * n + j] = mat[i * n + j]
    }
    inv[i * n + i] = 1.0
  }

  for (let col = 0; col < n; col++) {
    let pivotRow = col
    let maxVal = Math.abs(a[col * n + col])
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(a[r * n + col])
      if (v > maxVal) {
        maxVal = v
        pivotRow = r
      }
    }
    if (pivotRow !== col) {
      for (let j = 0; j < n; j++) {
        const t1 = a[col * n + j]
        a[col * n + j] = a[pivotRow * n + j]
        a[pivotRow * n + j] = t1
        const t2 = inv[col * n + j]
        inv[col * n + j] = inv[pivotRow * n + j]
        inv[pivotRow * n + j] = t2
      }
    }
    const diag = a[col * n + col] || 1e-12
    const invDiag = 1.0 / diag
    for (let j = 0; j < n; j++) {
      a[col * n + j] *= invDiag
      inv[col * n + j] *= invDiag
    }
    for (let r = 0; r < n; r++) {
      if (r === col) continue
      const factor = a[r * n + col]
      if (factor === 0) continue
      for (let j = 0; j < n; j++) {
        a[r * n + j] -= factor * a[col * n + j]
        inv[r * n + j] -= factor * inv[col * n + j]
      }
    }
  }
  return inv
}

function buildRodGreens(numNodes = 64, pinL = 2, pinR = 2) {
  if (cachedGreens && cachedGreens.numNodes === numNodes) {
    return cachedGreens
  }
  const fDim = numNodes - pinL - pinR

  // D1^T D1 + 1e-6 I
  const d1 = new Float64Array((numNodes - 1) * numNodes)
  for (let i = 0; i < numNodes - 1; i++) {
    d1[i * numNodes + i] = -1.0
    d1[i * numNodes + i + 1] = 1.0
  }
  const m1 = new Float64Array(fDim * fDim)
  for (let i = 0; i < fDim; i++) {
    for (let j = 0; j < fDim; j++) {
      let s = i === j ? 1e-6 : 0.0
      for (let r = 0; r < numNodes - 1; r++) {
        s += d1[r * numNodes + (pinL + i)] * d1[r * numNodes + (pinL + j)]
      }
      m1[i * fDim + j] = s
    }
  }
  const gaF = invertMatrixFloat64(m1, fDim)
  let maxGa = 0
  for (let k = 0; k < gaF.length; k++) {
    const av = Math.abs(gaF[k])
    if (av > maxGa) maxGa = av
  }
  const gAx = new Float32Array(numNodes * numNodes)
  for (let i = 0; i < fDim; i++) {
    for (let j = 0; j < fDim; j++) {
      gAx[(pinL + i) * numNodes + (pinL + j)] = gaF[i * fDim + j] / (maxGa || 1.0)
    }
  }

  // D2^T D2 + 1e-4 I
  const d2 = new Float64Array((numNodes - 2) * numNodes)
  for (let i = 0; i < numNodes - 2; i++) {
    d2[i * numNodes + i] = 1.0
    d2[i * numNodes + i + 1] = -2.0
    d2[i * numNodes + i + 2] = 1.0
  }
  const m2 = new Float64Array(fDim * fDim)
  for (let i = 0; i < fDim; i++) {
    for (let j = 0; j < fDim; j++) {
      let s = i === j ? 1e-4 : 0.0
      for (let r = 0; r < numNodes - 2; r++) {
        s += d2[r * numNodes + (pinL + i)] * d2[r * numNodes + (pinL + j)]
      }
      m2[i * fDim + j] = s
    }
  }
  const gbF = invertMatrixFloat64(m2, fDim)
  let maxGb = 0
  for (let k = 0; k < gbF.length; k++) {
    const av = Math.abs(gbF[k])
    if (av > maxGb) maxGb = av
  }
  const gBend = new Float32Array(numNodes * numNodes)
  for (let i = 0; i < fDim; i++) {
    for (let j = 0; j < fDim; j++) {
      gBend[(pinL + i) * numNodes + (pinL + j)] = gbF[i * fDim + j] / (maxGb || 1.0)
    }
  }

  cachedGreens = { numNodes, gBend, gAx }
  return cachedGreens
}

function makeWirebondSpecs(req) {
  const overrideMap = new Map()
  for (const ov of req.wire_overrides || []) {
    overrideMap.set(ov.index, ov)
  }
  const wireSpecs = []

  if (req.sides) {
    let idx = 0
    for (const sideKey of ['N', 'E', 'S', 'W']) {
      const scfg = req.sides[sideKey]
      if (!scfg || !scfg.enabled || (scfg.count || 0) <= 0) continue
      const center = 0.5 * (scfg.count - 1)
      for (let j = 0; j < scfg.count; j++) {
        if (idx >= 24) break
        const ov = overrideMap.get(idx)
        const defaultOff = (j - center) * (scfg.pitch_mm ?? 0.3)
        const ovOff = ov ? (ov.offset_mm ?? ov.y_offset_mm ?? null) : null
        wireSpecs.push({
          side: sideKey,
          offset_mm: ovOff !== null ? ovOff : defaultOff,
          span_mm: ov?.span_mm ?? req.span_mm ?? 1.8,
          loop_height_mm: ov?.loop_height_mm ?? req.loop_height_mm ?? 0.45,
          die_height_mm: ov?.die_height_mm ?? req.die_height_mm ?? 0.2,
          wire_diameter_um: ov?.wire_diameter_um ?? req.wire_diameter_um ?? 25.0,
          material: ov?.material ?? req.material ?? 'Gold',
          youngs_modulus_mpa: ov?.youngs_modulus_mpa ?? req.youngs_modulus_mpa ?? null,
          yield_mpa: ov?.yield_mpa ?? req.yield_mpa ?? null,
          fracture_mpa: ov?.fracture_mpa ?? req.fracture_mpa ?? null,
          wire_cte_ppm: ov?.wire_cte_ppm ?? req.wire_cte_ppm ?? null,
          haz_weakness: ov?.haz_weakness ?? req.haz_weakness ?? 0.65,
          test_mode: req.test_mode ?? 'pull',
          load_magnitude: ov?.load_magnitude ?? req.load_magnitude ?? 24.0,
          hook_position: ov?.hook_position ?? req.hook_position ?? 32,
          epoxy_enabled: Boolean(req.epoxy_enabled),
          epoxy_modulus_gpa: req.epoxy_modulus_gpa ?? 16.0,
          epoxy_cte_ppm: req.epoxy_cte_ppm ?? 12.0,
          service_years: req.service_years ?? 0.0,
          delta_temp_c: req.delta_temp_c ?? 85.0,
          cycles_per_day: req.cycles_per_day ?? 2.0,
        })
        idx += 1
      }
    }
  }

  if (wireSpecs.length === 0) {
    const batchCount = Math.max(1, Math.min(24, req.num_wires || 1))
    const centerOffset = 0.5 * (batchCount - 1)
    for (let idx = 0; idx < batchCount; idx++) {
      const ov = overrideMap.get(idx)
      const defaultOff = (idx - centerOffset) * (req.wire_pitch_mm ?? 0.3)
      const ovOff = ov ? (ov.offset_mm ?? ov.y_offset_mm ?? null) : null
      wireSpecs.push({
        side: 'E',
        offset_mm: ovOff !== null ? ovOff : defaultOff,
        span_mm: ov?.span_mm ?? req.span_mm ?? 1.8,
        loop_height_mm: ov?.loop_height_mm ?? req.loop_height_mm ?? 0.45,
        die_height_mm: ov?.die_height_mm ?? req.die_height_mm ?? 0.2,
        wire_diameter_um: ov?.wire_diameter_um ?? req.wire_diameter_um ?? 25.0,
        material: ov?.material ?? req.material ?? 'Gold',
        youngs_modulus_mpa: ov?.youngs_modulus_mpa ?? req.youngs_modulus_mpa ?? null,
        yield_mpa: ov?.yield_mpa ?? req.yield_mpa ?? null,
        fracture_mpa: ov?.fracture_mpa ?? req.fracture_mpa ?? null,
        wire_cte_ppm: ov?.wire_cte_ppm ?? req.wire_cte_ppm ?? null,
        haz_weakness: ov?.haz_weakness ?? req.haz_weakness ?? 0.65,
        test_mode: req.test_mode ?? 'pull',
        load_magnitude: ov?.load_magnitude ?? req.load_magnitude ?? 24.0,
        hook_position: ov?.hook_position ?? req.hook_position ?? 32,
        epoxy_enabled: Boolean(req.epoxy_enabled),
        epoxy_modulus_gpa: req.epoxy_modulus_gpa ?? 16.0,
        epoxy_cte_ppm: req.epoxy_cte_ppm ?? 12.0,
        service_years: req.service_years ?? 0.0,
        delta_temp_c: req.delta_temp_c ?? 85.0,
        cycles_per_day: req.cycles_per_day ?? 2.0,
      })
    }
  }

  return wireSpecs
}

function physicsSignature(sp) {
  return JSON.stringify([
    Number(Number(sp.span_mm).toFixed(4)),
    Number(Number(sp.loop_height_mm).toFixed(4)),
    Number(Number(sp.die_height_mm).toFixed(4)),
    Number(Number(sp.wire_diameter_um).toFixed(3)),
    sp.material,
    sp.youngs_modulus_mpa !== null && sp.youngs_modulus_mpa !== undefined
      ? Number(Number(sp.youngs_modulus_mpa).toFixed(2))
      : null,
    sp.yield_mpa !== null && sp.yield_mpa !== undefined ? Number(Number(sp.yield_mpa).toFixed(2)) : null,
    sp.fracture_mpa !== null && sp.fracture_mpa !== undefined
      ? Number(Number(sp.fracture_mpa).toFixed(2))
      : null,
    sp.wire_cte_ppm !== null && sp.wire_cte_ppm !== undefined
      ? Number(Number(sp.wire_cte_ppm).toFixed(3))
      : null,
    Number(Number(sp.haz_weakness).toFixed(4)),
    sp.test_mode,
    Number(Number(sp.load_magnitude).toFixed(4)),
    sp.test_mode === 'pull' ? Number(sp.hook_position) : -1,
    Boolean(sp.epoxy_enabled),
    Number(Number(sp.epoxy_modulus_gpa).toFixed(3)),
    Number(Number(sp.epoxy_cte_ppm).toFixed(3)),
    Number(Number(sp.service_years).toFixed(3)),
    Number(Number(sp.delta_temp_c).toFixed(2)),
    Number(Number(sp.cycles_per_day).toFixed(3)),
  ])
}

function buildWirebondBatchCases(wireSpecs, numNodes = 64) {
  const B = wireSpecs.length
  const N = numNodes
  const apex = 0.4
  const mSamples = 512

  const restPos = new Float32Array(B * N * 3)
  const initPos = new Float32Array(B * N * 3)
  const isPinned = new Float32Array(B * N)
  const stiffnessScale = new Float32Array(B * N)
  const sCoord = new Float32Array(B * N)
  const kStretch = new Float32Array(B * (N - 1))
  const kBend = new Float32Array(B * (N - 2))
  const kEpoxy = new Float32Array(B * N)
  const extForce = new Float32Array(B * N * 3)

  const eMpaVals = []
  const yieldMpaVals = []
  const fractureMpaVals = []
  const wireCteVals = []
  const strengthRetVals = []
  const spanVals = []
  const loopVals = []
  const dieVals = []
  const diamUmVals = []
  const diamMmVals = []
  const hazRawVals = []
  const hazEffVals = []
  const loadVals = []
  const hookNodes = []
  const thermalDispsMm = []
  const testModes = []
  const materials = []
  const serviceYearsVals = []
  const deltaTempVals = []
  const cyclesPerDayVals = []
  const epoxyEnabledVals = []
  const epoxyModVals = []
  const epoxyCteVals = []

  const bzPts = new Float64Array(mSamples * 3)
  const uD = new Float64Array(mSamples)
  const nfree = N - 4

  for (let b = 0; b < B; b++) {
    const s = wireSpecs[b]
    const mat = getMaterialSpec(s.material)
    const span = Number(s.span_mm ?? 2.0)
    const loopH = Number(s.loop_height_mm ?? 0.45)
    const dieH = Number(s.die_height_mm ?? 0.2)
    const diamUm = Number(s.wire_diameter_um ?? 25.0)
    const diamMm = diamUm * 1e-3
    const hazRaw = Number(s.haz_weakness ?? 0.65)
    const yrs = Math.max(0.0, Number(s.service_years ?? 0.0))
    const dtC = Math.max(0.0, Number(s.delta_temp_c ?? 85.0))
    const cpd = Math.max(0.1, Number(s.cycles_per_day ?? 2.0))
    const epOn = Boolean(s.epoxy_enabled)
    const epMod = Math.max(0.5, Number(s.epoxy_modulus_gpa ?? 16.0))
    const epCte = Number(s.epoxy_cte_ppm ?? 12.0)
    const eMpa = s.youngs_modulus_mpa != null ? Number(s.youngs_modulus_mpa) : mat.youngs_modulus_mpa
    const yMpa = s.yield_mpa != null ? Number(s.yield_mpa) : mat.yield_mpa
    const fMpa = s.fracture_mpa != null ? Number(s.fracture_mpa) : mat.fracture_mpa
    const wCte = s.wire_cte_ppm != null ? Number(s.wire_cte_ppm) : mat.cte_ppm_c
    const hazEff = Math.max(0.25, Math.min(1.0, hazRaw * (1.0 - 0.012 * yrs)))
    const ret = 1.0 / (1.0 + 0.018 * yrs)

    spanVals.push(span)
    loopVals.push(loopH)
    dieVals.push(dieH)
    diamUmVals.push(diamUm)
    diamMmVals.push(diamMm)
    hazRawVals.push(hazRaw)
    hazEffVals.push(hazEff)
    eMpaVals.push(eMpa)
    yieldMpaVals.push(yMpa)
    fractureMpaVals.push(fMpa)
    wireCteVals.push(wCte)
    strengthRetVals.push(ret)
    loadVals.push(Number(s.load_magnitude ?? 24.0))
    testModes.push(String(s.test_mode ?? 'pull'))
    materials.push(String(s.material ?? 'Gold'))
    serviceYearsVals.push(yrs)
    deltaTempVals.push(dtC)
    cyclesPerDayVals.push(cpd)
    epoxyEnabledVals.push(epOn)
    epoxyModVals.push(epMod)
    epoxyCteVals.push(epCte)

    const p0x = 0.0
    const p0z = 0.0
    let p1z = 1.65 * (loopH + 0.05 * dieH)
    const p2x = apex * span
    let p2z = 1.1 * (loopH + 0.05 * dieH)
    const p3x = span
    const p3z = -dieH

    let zMax = 1e-4
    for (let m = 0; m < mSamples; m++) {
      const t = m / (mSamples - 1)
      const omt = 1.0 - t
      const z =
        omt * omt * omt * p0z +
        3.0 * omt * omt * t * p1z +
        3.0 * omt * t * t * p2z +
        t * t * t * p3z
      if (z > zMax) zMax = z
    }
    const sc = loopH / zMax
    p1z *= sc
    p2z *= sc

    uD[0] = 0.0
    for (let m = 0; m < mSamples; m++) {
      const t = m / (mSamples - 1)
      const omt = 1.0 - t
      const b1 = 3.0 * omt * omt * t
      const b2 = 3.0 * omt * t * t
      const b3 = t * t * t
      const x = omt * omt * omt * p0x + b2 * p2x + b3 * p3x
      const z = omt * omt * omt * p0z + b1 * p1z + b2 * p2z + b3 * p3z
      bzPts[m * 3] = x
      bzPts[m * 3 + 1] = 0.0
      bzPts[m * 3 + 2] = z
      if (m > 0) {
        const dx = x - bzPts[(m - 1) * 3]
        const dz = z - bzPts[(m - 1) * 3 + 2]
        uD[m] = uD[m - 1] + Math.sqrt(dx * dx + dz * dz)
      }
    }
    const totalLen = Math.max(uD[mSamples - 1], 1e-8)
    for (let m = 0; m < mSamples; m++) {
      uD[m] /= totalLen
    }

    const rBase = b * N * 3
    let ptr = 1
    for (let n = 0; n < N; n++) {
      const ut = n / (N - 1)
      while (ptr < mSamples - 1 && uD[ptr] <= ut) {
        ptr++
      }
      const hi = Math.max(1, Math.min(mSamples - 1, ptr))
      const lo = hi - 1
      const denom = Math.max(uD[hi] - uD[lo], 1e-8)
      const w = (ut - uD[lo]) / denom
      const idx = rBase + n * 3
      restPos[idx] = bzPts[lo * 3] * (1.0 - w) + bzPts[hi * 3] * w
      restPos[idx + 1] = 0.0
      restPos[idx + 2] = bzPts[lo * 3 + 2] * (1.0 - w) + bzPts[hi * 3 + 2] * w

      sCoord[b * N + n] = ut
      isPinned[b * N + n] = n < 2 || n >= N - 2 ? 1.0 : 0.0
      stiffnessScale[b * N + n] = n >= 2 && n <= 8 ? hazEff : 1.0
    }
    restPos[rBase] = p0x
    restPos[rBase + 1] = 0.0
    restPos[rBase + 2] = p0z
    restPos[rBase + (N - 1) * 3] = p3x
    restPos[rBase + (N - 1) * 3 + 1] = 0.0
    restPos[rBase + (N - 1) * 3 + 2] = p3z

    for (let k = 0; k < N * 3; k++) {
      initPos[rBase + k] = restPos[rBase + k]
    }

    // Segment stiffness
    const eMod = eMpa * 1e3
    const area = Math.PI * (0.5 * diamMm) * (0.5 * diamMm)
    const inertia = (Math.PI * Math.pow(diamMm, 4)) / 64.0
    const rlen = new Float32Array(N - 1)
    let sumRlen = 0.0
    for (let i = 0; i < N - 1; i++) {
      const dx = restPos[rBase + (i + 1) * 3] - restPos[rBase + i * 3]
      const dy = restPos[rBase + (i + 1) * 3 + 1] - restPos[rBase + i * 3 + 1]
      const dz = restPos[rBase + (i + 1) * 3 + 2] - restPos[rBase + i * 3 + 2]
      const len = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz), 1e-8)
      rlen[i] = len
      sumRlen += len
      const segStiff = 0.5 * (stiffnessScale[b * N + i] + stiffnessScale[b * N + i + 1])
      kStretch[b * (N - 1) + i] = ((eMod * area) / len) * segStiff
    }
    for (let i = 0; i < N - 2; i++) {
      const alen = 0.5 * (rlen[i] + rlen[i + 1])
      kBend[b * (N - 2) + i] = (eMod * inertia) / alen
    }

    const meanRlen = sumRlen / (N - 1)
    if (epOn) {
      const kVal = epMod * 1e3 * diamMm * meanRlen * 0.45
      for (let n = 0; n < N; n++) {
        kEpoxy[b * N + n] = kVal * (1.0 - isPinned[b * N + n])
      }
    }

    // Aging CTE mismatch + external forces
    const pkgCte = epOn ? epCte : 17.0
    let agingDispMm = 0.0
    if (yrs > 0.0 || epOn) {
      const deltaCte = (Math.abs(pkgCte - 2.6) + 0.35 * Math.abs(wCte - pkgCte)) * 1e-6
      agingDispMm = span * deltaCte * dtC * ((epOn ? 0.22 : 0.0) + 0.14 * Math.sqrt(yrs))
      initPos[rBase + (N - 2) * 3] += agingDispMm
      initPos[rBase + (N - 1) * 3] += agingDispMm
    }

    const mode = testModes[b]
    const loadVal = loadVals[b]
    if (mode === 'pull') {
      const hookIdx = Math.max(20, Math.min(44, Math.round(s.hook_position ?? 32)))
      extForce[rBase + hookIdx * 3 + 2] = loadVal
      hookNodes.push(hookIdx)
      thermalDispsMm.push(agingDispMm)
    } else if (mode === 'thermal') {
      const dispMm = loadVal * 1e-3
      initPos[rBase + (N - 2) * 3] += dispMm
      initPos[rBase + (N - 1) * 3] += dispMm
      hookNodes.push(-1)
      thermalDispsMm.push(dispMm + agingDispMm)
    } else {
      const sweepScale = epOn ? 1.25 : 1.0
      const fPerNode = (loadVal * sweepScale) / nfree
      for (let n = 0; n < N; n++) {
        extForce[rBase + n * 3 + 1] = fPerNode * (1.0 - isPinned[b * N + n])
      }
      hookNodes.push(-1)
      thermalDispsMm.push(agingDispMm)
    }
  }

  return {
    B,
    N,
    initPos,
    restPos,
    isPinned,
    stiffnessScale,
    sCoord,
    kStretch,
    kBend,
    kEpoxy,
    extForce,
    hasEpoxy: epoxyEnabledVals.some(Boolean),
    spansMm: spanVals,
    loopHeightsMm: loopVals,
    dieHeightsMm: dieVals,
    wireDiametersUm: diamUmVals,
    wireDiamMm: diamMmVals,
    hazWeaknesses: hazRawVals,
    loadMagnitudes: loadVals,
    hookNodes,
    thermalDispsMm,
    testModes,
    materials,
    youngsModulusMpa: eMpaVals,
    yieldMpa: yieldMpaVals,
    fractureMpa: fractureMpaVals,
    wireCtePpm: wireCteVals,
    strengthRetention: strengthRetVals,
    serviceYears: serviceYearsVals,
    deltaTempC: deltaTempVals,
    cyclesPerDay: cyclesPerDayVals,
    epoxyEnabled: epoxyEnabledVals,
    epoxyCtePpm: epoxyCteVals,
  }
}

function precomputeWireRest(B, N, params) {
  const { restPos, stiffnessScale, kBend, isPinned } = params
  const rlen = new Float32Array(B * (N - 1))
  const rtCurv = new Float32Array(B * (N - 2) * 3)
  const wb = new Float32Array(B * (N - 2))
  const stiffMid = new Float32Array(B * (N - 2))
  const lSeg = new Float32Array(B)
  const diagBase = new Float32Array(B * (N - 1))
  const mFree = new Float32Array(B * N)

  const rt = new Float32Array((N - 1) * 3)
  for (let b = 0; b < B; b++) {
    const rBase = b * N * 3
    let sumLen = 0.0
    for (let i = 0; i < N - 1; i++) {
      const dx = restPos[rBase + (i + 1) * 3] - restPos[rBase + i * 3]
      const dy = restPos[rBase + (i + 1) * 3 + 1] - restPos[rBase + i * 3 + 1]
      const dz = restPos[rBase + (i + 1) * 3 + 2] - restPos[rBase + i * 3 + 2]
      const len = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz), 1e-8)
      rlen[b * (N - 1) + i] = len
      sumLen += len
      rt[i * 3] = dx / len
      rt[i * 3 + 1] = dy / len
      rt[i * 3 + 2] = dz / len
    }
    lSeg[b] = sumLen / (N - 1)
    for (let i = 0; i < N - 2; i++) {
      const cOff = (b * (N - 2) + i) * 3
      rtCurv[cOff] = rt[(i + 1) * 3] - rt[i * 3]
      rtCurv[cOff + 1] = rt[(i + 1) * 3 + 1] - rt[i * 3 + 1]
      rtCurv[cOff + 2] = rt[(i + 1) * 3 + 2] - rt[i * 3 + 2]
      const s = stiffnessScale[b * N + i + 1]
      stiffMid[b * (N - 2) + i] = s
      wb[b * (N - 2) + i] = kBend[b * (N - 2) + i] * s
    }
    for (let n = 0; n < N; n++) {
      mFree[b * N + n] = 1.0 - isPinned[b * N + n]
    }
    for (let i = 0; i < N - 1; i++) {
      diagBase[b * (N - 1) + i] = mFree[b * N + i] + mFree[b * N + i + 1] + 1e-4
    }
  }
  return { rlen, rtCurv, wb, stiffMid, lSeg, diagBase, mFree }
}

function computeEnergyArr(p, params, pre) {
  const { B, N, restPos, kStretch, extForce, kEpoxy, hasEpoxy } = params
  const { rlen, rtCurv, wb } = pre
  const out = new Float64Array(B)
  const diff = new Float64Array((N - 1) * 3)
  const tang = new Float64Array((N - 1) * 3)

  for (let b = 0; b < B; b++) {
    const pBase = b * N * 3
    let eS = 0.0
    for (let i = 0; i < N - 1; i++) {
      const dx = p[pBase + (i + 1) * 3] - p[pBase + i * 3]
      const dy = p[pBase + (i + 1) * 3 + 1] - p[pBase + i * 3 + 1]
      const dz = p[pBase + (i + 1) * 3 + 2] - p[pBase + i * 3 + 2]
      diff[i * 3] = dx
      diff[i * 3 + 1] = dy
      diff[i * 3 + 2] = dz
      const slen = Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-16)
      tang[i * 3] = dx / slen
      tang[i * 3 + 1] = dy / slen
      tang[i * 3 + 2] = dz / slen
      const dl = slen - rlen[b * (N - 1) + i]
      eS += 0.5 * kStretch[b * (N - 1) + i] * dl * dl
    }
    let eB = 0.0
    for (let i = 0; i < N - 2; i++) {
      const cOff = (b * (N - 2) + i) * 3
      const dcx = tang[(i + 1) * 3] - tang[i * 3] - rtCurv[cOff]
      const dcy = tang[(i + 1) * 3 + 1] - tang[i * 3 + 1] - rtCurv[cOff + 1]
      const dcz = tang[(i + 1) * 3 + 2] - tang[i * 3 + 2] - rtCurv[cOff + 2]
      eB += 0.5 * wb[b * (N - 2) + i] * (dcx * dcx + dcy * dcy + dcz * dcz)
    }
    let eE = 0.0
    let eEp = 0.0
    for (let n = 0; n < N; n++) {
      const idx = pBase + n * 3
      const ux = p[idx] - restPos[idx]
      const uy = p[idx + 1] - restPos[idx + 1]
      const uz = p[idx + 2] - restPos[idx + 2]
      eE -= extForce[idx] * ux + extForce[idx + 1] * uy + extForce[idx + 2] * uz
      if (hasEpoxy) {
        eEp += 0.5 * kEpoxy[b * N + n] * (ux * ux + uy * uy + uz * uz)
      }
    }
    out[b] = eS + eB + eE + eEp
  }
  return out
}

function computeForcesArr(p, params, pre, outForce) {
  const { B, N, restPos, kStretch, extForce, kEpoxy, hasEpoxy } = params
  const { rlen, rtCurv, wb, mFree } = pre
  const diff = new Float64Array((N - 1) * 3)
  const slen = new Float64Array(N - 1)
  const tang = new Float64Array((N - 1) * 3)
  const gT = new Float64Array((N - 1) * 3)
  const gDiff = new Float64Array((N - 1) * 3)

  for (let b = 0; b < B; b++) {
    const pBase = b * N * 3
    for (let i = 0; i < N - 1; i++) {
      const dx = p[pBase + (i + 1) * 3] - p[pBase + i * 3]
      const dy = p[pBase + (i + 1) * 3 + 1] - p[pBase + i * 3 + 1]
      const dz = p[pBase + (i + 1) * 3 + 2] - p[pBase + i * 3 + 2]
      diff[i * 3] = dx
      diff[i * 3 + 1] = dy
      diff[i * 3 + 2] = dz
      const s = Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-16)
      slen[i] = s
      tang[i * 3] = dx / s
      tang[i * 3 + 1] = dy / s
      tang[i * 3 + 2] = dz / s
      gT[i * 3] = 0.0
      gT[i * 3 + 1] = 0.0
      gT[i * 3 + 2] = 0.0
    }
    for (let i = 0; i < N - 2; i++) {
      const cOff = (b * (N - 2) + i) * 3
      const w = wb[b * (N - 2) + i]
      const gcx = w * (tang[(i + 1) * 3] - tang[i * 3] - rtCurv[cOff])
      const gcy = w * (tang[(i + 1) * 3 + 1] - tang[i * 3 + 1] - rtCurv[cOff + 1])
      const gcz = w * (tang[(i + 1) * 3 + 2] - tang[i * 3 + 2] - rtCurv[cOff + 2])
      gT[(i + 1) * 3] += gcx
      gT[(i + 1) * 3 + 1] += gcy
      gT[(i + 1) * 3 + 2] += gcz
      gT[i * 3] -= gcx
      gT[i * 3 + 1] -= gcy
      gT[i * 3 + 2] -= gcz
    }
    for (let i = 0; i < N - 1; i++) {
      const tx = tang[i * 3]
      const ty = tang[i * 3 + 1]
      const tz = tang[i * 3 + 2]
      const gsScale = kStretch[b * (N - 1) + i] * (slen[i] - rlen[b * (N - 1) + i])
      const gtx = gT[i * 3]
      const gty = gT[i * 3 + 1]
      const gtz = gT[i * 3 + 2]
      const dot = gtx * tx + gty * ty + gtz * tz
      const invS = 1.0 / slen[i]
      gDiff[i * 3] = gsScale * tx + (gtx - dot * tx) * invS
      gDiff[i * 3 + 1] = gsScale * ty + (gty - dot * ty) * invS
      gDiff[i * 3 + 2] = gsScale * tz + (gtz - dot * tz) * invS
    }
    for (let n = 0; n < N; n++) {
      const idx = pBase + n * 3
      const free = mFree[b * N + n]
      if (free === 0) {
        outForce[idx] = 0
        outForce[idx + 1] = 0
        outForce[idx + 2] = 0
        continue
      }
      let fx = extForce[idx]
      let fy = extForce[idx + 1]
      let fz = extForce[idx + 2]
      if (n < N - 1) {
        fx += gDiff[n * 3]
        fy += gDiff[n * 3 + 1]
        fz += gDiff[n * 3 + 2]
      }
      if (n > 0) {
        fx -= gDiff[(n - 1) * 3]
        fy -= gDiff[(n - 1) * 3 + 1]
        fz -= gDiff[(n - 1) * 3 + 2]
      }
      if (hasEpoxy) {
        const kep = kEpoxy[b * N + n]
        fx -= kep * (p[idx] - restPos[idx])
        fy -= kep * (p[idx + 1] - restPos[idx + 1])
        fz -= kep * (p[idx + 2] - restPos[idx + 2])
      }
      outForce[idx] = fx
      outForce[idx + 1] = fy
      outForce[idx + 2] = fz
    }
  }
}

function projectInextensibleArr(p, rawD, params, pre, outDb) {
  const { B, N } = params
  const { diagBase, mFree } = pre
  const mDim = N - 1
  const tang = new Float64Array(mDim * 3)
  const off = new Float64Array(mDim - 1)
  const rhs = new Float64Array(mDim)
  const c = new Float64Array(mDim - 1)
  const d = new Float64Array(mDim)
  const lam = new Float64Array(mDim)

  for (let b = 0; b < B; b++) {
    const pBase = b * N * 3
    for (let i = 0; i < mDim; i++) {
      const dx = p[pBase + (i + 1) * 3] - p[pBase + i * 3]
      const dy = p[pBase + (i + 1) * 3 + 1] - p[pBase + i * 3 + 1]
      const dz = p[pBase + (i + 1) * 3 + 2] - p[pBase + i * 3 + 2]
      const slen = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz), 1e-8)
      const tx = dx / slen
      const ty = dy / slen
      const tz = dz / slen
      tang[i * 3] = tx
      tang[i * 3 + 1] = ty
      tang[i * 3 + 2] = tz
      const rdx = rawD[pBase + (i + 1) * 3] - rawD[pBase + i * 3]
      const rdy = rawD[pBase + (i + 1) * 3 + 1] - rawD[pBase + i * 3 + 1]
      const rdz = rawD[pBase + (i + 1) * 3 + 2] - rawD[pBase + i * 3 + 2]
      rhs[i] = tx * rdx + ty * rdy + tz * rdz
    }
    for (let i = 0; i < mDim - 1; i++) {
      const dot =
        tang[i * 3] * tang[(i + 1) * 3] +
        tang[i * 3 + 1] * tang[(i + 1) * 3 + 1] +
        tang[i * 3 + 2] * tang[(i + 1) * 3 + 2]
      off[i] = -mFree[b * N + i + 1] * dot
    }

    // Thomas tridiagonal solve
    const db0 = diagBase[b * mDim]
    c[0] = off[0] / db0
    d[0] = rhs[0] / db0
    for (let i = 1; i < mDim - 1; i++) {
      const invB = 1.0 / (diagBase[b * mDim + i] - off[i - 1] * c[i - 1])
      c[i] = off[i] * invB
      d[i] = (rhs[i] - off[i - 1] * d[i - 1]) * invB
    }
    const invLast = 1.0 / (diagBase[b * mDim + mDim - 1] - off[mDim - 2] * c[mDim - 2])
    d[mDim - 1] = (rhs[mDim - 1] - off[mDim - 2] * d[mDim - 2]) * invLast
    lam[mDim - 1] = d[mDim - 1]
    for (let i = mDim - 2; i >= 0; i--) {
      lam[i] = d[i] - c[i] * lam[i + 1]
    }

    for (let n = 0; n < N; n++) {
      const idx = pBase + n * 3
      outDb[idx] = rawD[idx]
      outDb[idx + 1] = rawD[idx + 1]
      outDb[idx + 2] = rawD[idx + 2]
    }
    for (let i = 0; i < mDim; i++) {
      const cx = lam[i] * tang[i * 3]
      const cy = lam[i] * tang[i * 3 + 1]
      const cz = lam[i] * tang[i * 3 + 2]
      const mf0 = mFree[b * N + i]
      const mf1 = mFree[b * N + i + 1]
      const i0 = pBase + i * 3
      const i1 = pBase + (i + 1) * 3
      outDb[i0] = (outDb[i0] + mf0 * cx) * mf0
      outDb[i0 + 1] = (outDb[i0 + 1] + mf0 * cy) * mf0
      outDb[i0 + 2] = (outDb[i0 + 2] + mf0 * cz) * mf0
      outDb[i1] = (outDb[i1] - mf1 * cx) * mf1
      outDb[i1 + 1] = (outDb[i1 + 1] - mf1 * cy) * mf1
      outDb[i1 + 2] = (outDb[i1 + 2] - mf1 * cz) * mf1
    }
    for (let n = 0; n < N; n++) {
      const idx = pBase + n * 3
      const mf = mFree[b * N + n]
      outDb[idx] *= mf
      outDb[idx + 1] *= mf
      outDb[idx + 2] *= mf
    }
  }
}

function directionalNewtonArr(p, ft, dVec, maxStepFactor, params, pre, outDx) {
  const { B, N } = params
  const { lSeg } = pre
  const pEps = new Float32Array(B * N * 3)
  const fe = new Float32Array(B * N * 3)
  const du = new Float32Array(B * N * 3)
  const isActive = new Uint8Array(B)
  let anyActive = false

  for (let b = 0; b < B; b++) {
    const base = b * N * 3
    let sumSq = 0.0
    for (let k = 0; k < N * 3; k++) {
      const v = dVec[base + k]
      sumSq += v * v
    }
    const dn = Math.sqrt(sumSq + 1e-16)
    if (dn > 1e-12) {
      isActive[b] = 1
      anyActive = true
      const invDn = 1.0 / dn
      for (let k = 0; k < N * 3; k++) {
        const u = dVec[base + k] * invDn
        du[base + k] = u
        pEps[base + k] = p[base + k] + 1e-4 * u
      }
    } else {
      for (let k = 0; k < N * 3; k++) {
        pEps[base + k] = p[base + k]
      }
    }
  }

  if (!anyActive) {
    outDx.fill(0)
    return
  }

  computeForcesArr(pEps, params, pre, fe)

  for (let b = 0; b < B; b++) {
    const base = b * N * 3
    if (!isActive[b]) {
      for (let k = 0; k < N * 3; k++) outDx[base + k] = 0
      continue
    }
    let gd = 0.0
    let diffDot = 0.0
    for (let k = 0; k < N * 3; k++) {
      const f0 = ft[base + k]
      const f1 = fe[base + k]
      const u = du[base + k]
      gd += f0 * u
      diffDot += (f0 - f1) * u
    }
    const curv = Math.max(diffDot / 1e-4, 1.0)
    const maxStep = maxStepFactor * lSeg[b]
    const alpha = Math.max(-maxStep, Math.min(maxStep, gd / curv))
    for (let k = 0; k < N * 3; k++) {
      outDx[base + k] = alpha * du[base + k]
    }
  }
}

function matmulGreenBatch(greenMat, vec, freeMask, B, N, out) {
  for (let b = 0; b < B; b++) {
    const vBase = b * N * 3
    for (let i = 0; i < N; i++) {
      const mf = freeMask[b * N + i]
      const oIdx = vBase + i * 3
      if (mf === 0) {
        out[oIdx] = 0
        out[oIdx + 1] = 0
        out[oIdx + 2] = 0
        continue
      }
      let sx = 0.0
      let sy = 0.0
      let sz = 0.0
      const gRow = i * N
      for (let j = 0; j < N; j++) {
        const g = greenMat[gRow + j]
        if (g === 0) continue
        const jIdx = vBase + j * 3
        sx += g * vec[jIdx]
        sy += g * vec[jIdx + 1]
        sz += g * vec[jIdx + 2]
      }
      out[oIdx] = sx
      out[oIdx + 1] = sy
      out[oIdx + 2] = sz
    }
  }
}

function reshapeWireFrame(arr, B, N) {
  const perWire = []
  for (let b = 0; b < B; b++) {
    const base = b * N * 3
    const pts = new Array(N)
    for (let n = 0; n < N; n++) {
      const idx = base + n * 3
      pts[n] = [
        Math.round(arr[idx] * 1e5) / 1e5,
        Math.round(arr[idx + 1] * 1e5) / 1e5,
        Math.round(arr[idx + 2] * 1e5) / 1e5,
      ]
    }
    perWire.push(pts)
  }
  return perWire
}

function computeBatchStrainAndStressArr(pos, params) {
  const { B, N, restPos, wireDiamMm, materials, testModes, hookNodes, youngsModulusMpa, yieldMpa, fractureMpa, strengthRetention } =
    params
  const eps = 1e-8
  const results = []

  const sax = new Float64Array(N - 1)
  const tang = new Float64Array((N - 1) * 3)
  const rt = new Float64Array((N - 1) * 3)
  const rlen = new Float64Array(N - 1)

  for (let b = 0; b < B; b++) {
    const base = b * N * 3
    for (let i = 0; i < N - 1; i++) {
      const dx = pos[base + (i + 1) * 3] - pos[base + i * 3]
      const dy = pos[base + (i + 1) * 3 + 1] - pos[base + i * 3 + 1]
      const dz = pos[base + (i + 1) * 3 + 2] - pos[base + i * 3 + 2]
      const sl = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz), eps)

      const rdx = restPos[base + (i + 1) * 3] - restPos[base + i * 3]
      const rdy = restPos[base + (i + 1) * 3 + 1] - restPos[base + i * 3 + 1]
      const rdz = restPos[base + (i + 1) * 3 + 2] - restPos[base + i * 3 + 2]
      const rl = Math.max(Math.sqrt(rdx * rdx + rdy * rdy + rdz * rdz), eps)
      rlen[i] = rl
      sax[i] = Math.abs(sl - rl) / rl
      tang[i * 3] = dx / sl
      tang[i * 3 + 1] = dy / sl
      tang[i * 3 + 2] = dz / sl
      rt[i * 3] = rdx / rl
      rt[i * 3 + 1] = rdy / rl
      rt[i * 3 + 2] = rdz / rl
    }

    const rad = 0.5 * wireDiamMm[b]
    const eMpa = youngsModulusMpa[b]
    const nodeAxial = new Array(N)
    const nodeBending = new Array(N)
    const nodeStrains = new Array(N)
    const nodeStresses = new Array(N)

    let critNode = 0
    let maxStress = -1

    for (let n = 0; n < N; n++) {
      let ax = 0.0
      if (n === 0) ax = sax[0]
      else if (n === N - 1) ax = sax[N - 2]
      else ax = 0.5 * (sax[n - 1] + sax[n])

      let bend = 0.0
      if (n > 0 && n < N - 1) {
        const i = n - 1
        const dcx = (tang[(i + 1) * 3] - tang[i * 3]) - (rt[(i + 1) * 3] - rt[i * 3])
        const dcy = (tang[(i + 1) * 3 + 1] - tang[i * 3 + 1]) - (rt[(i + 1) * 3 + 1] - rt[i * 3 + 1])
        const dcz = (tang[(i + 1) * 3 + 2] - tang[i * 3 + 2]) - (rt[(i + 1) * 3 + 2] - rt[i * 3 + 2])
        const dc = Math.sqrt(dcx * dcx + dcy * dcy + dcz * dcz)
        const alen = Math.max(0.5 * (rlen[i] + rlen[i + 1]), eps)
        bend = rad * (dc / alen)
      }

      const tot = ax + bend
      const strainPct = tot * 100.0
      const stressMpa = tot * eMpa
      nodeAxial[n] = Math.round(ax * 100.0 * 1e5) / 1e5
      nodeBending[n] = Math.round(bend * 100.0 * 1e5) / 1e5
      nodeStrains[n] = Math.round(strainPct * 1e5) / 1e5
      nodeStresses[n] = Math.round(stressMpa * 1e3) / 1e3
      if (stressMpa > maxStress) {
        maxStress = stressMpa
        critNode = n
      }
    }

    const effYield = yieldMpa[b] * strengthRetention[b]
    const effFrac = fractureMpa[b] * strengthRetention[b]
    let status = 'Safe'
    if (maxStress >= effFrac) status = 'Fracture Risk'
    else if (maxStress >= effYield) status = 'Yield Warning'

    const mode = testModes[b]
    const hookIdx = hookNodes[b]
    let critZone = 'Wedge Bond Heel'
    if (critNode <= 1) critZone = 'Ball Bond Base'
    else if (critNode <= 8) critZone = 'Ball Neck / HAZ'
    else if (critNode <= 22) critZone = 'Rising Loop'
    else if (critNode <= 42) critZone = mode === 'pull' && Math.abs(critNode - hookIdx) <= 3 ? 'Hook Contact' : 'Loop Apex'
    else if (critNode <= 59) critZone = 'Descending Span'

    results.push({
      material: materials[b],
      node_axial_strains: nodeAxial,
      node_bending_strains: nodeBending,
      node_strains: nodeStrains,
      node_stresses_mpa: nodeStresses,
      max_strain_pct: Math.round(nodeStrains[critNode] * 1e4) / 1e4,
      max_stress_mpa: Math.round(maxStress * 1e2) / 1e2,
      critical_node: critNode,
      critical_zone: critZone,
      safety_status: status,
    })
  }
  return results
}

function computeAgingTimeline({
  baseStressMpa,
  baseStrainPct,
  fractureMpa,
  serviceYears,
  deltaTempC,
  cyclesPerDay,
  epoxyEnabled,
  epoxyCtePpm = 12.0,
  wireCtePpm = 14.2,
}) {
  const horizon = Math.max(10, Math.ceil(serviceYears))
  const pkgCte = epoxyEnabled ? epoxyCtePpm : 17.0
  const cteGap = Math.abs(pkgCte - 2.6) + 0.35 * Math.abs(wireCtePpm - pkgCte)
  const cycStrainPct =
    Math.max(baseStrainPct, 0.04) + cteGap * 1e-4 * deltaTempC * (epoxyEnabled ? 0.28 : 0.18)
  const nF = Math.max(40.0, 2200.0 / Math.pow(Math.max(cycStrainPct, 0.08), 1.95))

  const timeline = []
  for (let yr = 0; yr <= horizon; yr++) {
    const cycles = yr * 365.0 * cyclesPerDay
    const creepFactor = 1.0 + 0.032 * Math.sqrt(yr) * (deltaTempC / 85.0)
    const yrStrain =
      baseStrainPct * creepFactor + cteGap * 1e-4 * deltaTempC * 0.08 * Math.sqrt(yr)
    const yrStress = baseStressMpa * creepFactor
    const effFrac = fractureMpa / (1.0 + 0.018 * yr)
    const stressRatio = Math.max(0.0, yrStress / Math.max(effFrac, 1.0))
    const damagePct = Math.min(
      100.0,
      100.0 * ((cycles / nF) * (0.25 + 0.75 * Math.pow(stressRatio, 1.4)))
    )
    const remLife = Math.max(0.0, 100.0 - damagePct)
    timeline.push({
      year: yr,
      cycles: Math.round(cycles),
      strain_pct: Math.round(yrStrain * 1000) / 1000,
      stress_mpa: Math.round(yrStress * 10) / 10,
      fatigue_damage_pct: Math.round(damagePct * 100) / 100,
      remaining_life_pct: Math.round(remLife * 10) / 10,
    })
  }
  return timeline
}

export async function initBrowserSolver() {
  if (solverState.initialized) return solverState.health
  if (initPromise) return initPromise

  initPromise = (async () => {
    const greens = buildRodGreens(DEFAULT_SOLVER_CONFIG.num_nodes, 2, 2)
    let cfg = { ...DEFAULT_SOLVER_CONFIG }

    try {
      const res = await fetch('./models/wibo_config.json')
      if (res.ok) {
        const json = await res.json()
        cfg = {
          model_name: json.model_name || DEFAULT_SOLVER_CONFIG.model_name,
          num_parameters: json.num_parameters || DEFAULT_SOLVER_CONFIG.num_parameters,
          num_nodes: json.model?.num_nodes || DEFAULT_SOLVER_CONFIG.num_nodes,
          ax_weight: json.solver?.ax_weight ?? DEFAULT_SOLVER_CONFIG.ax_weight,
          max_line_search_halvings:
            json.solver?.max_line_search_halvings ?? DEFAULT_SOLVER_CONFIG.max_line_search_halvings,
        }
      }
    } catch {
      // keep default config
    }

    const ort = typeof window !== 'undefined' ? window.ort : null
    if (ort && ort.env && ort.env.wasm) {
      try {
        ort.env.wasm.numThreads = 1
        ort.env.wasm.proxy = false
        const session = await ort.InferenceSession.create('./models/wibo_v1.0_85k.onnx', {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        })
        // Warmup run (1 batch, 64 nodes)
        const zero3 = new ort.Tensor('float32', new Float32Array(64 * 3), [1, 64, 3])
        const zero1 = new ort.Tensor('float32', new Float32Array(64), [1, 64, 1])
        await session.run({
          pos: zero3,
          f_t: zero3,
          f_prev: zero3,
          dx_prev: zero3,
          stiffness_scale: zero1,
          is_pinned: zero1,
          s_coord: zero1,
        })
        solverState = {
          initialized: true,
          session,
          greens,
          config: cfg,
          health: {
            status: 'ok',
            model_loaded: true,
            solver_mode: 'onnx',
            runtime_engine: 'onnx-web',
            model_name: cfg.model_name,
            num_parameters: cfg.num_parameters,
            materials: MATERIALS,
          },
        }
        return solverState.health
      } catch (err) {
        console.warn('[WiBOnet] ONNX Web init failed, using JS solver fallback:', err)
      }
    }

    solverState = {
      initialized: true,
      session: null,
      greens,
      config: cfg,
      health: {
        status: 'ok',
        model_loaded: false,
        solver_mode: 'fallback',
        runtime_engine: 'fallback-js',
        model_name: `${cfg.model_name} (JS Fallback)`,
        num_parameters: 0,
        materials: MATERIALS,
      },
    }
    return solverState.health
  })()

  return initPromise
}

async function solveBatch(params, numSteps, signal, onProgress) {
  const { B, N, initPos, stiffnessScale, isPinned, sCoord } = params
  const { greens, session, config } = solverState
  const maxHalvings = config.max_line_search_halvings || 4
  const axWeight = config.ax_weight ?? 0.83727348
  const useOnnx = Boolean(session && typeof window !== 'undefined' && window.ort)
  const ort = useOnnx ? window.ort : null

  const pre = precomputeWireRest(B, N, params)
  let p = new Float32Array(initPos)
  let fp = new Float32Array(B * N * 3)
  let dxp = new Float32Array(B * N * 3)
  const ft = new Float32Array(B * N * 3)
  const rawD = new Float32Array(B * N * 3)
  const db = new Float32Array(B * N * 3)
  const dxb = new Float32Array(B * N * 3)
  const dax = new Float32Array(B * N * 3)
  const dxa = new Float32Array(B * N * 3)
  const dx = new Float32Array(B * N * 3)
  const candP = new Float32Array(B * N * 3)

  const alphas = []
  const halvingSteps = useOnnx ? maxHalvings + 1 : maxHalvings + 2
  for (let k = 0; k < halvingSteps; k++) {
    alphas.push(Math.pow(0.5, k))
  }

  let curE = computeEnergyArr(p, params, pre)
  const eHist = [Array.from(curE)]
  const stepFrames = [new Float32Array(p)]

  const stiffTensor = useOnnx ? new ort.Tensor('float32', stiffnessScale, [B, N, 1]) : null
  const pinTensor = useOnnx ? new ort.Tensor('float32', isPinned, [B, N, 1]) : null
  const sTensor = useOnnx ? new ort.Tensor('float32', sCoord, [B, N, 1]) : null

  for (let step = 0; step < numSteps; step++) {
    if (signal?.aborted) {
      throw new DOMException('Aborted', 'AbortError')
    }
    if (onProgress) {
      onProgress(Math.round(14 + ((step + 1) / Math.max(1, numSteps)) * 80))
    }

    computeForcesArr(p, params, pre, ft)
    let maxF = 0.0
    for (let b = 0; b < B; b++) {
      const base = b * N * 3
      for (let n = 0; n < N; n++) {
        const fx = ft[base + n * 3]
        const fy = ft[base + n * 3 + 1]
        const fz = ft[base + n * 3 + 2]
        const fn = Math.sqrt(fx * fx + fy * fy + fz * fz)
        if (fn > maxF) maxF = fn
      }
    }

    if (maxF < 1e-9) {
      eHist.push(Array.from(curE))
      stepFrames.push(new Float32Array(p))
      continue
    }

    if (useOnnx) {
      const res = await session.run({
        pos: new ort.Tensor('float32', p, [B, N, 3]),
        f_t: new ort.Tensor('float32', ft, [B, N, 3]),
        f_prev: new ort.Tensor('float32', fp, [B, N, 3]),
        dx_prev: new ort.Tensor('float32', dxp, [B, N, 3]),
        stiffness_scale: stiffTensor,
        is_pinned: pinTensor,
        s_coord: sTensor,
      })
      if (signal?.aborted) {
        throw new DOMException('Aborted', 'AbortError')
      }
      const outName = session.outputNames[0]
      rawD.set(res[outName].data)
    } else {
      matmulGreenBatch(greens.gBend, ft, pre.mFree, B, N, rawD)
    }

    projectInextensibleArr(p, rawD, params, pre, db)
    directionalNewtonArr(p, ft, db, 6.0, params, pre, dxb)
    matmulGreenBatch(greens.gAx, ft, pre.mFree, B, N, dax)
    directionalNewtonArr(p, ft, dax, 3.0, params, pre, dxa)

    const axW = useOnnx ? axWeight : 0.82
    for (let k = 0; k < B * N * 3; k++) {
      dx[k] = dxb[k] + axW * dxa[k]
    }

    const bestAlpha = new Float32Array(B)
    const accepted = new Uint8Array(B)
    const newE = new Float64Array(curE)

    for (const alpha of alphas) {
      for (let k = 0; k < B * N * 3; k++) {
        candP[k] = p[k] + alpha * dx[k]
      }
      const candE = computeEnergyArr(candP, params, pre)
      let allDone = true
      for (let b = 0; b < B; b++) {
        if (!accepted[b] && candE[b] < curE[b]) {
          bestAlpha[b] = alpha
          newE[b] = candE[b]
          accepted[b] = 1
        }
        if (!accepted[b]) allDone = false
      }
      if (allDone) break
    }

    const nextP = new Float32Array(B * N * 3)
    const appliedDx = new Float32Array(B * N * 3)
    for (let b = 0; b < B; b++) {
      const ba = bestAlpha[b]
      const base = b * N * 3
      for (let k = 0; k < N * 3; k++) {
        const ad = ba * dx[base + k]
        appliedDx[base + k] = ad
        nextP[base + k] = p[base + k] + ad
      }
    }

    p = nextP
    curE = newE
    fp.set(ft)
    dxp.set(appliedDx)
    eHist.push(Array.from(curE))
    stepFrames.push(new Float32Array(p))

    // Yield to browser event loop so loading bar and camera stay responsive
    await new Promise((resolve) => setTimeout(resolve, 0))
  }

  return {
    finalPos: p,
    stepFrames,
    energyHistory: eHist,
  }
}

export async function simulateInBrowser(req, { signal, onProgress } = {}) {
  await initBrowserSolver()
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError')
  }

  const t0 = performance.now()
  const wireSpecs = makeWirebondSpecs(req)
  const batchSize = wireSpecs.length
  const numSteps = Math.max(1, Math.min(40, Math.round(req.num_steps ?? 10)))
  const returnAll = Boolean(req.return_all_frames)

  // Deduplicate identical physics slots
  const sigToUidx = new Map()
  const uniqueSpecs = []
  const wireToUidx = []
  for (const sp of wireSpecs) {
    const sig = physicsSignature(sp)
    if (!sigToUidx.has(sig)) {
      sigToUidx.set(sig, uniqueSpecs.length)
      uniqueSpecs.push(sp)
    }
    wireToUidx.push(sigToUidx.get(sig))
  }

  const uniqueCount = uniqueSpecs.length
  const params = buildWirebondBatchCases(uniqueSpecs, DEFAULT_SOLVER_CONFIG.num_nodes)
  const { finalPos, stepFrames, energyHistory } = await solveBatch(params, numSteps, signal, onProgress)
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError')
  }

  const runtimeMs = Math.round((performance.now() - t0) * 100) / 100
  const msPerWire = Math.round((runtimeMs / batchSize) * 100) / 100

  const finalMetricsList = computeBatchStrainAndStressArr(finalPos, params)
  const uFrames = Array.from({ length: uniqueCount }, () => [])
  const uFrameStrains = Array.from({ length: uniqueCount }, () => [])
  const uFrameStresses = Array.from({ length: uniqueCount }, () => [])
  const zeros64 = new Array(params.N).fill(0.0)

  if (returnAll) {
    for (let fIdx = 0; fIdx < stepFrames.length; fIdx++) {
      const fArr = stepFrames[fIdx]
      const fPts = reshapeWireFrame(fArr, uniqueCount, params.N)
      if (fIdx === 0) {
        for (let u = 0; u < uniqueCount; u++) {
          uFrames[u].push(fPts[u])
          uFrameStrains[u].push(zeros64)
          uFrameStresses[u].push(zeros64)
        }
      } else if (fIdx === stepFrames.length - 1) {
        for (let u = 0; u < uniqueCount; u++) {
          uFrames[u].push(fPts[u])
          uFrameStrains[u].push(finalMetricsList[u].node_strains)
          uFrameStresses[u].push(finalMetricsList[u].node_stresses_mpa)
        }
      } else {
        const fMetrics = computeBatchStrainAndStressArr(fArr, params)
        for (let u = 0; u < uniqueCount; u++) {
          uFrames[u].push(fPts[u])
          uFrameStrains[u].push(fMetrics[u].node_strains)
          uFrameStresses[u].push(fMetrics[u].node_stresses_mpa)
        }
      }
    }
  } else {
    const f0Pts = reshapeWireFrame(stepFrames[0], uniqueCount, params.N)
    const fEndPts = reshapeWireFrame(stepFrames[stepFrames.length - 1], uniqueCount, params.N)
    for (let u = 0; u < uniqueCount; u++) {
      uFrames[u].push(f0Pts[u], fEndPts[u])
      uFrameStrains[u].push(zeros64, finalMetricsList[u].node_strains)
      uFrameStresses[u].push(zeros64, finalMetricsList[u].node_stresses_mpa)
    }
  }

  const restPtsAll = reshapeWireFrame(params.restPos, uniqueCount, params.N)
  const finalPtsAll = reshapeWireFrame(finalPos, uniqueCount, params.N)

  const uniqueTemplates = []
  for (let u = 0; u < uniqueCount; u++) {
    const fm = finalMetricsList[u]
    const agingCurve = computeAgingTimeline({
      baseStressMpa: fm.max_stress_mpa,
      baseStrainPct: fm.max_strain_pct,
      fractureMpa: params.fractureMpa[u],
      serviceYears: params.serviceYears[u],
      deltaTempC: params.deltaTempC[u],
      cyclesPerDay: params.cyclesPerDay[u],
      epoxyEnabled: params.epoxyEnabled[u],
      epoxyCtePpm: params.epoxyCtePpm[u],
      wireCtePpm: params.wireCtePpm[u],
    })
    const curYrIdx = Math.min(agingCurve.length - 1, Math.round(params.serviceYears[u]))
    const remLife = agingCurve[curYrIdx].remaining_life_pct

    uniqueTemplates.push({
      span_mm: Math.round(params.spansMm[u] * 1e4) / 1e4,
      loop_height_mm: Math.round(params.loopHeightsMm[u] * 1e4) / 1e4,
      die_height_mm: Math.round(params.dieHeightsMm[u] * 1e4) / 1e4,
      wire_diameter_um: Math.round(params.wireDiametersUm[u] * 100) / 100,
      haz_weakness: Math.round(params.hazWeaknesses[u] * 1e4) / 1e4,
      load_magnitude: Math.round(params.loadMagnitudes[u] * 1e3) / 1e3,
      hook_node: params.hookNodes[u],
      material: params.materials[u],
      youngs_modulus_mpa: Math.round(params.youngsModulusMpa[u] * 10) / 10,
      yield_mpa: Math.round(params.yieldMpa[u] * 10) / 10,
      fracture_mpa: Math.round(params.fractureMpa[u] * 10) / 10,
      wire_cte_ppm: Math.round(params.wireCtePpm[u] * 100) / 100,
      remaining_life_pct: remLife,
      aging_curve: agingCurve,
      rest_positions: restPtsAll[u],
      deformed_positions: finalPtsAll[u],
      step_frames: uFrames[u],
      frame_strains: uFrameStrains[u],
      frame_stresses_mpa: uFrameStresses[u],
      node_axial_strains: fm.node_axial_strains,
      node_bending_strains: fm.node_bending_strains,
      node_strains: fm.node_strains,
      node_stresses_mpa: fm.node_stresses_mpa,
      max_strain_pct: fm.max_strain_pct,
      max_stress_mpa: fm.max_stress_mpa,
      critical_node: fm.critical_node,
      critical_zone: fm.critical_zone,
      safety_status: fm.safety_status,
      energy_history: energyHistory.map((row) => Math.round(row[u] * 1e6) / 1e6),
    })
  }

  const wiresPayload = wireSpecs.map((sp, b) => {
    const offMm = Math.round(Number(sp.offset_mm) * 1e4) / 1e4
    return {
      index: b,
      side: sp.side,
      offset_mm: offMm,
      y_offset_mm: offMm,
      ...uniqueTemplates[wireToUidx[b]],
    }
  })

  let critWire = wiresPayload[0]
  for (const w of wiresPayload) {
    if (w.max_stress_mpa > critWire.max_stress_mpa) critWire = w
  }

  if (onProgress) onProgress(100)

  return {
    batch_size: batchSize,
    unique_solved: uniqueCount,
    has_full_replay: returnAll,
    runtime_ms: runtimeMs,
    ms_per_wire: msPerWire,
    solver_mode: solverState.health.solver_mode,
    runtime_engine: solverState.health.runtime_engine,
    die_width_mm: req.die_width_mm ?? 2.0,
    die_length_mm: req.die_length_mm ?? 2.0,
    epoxy_enabled: Boolean(req.epoxy_enabled),
    service_years: req.service_years ?? 0.0,
    ic_max_stress_mpa: critWire.max_stress_mpa,
    ic_max_strain_pct: critWire.max_strain_pct,
    ic_critical_wire: critWire.index,
    ic_critical_zone: critWire.critical_zone,
    ic_safety_status: critWire.safety_status,
    remaining_life_pct: critWire.remaining_life_pct,
    aging_curve: critWire.aging_curve,
    wires: wiresPayload,
    rest_positions: critWire.rest_positions,
    deformed_positions: critWire.deformed_positions,
    step_frames: critWire.step_frames,
    frame_strains: critWire.frame_strains,
    frame_stresses_mpa: critWire.frame_stresses_mpa,
    node_axial_strains: critWire.node_axial_strains,
    node_bending_strains: critWire.node_bending_strains,
    node_strains: critWire.node_strains,
    node_stresses_mpa: critWire.node_stresses_mpa,
    max_strain_pct: critWire.max_strain_pct,
    max_stress_mpa: critWire.max_stress_mpa,
    critical_node: critWire.critical_node,
    critical_zone: critWire.critical_zone,
    safety_status: critWire.safety_status,
    energy_history: critWire.energy_history,
    hook_node: critWire.hook_node,
  }
}
