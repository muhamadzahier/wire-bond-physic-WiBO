import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react'
import { Canvas, useThree } from '@react-three/fiber'
import { Grid, Line, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import {
  applyOptimisticWirePreview,
  interpolateWireFrame,
  localToThree,
  sampleHeatmapColor,
} from '../utils/heatmap'

const DEFAULT_CAMERA_POS = [1.85, 2.15, 5.15]
const DEFAULT_TARGET = [1.55, 0.02, 0]

function getSideTransform(side, offsetMm, dieW, dieL) {
  const edgePadInset = 0.14
  const hx = Math.max(0.25, dieW * 0.5 - edgePadInset)
  const hz = Math.max(0.25, dieL * 0.5 - edgePadInset)
  if (side === 'W') return { pos: [-hx, 0, -offsetMm], rotY: Math.PI }
  if (side === 'N') return { pos: [offsetMm, 0, -hz], rotY: Math.PI * 0.5 }
  if (side === 'S') return { pos: [-offsetMm, 0, hz], rotY: -Math.PI * 0.5 }
  return { pos: [hx, 0, offsetMm], rotY: 0 }
}

function ForceArrow({ origin, direction, length = 0.22, color = '#EF4444' }) {
  const { position, quaternion, shaftLen, headLen } = useMemo(() => {
    const dir = new THREE.Vector3(...direction).normalize()
    const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir)
    const hLen = Math.min(0.068, length * 0.34)
    const sLen = Math.max(0.032, length - hLen)
    return {
      position: new THREE.Vector3(...origin),
      quaternion: quat,
      shaftLen: sLen,
      headLen: hLen,
    }
  }, [origin, direction, length])

  return (
    <group position={position} quaternion={quaternion}>
      <mesh position={[0, shaftLen * 0.5, 0]}>
        <cylinderGeometry args={[0.008, 0.008, shaftLen, 10]} />
        <meshStandardMaterial color={color} roughness={0.35} metalness={0.1} />
      </mesh>
      <mesh position={[0, shaftLen + headLen * 0.5, 0]}>
        <coneGeometry args={[0.024, headLen, 12]} />
        <meshStandardMaterial color={color} roughness={0.35} metalness={0.1} />
      </mesh>
    </group>
  )
}

function SmoothWireTube({
  positions,
  values,
  minVal,
  maxVal,
  wireDiameterUm,
  dieHeightMm,
  isSelected,
  hasMultiple,
  onSelect,
}) {
  const [hovered, setHovered] = useState(false)
  const tubeRadius = Math.max((wireDiameterUm * 1e-3) * 0.85, 0.015)

  const geometry = useMemo(() => {
    if (!positions || positions.length < 6) return null

    const n = positions.length
    const ballLandingY = 0.014 + tubeRadius * 0.65
    const wedgeLandingY = -dieHeightMm + 0.011 + tubeRadius * 0.72
    const lastIdx = n - 1
    const endX = positions[lastIdx][0]

    const pts = positions.map((p, idx) => {
      const tp = localToThree(p)
      let x = tp[0]
      let y = tp[1]
      const z = tp[2]

      if (idx <= 3) {
        const w = 1 - idx / 3
        y = Math.max(y, ballLandingY) * (1 - w) + ballLandingY * w
      }
      if (idx >= n - 6) {
        const t = (idx - (n - 6)) / 5
        const smooth = t * t * (3 - 2 * t)
        y = y * (1 - smooth) + wedgeLandingY * smooth
        if (idx === lastIdx) {
          x = endX - 0.016
        }
      }
      return new THREE.Vector3(x, y, z)
    })

    const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal', 0.5)
    const tubularSegments = 80
    const radialSegments = 12
    const radius = isSelected && hasMultiple ? tubeRadius * 1.15 : tubeRadius
    const geo = new THREE.TubeGeometry(curve, tubularSegments, radius, radialSegments, false)

    const posAttr = geo.attributes.position
    const colors = new Float32Array(posAttr.count * 3)
    const span = Math.max(maxVal - minVal, 1e-6)
    const nVals = values ? values.length : 0

    for (let i = 0; i < posAttr.count; i++) {
      const ringIdx = Math.floor(i / (radialSegments + 1))
      const u = Math.min(1, Math.max(0, ringIdx / tubularSegments))
      let norm = 0

      if (nVals > 1 && maxVal > 1e-5) {
        const fIdx = u * (nVals - 1)
        const lo = Math.floor(fIdx)
        const hi = Math.min(nVals - 1, lo + 1)
        const frac = fIdx - lo
        const val = values[lo] + (values[hi] - values[lo]) * frac
        norm = (val - minVal) / span
      }

      const [r, g, b] = sampleHeatmapColor(norm)
      colors[i * 3] = r
      colors[i * 3 + 1] = g
      colors[i * 3 + 2] = b
    }

    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3))
    return geo
  }, [positions, values, minVal, maxVal, tubeRadius, dieHeightMm, isSelected, hasMultiple])

  useEffect(() => {
    return () => {
      if (geometry) geometry.dispose()
    }
  }, [geometry])

  useEffect(() => {
    document.body.style.cursor = hovered ? 'pointer' : 'auto'
    return () => {
      document.body.style.cursor = 'auto'
    }
  }, [hovered])

  if (!geometry) return null

  return (
    <mesh
      geometry={geometry}
      onClick={(e) => {
        e.stopPropagation()
        onSelect()
      }}
      onPointerOver={(e) => {
        e.stopPropagation()
        setHovered(true)
      }}
      onPointerOut={() => setHovered(false)}
    >
      <meshStandardMaterial
        vertexColors
        roughness={0.24}
        metalness={0.2}
        emissive={isSelected && hasMultiple ? '#0F172A' : '#000000'}
        emissiveIntensity={isSelected && hasMultiple ? 0.08 : 0}
      />
    </mesh>
  )
}

function SelectedWireHandles({
  wire,
  positions,
  side,
  offsetMm,
  effSpan,
  dieW,
  dieL,
  dieHeightMm,
  controlsRef,
  onUpdateWireOverride,
  onDragChange,
}) {
  const { camera, gl } = useThree()
  const [activeKind, setActiveKind] = useState(null)

  const sideXform = useMemo(() => getSideTransform(side, offsetMm, dieW, dieL), [side, offsetMm, dieW, dieL])

  const toWorld = (lx, ly, lz) => {
    const v = new THREE.Vector3(lx, ly, lz)
    v.applyAxisAngle(new THREE.Vector3(0, 1, 0), sideXform.rotY)
    v.add(new THREE.Vector3(...sideXform.pos))
    return v
  }

  const worldApex = useMemo(() => {
    let best = positions?.[25] || [effSpan * 0.4, 0, wire.loop_height_mm]
    if (positions) {
      for (const p of positions) {
        if (p[2] > best[2]) best = p
      }
    }
    return toWorld(best[0], best[2] + 0.068, best[1])
  }, [positions, effSpan, wire.loop_height_mm, sideXform])

  const worldPad = useMemo(() => toWorld(0, 0.045, 0), [sideXform])
  const worldWedge = useMemo(() => toWorld(effSpan, -dieHeightMm + 0.055, 0), [effSpan, dieHeightMm, sideXform])

  useEffect(() => {
    if (!activeKind) return undefined

    const raycaster = new THREE.Raycaster()
    const ndc = new THREE.Vector2()
    const hit = new THREE.Vector3()
    const camDir = new THREE.Vector3()
    camera.getWorldDirection(camDir)
    camDir.y = 0
    if (camDir.lengthSq() < 1e-4) camDir.set(0, 0, 1)
    camDir.normalize()

    const plane =
      activeKind === 'apex'
        ? new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, worldApex)
        : new THREE.Plane(new THREE.Vector3(0, 1, 0), activeKind === 'wedge' ? dieHeightMm : 0)

    const onMove = (ev) => {
      const rect = gl.domElement.getBoundingClientRect()
      ndc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1
      ndc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(ndc, camera)
      if (!raycaster.ray.intersectPlane(plane, hit)) return

      if (activeKind === 'apex') {
        const clampedH = Math.max(0.18, Math.min(0.85, Number((hit.y - 0.06).toFixed(2))))
        onUpdateWireOverride(wire.index, { loop_height_mm: clampedH })
      } else if (activeKind === 'pad') {
        let off = 0
        if (side === 'E') off = hit.z
        else if (side === 'W') off = -hit.z
        else if (side === 'N') off = hit.x
        else off = -hit.x
        const limit = Math.max(0.3, (side === 'N' || side === 'S' ? dieW : dieL) * 0.5 - 0.16)
        const clamped = Math.max(-limit, Math.min(limit, Number(off.toFixed(2))))
        onUpdateWireOverride(wire.index, { offset_mm: clamped })
      } else if (activeKind === 'wedge') {
        const hx = Math.max(0.25, dieW * 0.5 - 0.14)
        const hz = Math.max(0.25, dieL * 0.5 - 0.14)
        let spanMm = 1.8
        if (side === 'E') spanMm = hit.x - hx
        else if (side === 'W') spanMm = -hit.x - hx
        else if (side === 'S') spanMm = hit.z - hz
        else spanMm = -hit.z - hz
        const clamped = Math.max(1.0, Math.min(3.2, Number(spanMm.toFixed(2))))
        onUpdateWireOverride(wire.index, { span_mm: clamped })
      }
    }

    const onUp = () => {
      setActiveKind(null)
      onDragChange(false)
      if (controlsRef.current) controlsRef.current.enabled = true
    }

    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
    return () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
    }
  }, [activeKind, camera, gl, worldApex, wire.index, side, dieW, dieL, dieHeightMm, controlsRef, onUpdateWireOverride, onDragChange])

  const startDrag = (kind) => (e) => {
    e.stopPropagation()
    if (controlsRef.current) controlsRef.current.enabled = false
    onDragChange(true)
    setActiveKind(kind)
  }

  return (
    <group>
      <mesh position={[worldApex.x, worldApex.y, worldApex.z]} onPointerDown={startDrag('apex')}>
        <boxGeometry args={[0.052, 0.052, 0.052]} />
        <meshStandardMaterial color={activeKind === 'apex' ? '#EF4444' : '#000000'} roughness={0.3} />
      </mesh>
      <mesh position={[worldPad.x, worldPad.y, worldPad.z]} onPointerDown={startDrag('pad')}>
        <octahedronGeometry args={[0.036, 0]} />
        <meshStandardMaterial color={activeKind === 'pad' ? '#EF4444' : '#000000'} roughness={0.3} />
      </mesh>
      <mesh position={[worldWedge.x, worldWedge.y, worldWedge.z]} onPointerDown={startDrag('wedge')}>
        <boxGeometry args={[0.044, 0.044, 0.044]} />
        <meshStandardMaterial color={activeKind === 'wedge' ? '#EF4444' : '#000000'} roughness={0.3} />
      </mesh>
    </group>
  )
}

function WireAssembly({
  simData,
  params,
  wireOverrides,
  selectedWire,
  onSelectWire,
  onUpdateWireOverride,
  onDragChange,
  frameFloat,
  metricMode,
  controlsRef,
}) {
  const wires = useMemo(() => {
    if (simData?.wires && simData.wires.length > 0) return simData.wires
    return []
  }, [simData])

  const effectiveWires = useMemo(() => {
    return wires.map((w) => {
      const ov = wireOverrides[w.index] || {}
      const effOffset =
        ov.offset_mm !== undefined
          ? ov.offset_mm
          : ov.y_offset_mm !== undefined
          ? ov.y_offset_mm
          : w.offset_mm ?? 0
      const effSpan = ov.span_mm !== undefined ? ov.span_mm : w.span_mm
      const effDiam = ov.wire_diameter_um !== undefined ? ov.wire_diameter_um : w.wire_diameter_um
      const effMat = ov.material !== undefined ? ov.material : w.material
      const interp = interpolateWireFrame(w, frameFloat, metricMode)
      const previewPositions = applyOptimisticWirePreview(interp.positions, w, ov)
      const previewRest = applyOptimisticWirePreview(w.rest_positions, w, ov)
      return {
        wire: w,
        side: w.side || 'E',
        effOffset,
        effSpan,
        effDiam,
        effMat,
        positions: previewPositions,
        restPositions: previewRest,
        values: interp.values,
      }
    })
  }, [wires, wireOverrides, frameFloat, metricMode])

  const { minVal, maxVal } = useMemo(() => {
    let lo = Infinity
    let hi = -Infinity
    for (const item of effectiveWires) {
      for (const v of item.values || []) {
        if (v < lo) lo = v
        if (v > hi) hi = v
      }
    }
    if (!Number.isFinite(lo)) return { minVal: 0, maxVal: 1 }
    return { minVal: lo, maxVal: hi }
  }, [effectiveWires])

  const dieW = params.die_width_mm || 2.0
  const dieL = params.die_length_mm || 2.0
  const dieHeightMm = params.die_height_mm || 0.20
  const hasMultiple = effectiveWires.length > 1

  const dieThickness = 0.16
  const dapThickness = 0.06 + dieHeightMm
  const fingerLen = 0.95
  const fingerThickness = 0.10
  const substrateY = -dieHeightMm - fingerThickness - 0.08
  const maxSpan = effectiveWires.reduce((acc, item) => Math.max(acc, item.effSpan), params.span_mm || 1.8)
  const pkgOuterW = dieW + 2 * (maxSpan + fingerLen)
  const pkgOuterL = dieL + 2 * (maxSpan + fingerLen)

  const selectedItem = effectiveWires.find((item) => item.wire.index === selectedWire) || effectiveWires[0]

  const matColor = (mat) => {
    if (mat === 'Copper') return '#D97706'
    if (mat === 'Aluminum') return '#94A3B8'
    return '#EAB308'
  }

  return (
    <group>
      {/* Clean Minimalist Substrate Carrier */}
      <mesh position={[0, substrateY - 0.04, 0]}>
        <boxGeometry args={[pkgOuterW, 0.08, pkgOuterL]} />
        <meshStandardMaterial color="#E2E8F0" roughness={0.85} metalness={0.05} />
      </mesh>

      {/* Die Attach Paddle (DAP) + Epoxy Layer */}
      <mesh position={[0, -dieThickness - dapThickness * 0.5, 0]}>
        <boxGeometry args={[dieW + 0.22, dapThickness, dieL + 0.22]} />
        <meshStandardMaterial color="#94A3B8" roughness={0.45} metalness={0.5} />
      </mesh>
      <mesh position={[0, -dieThickness - 0.012, 0]}>
        <boxGeometry args={[dieW + 0.06, 0.024, dieL + 0.06]} />
        <meshStandardMaterial color="#475569" roughness={0.75} metalness={0.12} />
      </mesh>

      {/* Solid Matte Silicon Die (No Texture) */}
      <mesh position={[0, -dieThickness * 0.5, 0]}>
        <boxGeometry args={[dieW, dieThickness, dieL]} />
        <meshStandardMaterial color="#475569" roughness={0.68} metalness={0.15} />
      </mesh>
      <mesh position={[0, 0.001, 0]}>
        <boxGeometry args={[dieW - 0.04, 0.004, dieL - 0.04]} />
        <meshStandardMaterial color="#64748B" roughness={0.6} metalness={0.18} />
      </mesh>

      {/* Optional Translucent Epoxy Mold Compound (EMC) Boundary */}
      {params.epoxy_enabled && (
        <mesh position={[0, 0.32, 0]}>
          <boxGeometry args={[pkgOuterW - 0.85, 0.92, pkgOuterL - 0.85]} />
          <meshStandardMaterial color="#94A3B8" transparent opacity={0.07} depthWrite={false} />
        </mesh>
      )}

      {/* All Wires across N / E / S / W Sides */}
      {effectiveWires.map(({ wire, side, effOffset, effSpan, effDiam, effMat, positions, restPositions, values }) => {
        const isSel = wire.index === (selectedItem?.wire.index ?? 0)
        const ballColor = matColor(effMat)
        const { pos: xPos, rotY } = getSideTransform(side, effOffset, dieW, dieL)
        const pitchGuess = params.sides?.[side]?.pitch_mm || params.wire_pitch_mm || 0.28
        const fingerWidth = Math.min(0.14, Math.max(0.068, pitchGuess * 0.56))
        const fingerCenterX = effSpan + fingerLen * 0.5 - 0.12
        const fingerCenterY = -dieHeightMm - fingerThickness * 0.5

        const tubeRadius = Math.max((effDiam * 1e-3) * 0.85, 0.015)
        const ballRad = Math.max(effDiam * 1e-3 * 1.42, 0.028)
        const wedgeRad = tubeRadius * 1.32

        const ballPos = positions?.[0] ? localToThree(positions[0]) : [0, 0, 0]
        const wedgePos = positions?.[positions.length - 1]
          ? localToThree(positions[positions.length - 1])
          : [effSpan, -dieHeightMm, 0]

        const restThreePts = restPositions?.map((p) => localToThree(p))
        const hookIdx = wire.hook_node >= 0 ? wire.hook_node : params.hook_position
        const hookPt = positions?.[hookIdx]
          ? localToThree(positions[hookIdx])
          : [effSpan * 0.5, wire.loop_height_mm, 0]

        return (
          <group key={wire.index} position={xPos} rotation={[0, rotY, 0]}>
            {/* Die Bond Pad */}
            <mesh
              position={[0, 0.0055, 0]}
              onClick={(e) => {
                e.stopPropagation()
                onSelectWire(wire.index, true)
              }}
            >
              <boxGeometry args={[0.11, 0.007, fingerWidth * 0.92]} />
              <meshStandardMaterial
                color={isSel ? '#F8FAFC' : '#CBD5E1'}
                roughness={0.28}
                metalness={0.75}
              />
            </mesh>
            {isSel && (
              <mesh position={[0, 0.004, 0]}>
                <boxGeometry args={[0.135, 0.004, fingerWidth * 1.16]} />
                <meshStandardMaterial color="#000000" roughness={0.6} />
              </mesh>
            )}

            {/* Brushed-Metal Leadframe Finger + Bond Pad + Outer Gull-Wing Leg */}
            <group
              onClick={(e) => {
                e.stopPropagation()
                onSelectWire(wire.index, true)
              }}
            >
              <mesh position={[fingerCenterX, fingerCenterY, 0]}>
                <boxGeometry args={[fingerLen, fingerThickness, fingerWidth]} />
                <meshStandardMaterial
                  color={isSel ? '#CBD5E1' : '#94A3B8'}
                  roughness={0.3}
                  metalness={0.68}
                />
              </mesh>
              <mesh position={[effSpan, -dieHeightMm + 0.004, 0]}>
                <boxGeometry args={[0.145, 0.008, fingerWidth * 0.95]} />
                <meshStandardMaterial color="#E2E8F0" roughness={0.22} metalness={0.82} />
              </mesh>
              {isSel && (
                <mesh position={[effSpan, -dieHeightMm + 0.002, 0]}>
                  <boxGeometry args={[0.165, 0.004, fingerWidth * 1.15]} />
                  <meshStandardMaterial color="#000000" roughness={0.6} />
                </mesh>
              )}
              <mesh
                position={[
                  effSpan + fingerLen - 0.14,
                  substrateY + (fingerCenterY - substrateY) * 0.5,
                  0,
                ]}
              >
                <boxGeometry
                  args={[0.085, Math.max(0.06, fingerCenterY - substrateY), fingerWidth * 0.85]}
                />
                <meshStandardMaterial color="#94A3B8" roughness={0.34} metalness={0.68} />
              </mesh>
            </group>

            {/* Capillary Ball Bond + Collar */}
            <group position={[ballPos[0], 0.009, ballPos[2]]}>
              <mesh position={[0, ballRad * 0.52, 0]} scale={[1.22, 0.72, 1.22]}>
                <sphereGeometry args={[ballRad, 16, 12]} />
                <meshStandardMaterial color={ballColor} roughness={0.28} metalness={0.6} />
              </mesh>
              <mesh position={[0, ballRad * 0.95, 0]}>
                <cylinderGeometry args={[tubeRadius * 1.05, ballRad * 0.82, 0.018, 12]} />
                <meshStandardMaterial color={ballColor} roughness={0.28} metalness={0.6} />
              </mesh>
            </group>

            {/* Sculpted Horizontal Wedge Bond Capsule + Tail */}
            <group position={[wedgePos[0] - 0.01, -dieHeightMm + 0.008, wedgePos[2]]}>
              <mesh
                position={[0, wedgeRad * 0.68, 0]}
                rotation={[0, 0, Math.PI * 0.5]}
                scale={[0.75, 1.0, 1.12]}
              >
                <capsuleGeometry args={[wedgeRad, 0.036, 6, 12]} />
                <meshStandardMaterial color={ballColor} roughness={0.28} metalness={0.6} />
              </mesh>
              <mesh position={[0.026, 0.004, 0]}>
                <boxGeometry args={[0.032, 0.008, wedgeRad * 1.4]} />
                <meshStandardMaterial color={ballColor} roughness={0.32} metalness={0.58} />
              </mesh>
            </group>

            {/* Faint Undeformed Reference Wire */}
            {restThreePts && (isSel || !hasMultiple) && (
              <Line
                points={restThreePts}
                color="#94A3B8"
                lineWidth={1.25}
                dashed
                dashSize={0.045}
                gapSize={0.03}
                transparent
                opacity={0.55}
              />
            )}

            {/* Smooth High-Resolution Heatmap Wire Tube */}
            <SmoothWireTube
              positions={positions}
              values={values}
              minVal={minVal}
              maxVal={maxVal}
              wireDiameterUm={effDiam}
              dieHeightMm={dieHeightMm}
              isSelected={isSel}
              hasMultiple={hasMultiple}
              onSelect={() => onSelectWire(wire.index, true)}
            />

            {/* Force Indicator on Selected Wire */}
            {isSel && params.test_mode === 'pull' && Math.abs(wire.load_magnitude) > 0.05 && (
              <group>
                <mesh position={hookPt} rotation={[Math.PI * 0.5, 0, 0]}>
                  <torusGeometry args={[0.036, 0.007, 8, 18]} />
                  <meshStandardMaterial color="#000000" roughness={0.3} metalness={0.4} />
                </mesh>
                <ForceArrow
                  origin={[hookPt[0], hookPt[1] + 0.038, hookPt[2]]}
                  direction={wire.load_magnitude >= 0 ? [0, 1, 0] : [0, -1, 0]}
                  length={0.24}
                  color="#EF4444"
                />
              </group>
            )}

            {isSel && params.test_mode === 'sweep' && Math.abs(wire.load_magnitude) > 0.05 && positions && (
              <group>
                {[18, 32, 46].map((nIdx) => {
                  const pt = localToThree(positions[nIdx])
                  const offsetZ = wire.load_magnitude >= 0 ? -0.20 : 0.20
                  return (
                    <ForceArrow
                      key={nIdx}
                      origin={[pt[0], pt[1], pt[2] + offsetZ]}
                      direction={wire.load_magnitude >= 0 ? [0, 0, 1] : [0, 0, -1]}
                      length={0.16}
                      color="#EF4444"
                    />
                  )
                })}
              </group>
            )}

            {isSel && params.test_mode === 'thermal' && Math.abs(wire.load_magnitude) > 0.05 && (
              <ForceArrow
                origin={[effSpan + 0.26, -dieHeightMm + 0.07, 0]}
                direction={wire.load_magnitude >= 0 ? [1, 0, 0] : [-1, 0, 0]}
                length={0.22}
                color="#D97706"
              />
            )}
          </group>
        )
      })}

      {/* 3D Interactive Handles on Selected Wire */}
      {selectedItem && (
        <SelectedWireHandles
          wire={selectedItem.wire}
          positions={selectedItem.positions}
          side={selectedItem.side}
          offsetMm={selectedItem.effOffset}
          effSpan={selectedItem.effSpan}
          dieW={dieW}
          dieL={dieL}
          dieHeightMm={dieHeightMm}
          controlsRef={controlsRef}
          onUpdateWireOverride={onUpdateWireOverride}
          onDragChange={onDragChange}
        />
      )}

      {/* Faint Studio Floor Grid */}
      <Grid
        position={[0, substrateY - 0.082, 0]}
        args={[16, 16]}
        cellSize={0.25}
        cellThickness={0.5}
        cellColor="#E2E8F0"
        sectionSize={1.0}
        sectionThickness={0.9}
        sectionColor="#CBD5E1"
        fadeDistance={12}
        fadeStrength={1.2}
      />
    </group>
  )
}

const WireScene = forwardRef(function WireScene(
  {
    simData,
    params,
    wireOverrides,
    selectedWire,
    onSelectWire,
    onUpdateWireOverride,
    onDragChange,
    frameFloat,
    metricMode,
  },
  ref
) {
  const controlsRef = useRef(null)

  useImperativeHandle(ref, () => ({
    resetView() {
      const ctrl = controlsRef.current
      if (!ctrl) return
      ctrl.object.position.set(...DEFAULT_CAMERA_POS)
      ctrl.target.set(...DEFAULT_TARGET)
      ctrl.update()
    },
  }))

  return (
    <div className="w-full h-full bg-white">
      <Canvas
        dpr={[1, 1.5]}
        gl={{ antialias: true, powerPreference: 'high-performance' }}
        camera={{ position: DEFAULT_CAMERA_POS, fov: 35, near: 0.01, far: 100 }}
      >
        <color attach="background" args={['#ffffff']} />
        <ambientLight intensity={0.9} />
        <hemisphereLight args={['#ffffff', '#e2e8f0', 0.65]} />
        <directionalLight position={[4.0, 6.2, 4.2]} intensity={1.05} />
        <directionalLight position={[-3.5, 2.8, -3.2]} intensity={0.45} />

        <WireAssembly
          simData={simData}
          params={params}
          wireOverrides={wireOverrides}
          selectedWire={selectedWire}
          onSelectWire={onSelectWire}
          onUpdateWireOverride={onUpdateWireOverride}
          onDragChange={onDragChange}
          frameFloat={frameFloat}
          metricMode={metricMode}
          controlsRef={controlsRef}
        />

        <OrbitControls
          ref={controlsRef}
          target={DEFAULT_TARGET}
          enableDamping
          dampingFactor={0.08}
          minDistance={0.8}
          maxDistance={12.0}
          maxPolarAngle={Math.PI * 0.49}
        />
      </Canvas>
    </div>
  )
})

export default WireScene
