import threading
import time
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import WiBOSolverManager
from physics import (
    MATERIALS,
    build_wirebond_batch_cases,
    compute_aging_timeline,
    compute_batch_strain_and_stress,
)


app = FastAPI(title="WiBOnet API", version="1.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

solver_manager = WiBOSolverManager()

_sim_lock = threading.Lock()
_gen_lock = threading.Lock()
_sim_generation = 0


class SideConfig(BaseModel):
    enabled: bool = True
    count: int = Field(3, ge=0, le=8)
    pitch_mm: float = Field(0.28, ge=0.10, le=0.80)


class WireOverride(BaseModel):
    index: int = Field(..., ge=0, le=23)
    offset_mm: float | None = Field(None, ge=-4.0, le=4.0)
    y_offset_mm: float | None = Field(None, ge=-4.0, le=4.0)
    span_mm: float | None = Field(None, ge=0.8, le=4.0)
    loop_height_mm: float | None = Field(None, ge=0.15, le=1.0)
    die_height_mm: float | None = Field(None, ge=0.05, le=0.5)
    wire_diameter_um: float | None = Field(None, ge=12.0, le=60.0)
    material: Literal["Gold", "Copper", "Aluminum"] | None = None
    youngs_modulus_mpa: float | None = Field(None, ge=10000.0, le=400000.0)
    yield_mpa: float | None = Field(None, ge=20.0, le=1500.0)
    fracture_mpa: float | None = Field(None, ge=50.0, le=2500.0)
    wire_cte_ppm: float | None = Field(None, ge=1.0, le=50.0)
    haz_weakness: float | None = Field(None, ge=0.35, le=1.0)
    load_magnitude: float | None = Field(None, ge=-50.0, le=80.0)
    hook_position: int | None = Field(None, ge=16, le=48)


class SimulateRequest(BaseModel):
    span_mm: float = Field(1.8, ge=0.8, le=4.0)
    loop_height_mm: float = Field(0.45, ge=0.15, le=1.0)
    die_height_mm: float = Field(0.20, ge=0.05, le=0.5)
    wire_diameter_um: float = Field(25.0, ge=12.0, le=60.0)
    material: Literal["Gold", "Copper", "Aluminum"] = "Gold"
    youngs_modulus_mpa: float | None = Field(None, ge=10000.0, le=400000.0)
    yield_mpa: float | None = Field(None, ge=20.0, le=1500.0)
    fracture_mpa: float | None = Field(None, ge=50.0, le=2500.0)
    wire_cte_ppm: float | None = Field(None, ge=1.0, le=50.0)
    haz_weakness: float = Field(0.65, ge=0.35, le=1.0)
    test_mode: Literal["pull", "thermal", "sweep"] = "pull"
    load_magnitude: float = Field(24.0, ge=-50.0, le=80.0)
    hook_position: int = Field(32, ge=16, le=48)
    num_steps: int = Field(10, ge=5, le=50)
    epoxy_enabled: bool = False
    epoxy_modulus_gpa: float = Field(16.0, ge=1.0, le=45.0)
    epoxy_cte_ppm: float = Field(12.0, ge=2.0, le=40.0)
    service_years: float = Field(0.0, ge=0.0, le=25.0)
    delta_temp_c: float = Field(85.0, ge=10.0, le=200.0)
    cycles_per_day: float = Field(2.0, ge=0.1, le=24.0)
    die_width_mm: float = Field(2.0, ge=1.0, le=6.0)
    die_length_mm: float = Field(2.0, ge=1.0, le=6.0)
    num_wires: int = Field(1, ge=1, le=24)
    wire_pitch_mm: float = Field(0.26, ge=0.08, le=0.80)
    sides: dict[Literal["N", "E", "S", "W"], SideConfig] | None = None
    wire_overrides: list[WireOverride] | None = None
    return_all_frames: bool = False


def _select_keyframe_indices(total_frames: int, batch_size: int) -> list[int]:
    if total_frames <= 7:
        return list(range(total_frames))
    max_keyframes = 7
    step = (total_frames - 1) / (max_keyframes - 1)
    indices = sorted({round(i * step) for i in range(max_keyframes)})
    if indices[-1] != total_frames - 1:
        indices.append(total_frames - 1)
    return indices


def _physics_signature(spec: dict) -> tuple:
    return (
        round(float(spec["span_mm"]), 5),
        round(float(spec["loop_height_mm"]), 5),
        round(float(spec["die_height_mm"]), 5),
        round(float(spec["wire_diameter_um"]), 4),
        spec["material"],
        round(float(spec["youngs_modulus_mpa"]), 2) if spec["youngs_modulus_mpa"] is not None else None,
        round(float(spec["yield_mpa"]), 2) if spec["yield_mpa"] is not None else None,
        round(float(spec["fracture_mpa"]), 2) if spec["fracture_mpa"] is not None else None,
        round(float(spec["wire_cte_ppm"]), 3) if spec["wire_cte_ppm"] is not None else None,
        round(float(spec["haz_weakness"]), 5),
        spec["test_mode"],
        round(float(spec["load_magnitude"]), 4),
        int(spec["hook_position"]),
        bool(spec["epoxy_enabled"]),
        round(float(spec["epoxy_modulus_gpa"]), 3),
        round(float(spec["epoxy_cte_ppm"]), 3),
        round(float(spec["service_years"]), 4),
        round(float(spec["delta_temp_c"]), 3),
        round(float(spec["cycles_per_day"]), 3),
    )


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": solver_manager.model_loaded,
        "solver_mode": solver_manager.solver_mode,
        "runtime_engine": solver_manager.runtime_engine,
        "model_name": solver_manager.config.get("model_name", "WiBO Fallback"),
        "model_path": solver_manager.model_path,
        "num_parameters": solver_manager.num_parameters,
        "materials": MATERIALS,
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest):
    global _sim_generation
    with _gen_lock:
        _sim_generation += 1
        my_gen = _sim_generation

    is_stale = lambda: _sim_generation != my_gen

    override_map = {ov.index: ov for ov in (req.wire_overrides or [])}
    wire_specs = []

    if req.sides is not None:
        idx = 0
        for side_key in ("N", "E", "S", "W"):
            scfg = req.sides.get(side_key)
            if not scfg or not scfg.enabled or scfg.count <= 0:
                continue
            center = 0.5 * (scfg.count - 1)
            for j in range(scfg.count):
                if idx >= 24:
                    break
                ov = override_map.get(idx)
                default_off = (j - center) * scfg.pitch_mm
                ov_off = None
                if ov:
                    ov_off = ov.offset_mm if ov.offset_mm is not None else ov.y_offset_mm
                wire_specs.append(
                    {
                        "side": side_key,
                        "offset_mm": ov_off if ov_off is not None else default_off,
                        "span_mm": ov.span_mm if ov and ov.span_mm is not None else req.span_mm,
                        "loop_height_mm": ov.loop_height_mm if ov and ov.loop_height_mm is not None else req.loop_height_mm,
                        "die_height_mm": ov.die_height_mm if ov and ov.die_height_mm is not None else req.die_height_mm,
                        "wire_diameter_um": ov.wire_diameter_um if ov and ov.wire_diameter_um is not None else req.wire_diameter_um,
                        "material": ov.material if ov and ov.material is not None else req.material,
                        "youngs_modulus_mpa": ov.youngs_modulus_mpa if ov and ov.youngs_modulus_mpa is not None else req.youngs_modulus_mpa,
                        "yield_mpa": ov.yield_mpa if ov and ov.yield_mpa is not None else req.yield_mpa,
                        "fracture_mpa": ov.fracture_mpa if ov and ov.fracture_mpa is not None else req.fracture_mpa,
                        "wire_cte_ppm": ov.wire_cte_ppm if ov and ov.wire_cte_ppm is not None else req.wire_cte_ppm,
                        "haz_weakness": ov.haz_weakness if ov and ov.haz_weakness is not None else req.haz_weakness,
                        "test_mode": req.test_mode,
                        "load_magnitude": ov.load_magnitude if ov and ov.load_magnitude is not None else req.load_magnitude,
                        "hook_position": ov.hook_position if ov and ov.hook_position is not None else req.hook_position,
                        "epoxy_enabled": req.epoxy_enabled,
                        "epoxy_modulus_gpa": req.epoxy_modulus_gpa,
                        "epoxy_cte_ppm": req.epoxy_cte_ppm,
                        "service_years": req.service_years,
                        "delta_temp_c": req.delta_temp_c,
                        "cycles_per_day": req.cycles_per_day,
                    }
                )
                idx += 1

    if not wire_specs:
        batch_count = max(1, min(24, req.num_wires))
        center_offset = 0.5 * (batch_count - 1)
        for idx in range(batch_count):
            ov = override_map.get(idx)
            default_off = (idx - center_offset) * req.wire_pitch_mm
            ov_off = None
            if ov:
                ov_off = ov.offset_mm if ov.offset_mm is not None else ov.y_offset_mm
            wire_specs.append(
                {
                    "side": "E",
                    "offset_mm": ov_off if ov_off is not None else default_off,
                    "span_mm": ov.span_mm if ov and ov.span_mm is not None else req.span_mm,
                    "loop_height_mm": ov.loop_height_mm if ov and ov.loop_height_mm is not None else req.loop_height_mm,
                    "die_height_mm": ov.die_height_mm if ov and ov.die_height_mm is not None else req.die_height_mm,
                    "wire_diameter_um": ov.wire_diameter_um if ov and ov.wire_diameter_um is not None else req.wire_diameter_um,
                    "material": ov.material if ov and ov.material is not None else req.material,
                    "youngs_modulus_mpa": ov.youngs_modulus_mpa if ov and ov.youngs_modulus_mpa is not None else req.youngs_modulus_mpa,
                    "yield_mpa": ov.yield_mpa if ov and ov.yield_mpa is not None else req.yield_mpa,
                    "fracture_mpa": ov.fracture_mpa if ov and ov.fracture_mpa is not None else req.fracture_mpa,
                    "wire_cte_ppm": ov.wire_cte_ppm if ov and ov.wire_cte_ppm is not None else req.wire_cte_ppm,
                    "haz_weakness": ov.haz_weakness if ov and ov.haz_weakness is not None else req.haz_weakness,
                    "test_mode": req.test_mode,
                    "load_magnitude": ov.load_magnitude if ov and ov.load_magnitude is not None else req.load_magnitude,
                    "hook_position": ov.hook_position if ov and ov.hook_position is not None else req.hook_position,
                    "epoxy_enabled": req.epoxy_enabled,
                    "epoxy_modulus_gpa": req.epoxy_modulus_gpa,
                    "epoxy_cte_ppm": req.epoxy_cte_ppm,
                    "service_years": req.service_years,
                    "delta_temp_c": req.delta_temp_c,
                    "cycles_per_day": req.cycles_per_day,
                }
            )

    batch_size = len(wire_specs)

    # Deduplicate identical physics wires into unique batch slots for fast parallel compute
    sig_to_uidx: dict[tuple, int] = {}
    unique_specs: list[dict] = []
    wire_to_uidx: list[int] = []
    for sp in wire_specs:
        sig = _physics_signature(sp)
        if sig not in sig_to_uidx:
            sig_to_uidx[sig] = len(unique_specs)
            unique_specs.append(sp)
        wire_to_uidx.append(sig_to_uidx[sig])

    with _sim_lock:
        if is_stale():
            raise HTTPException(status_code=409, detail="superseded")

        t0 = time.perf_counter()
        init_pos, rest_pos, params = build_wirebond_batch_cases(unique_specs)
        final_pos, history = solver_manager.solve(
            init_pos,
            rest_pos,
            params,
            num_steps=req.num_steps,
            cancel_check=is_stale,
        )
        if history is None or is_stale():
            raise HTTPException(status_code=409, detail="superseded")

        runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ms_per_wire = round(runtime_ms / batch_size, 2)

        final_metrics_list = compute_batch_strain_and_stress(
            final_pos,
            rest_pos,
            params["wire_diam_mm"],
            params["materials"],
            test_modes=params["test_modes"],
            hook_positions=params["hook_nodes"],
            youngs_modulus_mpa=params["youngs_modulus_mpa"],
            yield_mpa=params["yield_mpa"],
            fracture_mpa=params["fracture_mpa"],
            strength_retention=params["strength_retention"],
        )

        all_frames = history["step_frames"]
        unique_count = len(unique_specs)

        u_frames = [[] for _ in range(unique_count)]
        u_frame_strains = [[] for _ in range(unique_count)]
        u_frame_stresses = [[] for _ in range(unique_count)]

        if req.return_all_frames:
            for f_idx in range(len(all_frames)):
                frame_tensor = all_frames[f_idx]
                if f_idx == 0:
                    frame_pts = frame_tensor.tolist()
                    zeros_64 = [0.0] * 64
                    for u in range(unique_count):
                        u_frames[u].append([[round(float(c), 5) for c in pt] for pt in frame_pts[u]])
                        u_frame_strains[u].append(zeros_64)
                        u_frame_stresses[u].append(zeros_64)
                elif f_idx == len(all_frames) - 1:
                    frame_pts = frame_tensor.tolist()
                    for u in range(unique_count):
                        u_frames[u].append([[round(float(c), 5) for c in pt] for pt in frame_pts[u]])
                        u_frame_strains[u].append(final_metrics_list[u]["node_strains"])
                        u_frame_stresses[u].append(final_metrics_list[u]["node_stresses_mpa"])
                else:
                    frame_metrics = compute_batch_strain_and_stress(
                        frame_tensor,
                        rest_pos,
                        params["wire_diam_mm"],
                        params["materials"],
                        test_modes=params["test_modes"],
                        hook_positions=params["hook_nodes"],
                        youngs_modulus_mpa=params["youngs_modulus_mpa"],
                        yield_mpa=params["yield_mpa"],
                        fracture_mpa=params["fracture_mpa"],
                        strength_retention=params["strength_retention"],
                    )
                    frame_pts = frame_tensor.tolist()
                    for u in range(unique_count):
                        u_frames[u].append([[round(float(c), 5) for c in pt] for pt in frame_pts[u]])
                        u_frame_strains[u].append(frame_metrics[u]["node_strains"])
                        u_frame_stresses[u].append(frame_metrics[u]["node_stresses_mpa"])
        else:
            f0_pts = all_frames[0].tolist()
            f_end_pts = all_frames[-1].tolist()
            zeros_64 = [0.0] * 64
            for u in range(unique_count):
                u_frames[u].append([[round(float(c), 5) for c in pt] for pt in f0_pts[u]])
                u_frame_strains[u].append(zeros_64)
                u_frame_stresses[u].append(zeros_64)
                u_frames[u].append([[round(float(c), 5) for c in pt] for pt in f_end_pts[u]])
                u_frame_strains[u].append(final_metrics_list[u]["node_strains"])
                u_frame_stresses[u].append(final_metrics_list[u]["node_stresses_mpa"])

        rest_cpu = rest_pos.cpu().tolist()
        final_cpu = final_pos.cpu().tolist()
        energy_hist = history["energy_history"]

    # Build shared solved templates per unique physics wire
    unique_templates = []
    for u in range(unique_count):
        fm = final_metrics_list[u]
        aging_curve = compute_aging_timeline(
            base_stress_mpa=fm["max_stress_mpa"],
            base_strain_pct=fm["max_strain_pct"],
            yield_mpa=params["yield_mpa"][u],
            fracture_mpa=params["fracture_mpa"][u],
            service_years=params["service_years"][u],
            delta_temp_c=params["delta_temp_c"][u],
            cycles_per_day=params["cycles_per_day"][u],
            epoxy_enabled=params["epoxy_enabled"][u],
            epoxy_cte_ppm=params["epoxy_cte_ppm"][u],
            wire_cte_ppm=params["wire_cte_ppm"][u],
        )
        cur_yr_idx = min(len(aging_curve) - 1, int(round(params["service_years"][u])))
        rem_life = aging_curve[cur_yr_idx]["remaining_life_pct"]

        unique_templates.append(
            {
                "span_mm": round(float(params["spans_mm"][u]), 4),
                "loop_height_mm": round(float(params["loop_heights_mm"][u]), 4),
                "die_height_mm": round(float(params["die_heights_mm"][u]), 4),
                "wire_diameter_um": round(float(params["wire_diameters_um"][u]), 2),
                "haz_weakness": round(float(params["haz_weaknesses"][u]), 4),
                "load_magnitude": round(float(params["load_magnitudes"][u]), 3),
                "hook_node": int(params["hook_nodes"][u]),
                "material": params["materials"][u],
                "youngs_modulus_mpa": round(float(params["youngs_modulus_mpa"][u]), 1),
                "yield_mpa": round(float(params["yield_mpa"][u]), 1),
                "fracture_mpa": round(float(params["fracture_mpa"][u]), 1),
                "wire_cte_ppm": round(float(params["wire_cte_ppm"][u]), 2),
                "remaining_life_pct": rem_life,
                "aging_curve": aging_curve,
                "rest_positions": [[round(float(c), 5) for c in pt] for pt in rest_cpu[u]],
                "deformed_positions": [[round(float(c), 5) for c in pt] for pt in final_cpu[u]],
                "step_frames": u_frames[u],
                "frame_strains": u_frame_strains[u],
                "frame_stresses_mpa": u_frame_stresses[u],
                "node_axial_strains": fm["node_axial_strains"],
                "node_bending_strains": fm["node_bending_strains"],
                "node_strains": fm["node_strains"],
                "node_stresses_mpa": fm["node_stresses_mpa"],
                "max_strain_pct": fm["max_strain_pct"],
                "max_stress_mpa": fm["max_stress_mpa"],
                "critical_node": fm["critical_node"],
                "critical_zone": fm["critical_zone"],
                "safety_status": fm["safety_status"],
                "energy_history": [round(float(row[u]), 6) for row in energy_hist],
            }
        )

    wires_payload = []
    for b in range(batch_size):
        tpl = unique_templates[wire_to_uidx[b]]
        off_mm = round(float(wire_specs[b]["offset_mm"]), 4)
        wires_payload.append(
            {
                "index": b,
                "side": wire_specs[b]["side"],
                "offset_mm": off_mm,
                "y_offset_mm": off_mm,
                **tpl,
            }
        )

    crit_wire = max(wires_payload, key=lambda w: w["max_stress_mpa"])

    return {
        "batch_size": batch_size,
        "unique_solved": unique_count,
        "has_full_replay": req.return_all_frames,
        "runtime_ms": runtime_ms,
        "ms_per_wire": ms_per_wire,
        "solver_mode": solver_manager.solver_mode,
        "runtime_engine": solver_manager.runtime_engine,
        "die_width_mm": req.die_width_mm,
        "die_length_mm": req.die_length_mm,
        "epoxy_enabled": req.epoxy_enabled,
        "service_years": req.service_years,
        "ic_max_stress_mpa": crit_wire["max_stress_mpa"],
        "ic_max_strain_pct": crit_wire["max_strain_pct"],
        "ic_critical_wire": crit_wire["index"],
        "ic_critical_zone": crit_wire["critical_zone"],
        "ic_safety_status": crit_wire["safety_status"],
        "remaining_life_pct": crit_wire["remaining_life_pct"],
        "aging_curve": crit_wire["aging_curve"],
        "wires": wires_payload,
        "rest_positions": crit_wire["rest_positions"],
        "deformed_positions": crit_wire["deformed_positions"],
        "step_frames": crit_wire["step_frames"],
        "frame_strains": crit_wire["frame_strains"],
        "frame_stresses_mpa": crit_wire["frame_stresses_mpa"],
        "node_axial_strains": crit_wire["node_axial_strains"],
        "node_bending_strains": crit_wire["node_bending_strains"],
        "node_strains": crit_wire["node_strains"],
        "node_stresses_mpa": crit_wire["node_stresses_mpa"],
        "max_strain_pct": crit_wire["max_strain_pct"],
        "max_stress_mpa": crit_wire["max_stress_mpa"],
        "critical_node": crit_wire["critical_node"],
        "critical_zone": crit_wire["critical_zone"],
        "safety_status": crit_wire["safety_status"],
        "energy_history": crit_wire["energy_history"],
        "hook_node": crit_wire["hook_node"],
    }
