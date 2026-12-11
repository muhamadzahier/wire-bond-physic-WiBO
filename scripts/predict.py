import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from model import WiBOSolverManager
from physics import build_wirebond_batch_cases, compute_aging_timeline, compute_batch_strain_and_stress


def main():
    parser = argparse.ArgumentParser(description="Run batched WiBOnet wirebond simulation with ONNX model")
    parser.add_argument("--mode", choices=["pull", "thermal", "sweep"], default="pull")
    parser.add_argument("--material", choices=["Gold", "Copper", "Aluminum"], default="Gold")
    parser.add_argument("--youngs-gpa", type=float, default=None, help="Optional custom Young's modulus (GPa)")
    parser.add_argument("--wires", type=int, default=5, help="Number of parallel wirebonds (1-24)")
    parser.add_argument("--pitch", type=float, default=0.26, help="Wire spacing in mm")
    parser.add_argument("--load", type=float, default=24.0, help="Load in mN (pull/sweep) or um (thermal)")
    parser.add_argument("--span", type=float, default=1.8, help="Bond span in mm")
    parser.add_argument("--loop-height", type=float, default=0.45, help="Loop height in mm")
    parser.add_argument("--die-height", type=float, default=0.20, help="Die step height in mm")
    parser.add_argument("--diameter", type=float, default=25.0, help="Wire diameter in um")
    parser.add_argument("--haz", type=float, default=0.65, help="HAZ stiffness multiplier")
    parser.add_argument("--hook", type=int, default=32, help="Pull hook node (20-44)")
    parser.add_argument("--epoxy", action="store_true", help="Enable Epoxy Mold Compound coupling")
    parser.add_argument("--years", type=float, default=0.0, help="Service aging duration in years")
    parser.add_argument("--steps", type=int, default=25, help="Solver steps")
    parser.add_argument("--model", type=str, default=None, help="Optional path to ONNX or PT model")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save full JSON output")
    args = parser.parse_args()

    num_wires = max(1, min(24, args.wires))
    manager = WiBOSolverManager(root_dir=ROOT, model_path=Path(args.model) if args.model else None)

    center = 0.5 * (num_wires - 1)
    specs = [
        {
            "side": "E",
            "offset_mm": (i - center) * args.pitch,
            "span_mm": args.span,
            "loop_height_mm": args.loop_height,
            "die_height_mm": args.die_height,
            "wire_diameter_um": args.diameter,
            "material": args.material,
            "youngs_modulus_mpa": args.youngs_gpa * 1000.0 if args.youngs_gpa is not None else None,
            "haz_weakness": args.haz,
            "test_mode": args.mode,
            "load_magnitude": args.load,
            "hook_position": args.hook,
            "epoxy_enabled": args.epoxy,
            "service_years": args.years,
        }
        for i in range(num_wires)
    ]

    t0 = time.perf_counter()
    init_pos, rest_pos, params = build_wirebond_batch_cases(specs)
    final_pos, history = manager.solve(init_pos, rest_pos, params, num_steps=args.steps)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    metrics = compute_batch_strain_and_stress(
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

    print(
        f"Engine: {manager.runtime_engine} | Model: {manager.model_path or 'fallback'} | "
        f"Wires: {num_wires} | Epoxy: {args.epoxy} | Years: {args.years:.1f} | "
        f"Total: {runtime_ms:.2f} ms ({runtime_ms / num_wires:.2f} ms/wire)"
    )
    print(f"{'Wire':>4s} {'Y(mm)':>7s} {'Stress(MPa)':>12s} {'Strain(%)':>10s} {'Life(%)':>8s} {'Danger Zone':>18s} {'Status':>14s}")
    print("-" * 80)
    for i, m in enumerate(metrics):
        y_mm = specs[i]["offset_mm"]
        timeline = compute_aging_timeline(
            m["max_stress_mpa"],
            m["max_strain_pct"],
            params["yield_mpa"][i],
            params["fracture_mpa"][i],
            args.years,
            params["delta_temp_c"][i],
            params["cycles_per_day"][i],
            args.epoxy,
        )
        yr_idx = min(len(timeline) - 1, int(round(args.years)))
        life = timeline[yr_idx]["remaining_life_pct"]
        print(
            f"{i + 1:4d} {y_mm:7.2f} {m['max_stress_mpa']:12.2f} {m['max_strain_pct']:10.2f} "
            f"{life:8.1f} {m['critical_zone']:>18s} {m['safety_status']:>14s}"
        )

    if args.json_out:
        out_payload = {
            "engine": manager.runtime_engine,
            "model_path": manager.model_path,
            "runtime_ms": round(runtime_ms, 2),
            "ms_per_wire": round(runtime_ms / num_wires, 2),
            "wires": metrics,
            "energy_history": history["energy_history"],
        }
        Path(args.json_out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(f"Saved JSON to {args.json_out}")


if __name__ == "__main__":
    main()
