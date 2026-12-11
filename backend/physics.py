import math
import torch


MATERIALS = {
    "Gold": {
        "symbol": "Au",
        "youngs_modulus_mpa": 78000.0,
        "yield_mpa": 180.0,
        "fracture_mpa": 520.0,
        "cte_ppm_c": 14.2,
    },
    "Copper": {
        "symbol": "Cu",
        "youngs_modulus_mpa": 117000.0,
        "yield_mpa": 250.0,
        "fracture_mpa": 750.0,
        "cte_ppm_c": 16.5,
    },
    "Aluminum": {
        "symbol": "Al",
        "youngs_modulus_mpa": 70000.0,
        "yield_mpa": 120.0,
        "fracture_mpa": 380.0,
        "cte_ppm_c": 23.1,
    },
}


def get_material_spec(material: str) -> dict:
    """Return default material mechanical properties for Gold, Copper, or Aluminum"""
    if material not in MATERIALS:
        raise ValueError(f"Unsupported material: {material}")
    return MATERIALS[material]


def build_wirebond_batch_cases(
    wire_specs: list[dict],
    num_nodes: int = 64,
    device: str | torch.device = "cpu",
):
    """Build a batched tensor problem [B, 64, 3] for parallel multi-wire PyTorch/ONNX solving"""
    if not wire_specs:
        raise ValueError("wire_specs must contain at least one wire")

    dtype = torch.float32
    B = len(wire_specs)
    N = num_nodes
    apex = 0.40

    span_vals = [float(s.get("span_mm", 2.0)) for s in wire_specs]
    loop_vals = [float(s.get("loop_height_mm", 0.45)) for s in wire_specs]
    die_vals = [float(s.get("die_height_mm", 0.20)) for s in wire_specs]
    diam_um_vals = [float(s.get("wire_diameter_um", 25.0)) for s in wire_specs]
    haz_vals = [float(s.get("haz_weakness", 0.65)) for s in wire_specs]
    sides = [str(s.get("side", "E")) for s in wire_specs]
    offsets = [float(s.get("offset_mm", s.get("y_offset_mm", 0.0))) for s in wire_specs]
    materials = [str(s.get("material", "Gold")) for s in wire_specs]
    test_modes = [str(s.get("test_mode", "pull")) for s in wire_specs]
    load_vals = [float(s.get("load_magnitude", 24.0)) for s in wire_specs]
    hook_raw = [int(s.get("hook_position", 32)) for s in wire_specs]

    e_mpa_vals = []
    yield_mpa_vals = []
    fracture_mpa_vals = []
    wire_cte_vals = []
    epoxy_enabled_vals = []
    epoxy_mod_vals = []
    epoxy_cte_vals = []
    service_years_vals = []
    delta_temp_vals = []
    cycles_per_day_vals = []
    haz_eff_vals = []
    strength_ret_vals = []

    for s in wire_specs:
        mat = get_material_spec(str(s.get("material", "Gold")))
        e_mpa = float(s["youngs_modulus_mpa"]) if s.get("youngs_modulus_mpa") is not None else mat["youngs_modulus_mpa"]
        y_mpa = float(s["yield_mpa"]) if s.get("yield_mpa") is not None else mat["yield_mpa"]
        f_mpa = float(s["fracture_mpa"]) if s.get("fracture_mpa") is not None else mat["fracture_mpa"]
        w_cte = float(s["wire_cte_ppm"]) if s.get("wire_cte_ppm") is not None else mat["cte_ppm_c"]
        yrs = max(0.0, float(s.get("service_years", 0.0)))
        dt_c = max(0.0, float(s.get("delta_temp_c", 85.0)))
        cpd = max(0.1, float(s.get("cycles_per_day", 2.0)))
        ep_on = bool(s.get("epoxy_enabled", False))
        ep_mod = max(0.5, float(s.get("epoxy_modulus_gpa", 16.0)))
        ep_cte = float(s.get("epoxy_cte_ppm", 12.0))

        haz_raw = float(s.get("haz_weakness", 0.65))
        haz_eff = max(0.25, min(1.0, haz_raw * (1.0 - 0.012 * yrs)))
        ret = 1.0 / (1.0 + 0.018 * yrs)

        e_mpa_vals.append(e_mpa)
        yield_mpa_vals.append(y_mpa)
        fracture_mpa_vals.append(f_mpa)
        wire_cte_vals.append(w_cte)
        epoxy_enabled_vals.append(ep_on)
        epoxy_mod_vals.append(ep_mod)
        epoxy_cte_vals.append(ep_cte)
        service_years_vals.append(yrs)
        delta_temp_vals.append(dt_c)
        cycles_per_day_vals.append(cpd)
        haz_eff_vals.append(haz_eff)
        strength_ret_vals.append(ret)

    span = torch.tensor(span_vals, dtype=dtype, device=device).view(B, 1)
    loop_h = torch.tensor(loop_vals, dtype=dtype, device=device).view(B, 1)
    die_h = torch.tensor(die_vals, dtype=dtype, device=device).view(B, 1)
    diam_mm = torch.tensor([d * 1e-3 for d in diam_um_vals], dtype=dtype, device=device).view(B, 1)

    z0 = torch.zeros_like(span)
    p0 = torch.cat([z0, z0, z0], dim=-1)
    p1 = torch.cat([z0, z0, 1.65 * (loop_h + 0.05 * die_h)], dim=-1)
    p2 = torch.cat([apex * span, z0, 1.10 * (loop_h + 0.05 * die_h)], dim=-1)
    p3 = torch.cat([span, z0, -die_h], dim=-1)

    m_samples = 512
    t = torch.linspace(0.0, 1.0, m_samples, dtype=dtype, device=device).view(1, m_samples, 1)
    omt = 1.0 - t

    def eval_bezier(cp1, cp2):
        return (
            (omt ** 3) * p0[:, None]
            + 3.0 * (omt ** 2) * t * cp1[:, None]
            + 3.0 * omt * (t ** 2) * cp2[:, None]
            + (t ** 3) * p3[:, None]
        )

    pts = eval_bezier(p1, p2)
    z_max = pts[:, :, 2].max(dim=1, keepdim=True).values.clamp(min=1e-4)
    sc = loop_h / z_max
    p1 = torch.cat([p1[:, :2], p1[:, 2:3] * sc], dim=-1)
    p2 = torch.cat([p2[:, :2], p2[:, 2:3] * sc], dim=-1)
    pts = eval_bezier(p1, p2)

    seg = torch.linalg.norm(pts[:, 1:] - pts[:, :-1], dim=-1)
    cs = torch.cat([torch.zeros((B, 1), dtype=dtype, device=device), seg.cumsum(dim=-1)], dim=-1)
    u_d = (cs / cs[:, -1:].clamp(min=1e-8)).contiguous()
    u_t = torch.linspace(0.0, 1.0, N, dtype=dtype, device=device).unsqueeze(0).expand(B, N).contiguous()
    hi = torch.searchsorted(u_d, u_t, right=True).clamp(1, m_samples - 1)
    lo = hi - 1
    denom = (u_d.gather(1, hi) - u_d.gather(1, lo)).clamp(min=1e-8)
    w = ((u_t - u_d.gather(1, lo)) / denom).unsqueeze(-1)
    rest_pos = pts.gather(1, lo.unsqueeze(-1).expand(B, N, 3)) * (1.0 - w) + pts.gather(
        1, hi.unsqueeze(-1).expand(B, N, 3)
    ) * w
    rest_pos[:, 0] = p0
    rest_pos[:, -1] = p3

    is_pinned = torch.zeros((B, N, 1), dtype=dtype, device=device)
    is_pinned[:, :2] = 1.0
    is_pinned[:, -2:] = 1.0

    haz_tensor = torch.tensor(haz_eff_vals, dtype=dtype, device=device).view(B, 1, 1)
    stiffness_scale = torch.ones((B, N, 1), dtype=dtype, device=device)
    stiffness_scale[:, 2:9] = haz_tensor

    e_mod = torch.tensor([e * 1e3 for e in e_mpa_vals], dtype=dtype, device=device).view(B, 1)
    area = math.pi * (0.5 * diam_mm) ** 2
    inertia = math.pi * (diam_mm ** 4) / 64.0
    rlen = torch.linalg.norm(rest_pos[:, 1:] - rest_pos[:, :-1], dim=-1).clamp(min=1e-8)
    alen = 0.5 * (rlen[:, :-1] + rlen[:, 1:])
    seg_stiff = 0.5 * (stiffness_scale[:, :-1, 0] + stiffness_scale[:, 1:, 0])
    k_stretch = (e_mod * area / rlen) * seg_stiff
    k_bend = e_mod * inertia / alen
    s_coord = torch.linspace(0.0, 1.0, N, dtype=dtype, device=device).view(1, N, 1).expand(B, N, 1).clone()

    # Optional Epoxy Mold Compound (EMC) elastic support around free loop nodes
    k_epoxy = torch.zeros((B, N), dtype=dtype, device=device)
    mean_rlen = rlen.mean(dim=-1)
    for b in range(B):
        if epoxy_enabled_vals[b]:
            k_val = float(epoxy_mod_vals[b]) * 1e3 * float(diam_mm[b, 0]) * float(mean_rlen[b]) * 0.45
            k_epoxy[b] = k_val * (1.0 - is_pinned[b, :, 0])

    ext_force = torch.zeros((B, N, 3), dtype=dtype, device=device)
    init_pos = rest_pos.clone()
    thermal_disps_mm = []
    resolved_hooks = []

    nfree = float(N - 4)
    for b in range(B):
        mode = test_modes[b]
        load_val = load_vals[b]
        yrs = service_years_vals[b]
        dt_c = delta_temp_vals[b]
        ep_on = epoxy_enabled_vals[b]
        pkg_cte = epoxy_cte_vals[b] if ep_on else 17.0
        w_cte = wire_cte_vals[b]

        # Cyclic CTE mismatch creep over service years (added when aging > 0 or epoxy enabled)
        aging_disp_mm = 0.0
        if yrs > 0.0 or ep_on:
            delta_cte = (abs(pkg_cte - 2.6) + 0.35 * abs(w_cte - pkg_cte)) * 1e-6
            aging_disp_mm = span_vals[b] * delta_cte * dt_c * (
                (0.22 if ep_on else 0.0) + 0.14 * math.sqrt(yrs)
            )
            init_pos[b, -2:, 0] += aging_disp_mm

        if mode == "pull":
            hook_idx = max(20, min(44, hook_raw[b]))
            ext_force[b, hook_idx, 2] = load_val
            resolved_hooks.append(hook_idx)
            thermal_disps_mm.append(aging_disp_mm)
        elif mode == "thermal":
            disp_mm = load_val * 1e-3
            init_pos[b, -2:, 0] += disp_mm
            resolved_hooks.append(-1)
            thermal_disps_mm.append(disp_mm + aging_disp_mm)
        elif mode == "sweep":
            sweep_scale = 1.25 if ep_on else 1.0
            ext_force[b, :, 1] = ((load_val * sweep_scale) / nfree) * (1.0 - is_pinned[b, :, 0])
            resolved_hooks.append(-1)
            thermal_disps_mm.append(aging_disp_mm)
        else:
            raise ValueError(f"Unsupported test_mode: {mode}")

    params = {
        "is_pinned": is_pinned,
        "stiffness_scale": stiffness_scale,
        "k_stretch": k_stretch,
        "k_bend": k_bend,
        "k_epoxy": k_epoxy,
        "ext_force": ext_force,
        "s_coord": s_coord,
        "span": span,
        "loop_height": loop_h,
        "die_height": die_h,
        "wire_diam_mm": diam_mm,
        "hook_node": resolved_hooks[0],
        "hook_nodes": resolved_hooks,
        "thermal_disp_mm": thermal_disps_mm[0],
        "thermal_disps_mm": thermal_disps_mm,
        "test_mode": test_modes[0],
        "test_modes": test_modes,
        "material": materials[0],
        "materials": materials,
        "sides": sides,
        "offsets_mm": offsets,
        "y_offsets_mm": offsets,
        "spans_mm": span_vals,
        "loop_heights_mm": loop_vals,
        "die_heights_mm": die_vals,
        "wire_diameters_um": diam_um_vals,
        "haz_weaknesses": haz_vals,
        "haz_effective": haz_eff_vals,
        "load_magnitudes": load_vals,
        "youngs_modulus_mpa": e_mpa_vals,
        "yield_mpa": yield_mpa_vals,
        "fracture_mpa": fracture_mpa_vals,
        "wire_cte_ppm": wire_cte_vals,
        "strength_retention": strength_ret_vals,
        "service_years": service_years_vals,
        "delta_temp_c": delta_temp_vals,
        "cycles_per_day": cycles_per_day_vals,
        "epoxy_enabled": epoxy_enabled_vals,
        "epoxy_modulus_gpa": epoxy_mod_vals,
        "epoxy_cte_ppm": epoxy_cte_vals,
    }
    return init_pos, rest_pos, params


def build_wirebond_case(
    span_mm: float = 2.0,
    loop_height_mm: float = 0.45,
    die_height_mm: float = 0.20,
    wire_diameter_um: float = 25.0,
    material: str = "Gold",
    haz_weakness: float = 0.65,
    test_mode: str = "pull",
    load_magnitude: float = 24.0,
    hook_position: int = 32,
    num_nodes: int = 64,
    device: str | torch.device = "cpu",
):
    """Build a single 64-node 3D wirebond rest geometry and physics parameters"""
    spec = {
        "span_mm": span_mm,
        "loop_height_mm": loop_height_mm,
        "die_height_mm": die_height_mm,
        "wire_diameter_um": wire_diameter_um,
        "material": material,
        "haz_weakness": haz_weakness,
        "test_mode": test_mode,
        "load_magnitude": load_magnitude,
        "hook_position": hook_position,
        "side": "E",
        "offset_mm": 0.0,
    }
    return build_wirebond_batch_cases([spec], num_nodes=num_nodes, device=device)


def compute_wire_energy(pos, rest_pos, params, return_components: bool = False):
    """Compute stretching, HAZ-scaled bending, epoxy support, and external load energy"""
    eps = 1e-8
    diff = pos[:, 1:] - pos[:, :-1]
    slen = torch.sqrt((diff ** 2).sum(dim=-1) + eps ** 2)
    rdiff = rest_pos[:, 1:] - rest_pos[:, :-1]
    rlen = torch.linalg.norm(rdiff, dim=-1).clamp(min=eps)

    e_stretch = 0.5 * (params["k_stretch"] * (slen - rlen) ** 2).sum(dim=-1)

    t = diff / slen.unsqueeze(-1)
    rt = rdiff / rlen.unsqueeze(-1)
    dcurv = (t[:, 1:] - t[:, :-1]) - (rt[:, 1:] - rt[:, :-1])
    e_bend = 0.5 * (params["k_bend"] * params["stiffness_scale"][:, 1:-1, 0] * (dcurv ** 2).sum(dim=-1)).sum(dim=-1)

    e_ext = -(params["ext_force"] * (pos - rest_pos)).sum(dim=(-1, -2))
    k_epoxy = params.get("k_epoxy")
    if k_epoxy is not None and bool((k_epoxy > 0).any().item()):
        e_epoxy = 0.5 * (k_epoxy * ((pos - rest_pos) ** 2).sum(dim=-1)).sum(dim=-1)
    else:
        e_epoxy = torch.zeros_like(e_stretch)

    total = e_stretch + e_bend + e_ext + e_epoxy
    if return_components:
        return total, (e_stretch, e_bend, e_ext, e_epoxy)
    return total


@torch.no_grad()
def compute_forces(pos, rest_pos, params, create_graph: bool = False):
    """Exact closed-form vectorized negative energy gradient forces masked on pinned nodes"""
    if create_graph:
        return compute_forces_autograd(pos, rest_pos, params, create_graph=True)

    eps = 1e-8
    diff = pos[:, 1:] - pos[:, :-1]
    slen = torch.sqrt((diff ** 2).sum(dim=-1) + eps ** 2)
    rdiff = rest_pos[:, 1:] - rest_pos[:, :-1]
    rlen = torch.linalg.norm(rdiff, dim=-1).clamp(min=eps)

    t = diff / slen.unsqueeze(-1)
    rt = rdiff / rlen.unsqueeze(-1)

    # Stretching gradient wrt diff
    g_stretch = (params["k_stretch"] * (slen - rlen)).unsqueeze(-1) * t

    # Bending gradient wrt diff
    dcurv = (t[:, 1:] - t[:, :-1]) - (rt[:, 1:] - rt[:, :-1])
    w_bend = (params["k_bend"] * params["stiffness_scale"][:, 1:-1, 0]).unsqueeze(-1)
    g_curv = w_bend * dcurv

    g_t = torch.zeros_like(diff)
    g_t[:, 1:] = g_t[:, 1:] + g_curv
    g_t[:, :-1] = g_t[:, :-1] - g_curv
    g_dot_t = (g_t * t).sum(dim=-1, keepdim=True)
    g_bend = (g_t - g_dot_t * t) / slen.unsqueeze(-1)

    g_diff = g_stretch + g_bend

    force = torch.zeros_like(pos)
    force[:, :-1] = force[:, :-1] + g_diff
    force[:, 1:] = force[:, 1:] - g_diff
    force = force + params["ext_force"]

    k_epoxy = params.get("k_epoxy")
    if k_epoxy is not None and bool((k_epoxy > 0).any().item()):
        force = force - k_epoxy.unsqueeze(-1) * (pos - rest_pos)

    return force * (1.0 - params["is_pinned"])


def compute_forces_autograd(pos, rest_pos, params, create_graph: bool = False):
    """Reference autograd force computation"""
    with torch.enable_grad():
        p_in = pos if pos.requires_grad else pos.detach().requires_grad_(True)
        energy = compute_wire_energy(p_in, rest_pos, params).sum()
        grad = torch.autograd.grad(energy, p_in, create_graph=create_graph, retain_graph=create_graph)[0]
    return -grad * (1.0 - params["is_pinned"])


def map_critical_zone(node_idx: int, test_mode: str, hook_position: int) -> str:
    """Map peak stress node index to a physical wirebond zone label"""
    if node_idx <= 1:
        return "Ball Bond Base"
    if node_idx <= 8:
        return "Ball Neck / HAZ"
    if node_idx <= 22:
        return "Rising Loop"
    if node_idx <= 42:
        if test_mode == "pull" and abs(node_idx - hook_position) <= 3:
            return "Hook Contact"
        return "Loop Apex"
    if node_idx <= 59:
        return "Descending Span"
    return "Wedge Bond Heel"


def compute_aging_timeline(
    base_stress_mpa: float,
    base_strain_pct: float,
    yield_mpa: float,
    fracture_mpa: float,
    service_years: float,
    delta_temp_c: float,
    cycles_per_day: float,
    epoxy_enabled: bool,
    epoxy_cte_ppm: float = 12.0,
    wire_cte_ppm: float = 14.2,
) -> list[dict]:
    """Compute over-the-year Coffin-Manson thermal fatigue, strain drift, and remaining life"""
    horizon = max(10, int(math.ceil(service_years)))
    cte_gap = abs((epoxy_cte_ppm if epoxy_enabled else 17.0) - 2.6) + 0.35 * abs(wire_cte_ppm - (epoxy_cte_ppm if epoxy_enabled else 17.0))
    cyc_strain_pct = max(base_strain_pct, 0.04) + (cte_gap * 1e-4) * delta_temp_c * (0.28 if epoxy_enabled else 0.18)
    n_f = max(40.0, 2200.0 / (max(cyc_strain_pct, 0.08) ** 1.95))

    timeline = []
    for yr in range(horizon + 1):
        cycles = yr * 365.0 * cycles_per_day
        creep_factor = 1.0 + 0.032 * math.sqrt(yr) * (delta_temp_c / 85.0)
        yr_strain = base_strain_pct * creep_factor + (cte_gap * 1e-4) * delta_temp_c * 0.08 * math.sqrt(yr)
        yr_stress = base_stress_mpa * creep_factor
        eff_frac = fracture_mpa / (1.0 + 0.018 * yr)
        stress_ratio = max(0.0, yr_stress / max(eff_frac, 1.0))
        damage_pct = min(100.0, 100.0 * ((cycles / n_f) * (0.25 + 0.75 * (stress_ratio ** 1.4))))
        rem_life = max(0.0, 100.0 - damage_pct)
        timeline.append(
            {
                "year": yr,
                "cycles": int(round(cycles)),
                "strain_pct": round(yr_strain, 3),
                "stress_mpa": round(yr_stress, 1),
                "fatigue_damage_pct": round(damage_pct, 2),
                "remaining_life_pct": round(rem_life, 1),
            }
        )
    return timeline


@torch.no_grad()
def compute_batch_strain_and_stress(
    pos,
    rest_pos,
    wire_diam_mm: float | torch.Tensor,
    materials: list[str] | str,
    test_modes: list[str] | str = "pull",
    hook_positions: list[int] | int = 32,
    youngs_modulus_mpa: list[float] | None = None,
    yield_mpa: list[float] | None = None,
    fracture_mpa: list[float] | None = None,
    strength_retention: list[float] | None = None,
) -> list[dict]:
    """Vectorized per-node strain (%), von Mises stress (MPa), and safety status across a batch"""
    eps = 1e-8
    bsz, num_nodes, _ = pos.shape

    mat_list = [materials] * bsz if isinstance(materials, str) else list(materials)
    mode_list = [test_modes] * bsz if isinstance(test_modes, str) else list(test_modes)
    hook_list = [int(hook_positions)] * bsz if isinstance(hook_positions, int) else [int(h) for h in hook_positions]

    e_list = (
        list(youngs_modulus_mpa)
        if youngs_modulus_mpa is not None
        else [get_material_spec(m)["youngs_modulus_mpa"] for m in mat_list]
    )
    y_list = (
        list(yield_mpa)
        if yield_mpa is not None
        else [get_material_spec(m)["yield_mpa"] for m in mat_list]
    )
    f_list = (
        list(fracture_mpa)
        if fracture_mpa is not None
        else [get_material_spec(m)["fracture_mpa"] for m in mat_list]
    )
    ret_list = list(strength_retention) if strength_retention is not None else [1.0] * bsz

    diff = pos[:, 1:] - pos[:, :-1]
    slen = torch.linalg.norm(diff, dim=-1).clamp(min=eps)
    rdiff = rest_pos[:, 1:] - rest_pos[:, :-1]
    rlen = torch.linalg.norm(rdiff, dim=-1).clamp(min=eps)

    sax = (slen - rlen).abs() / rlen
    nax = torch.zeros((bsz, num_nodes), device=pos.device, dtype=pos.dtype)
    nax[:, 0] = sax[:, 0]
    nax[:, -1] = sax[:, -1]
    nax[:, 1:-1] = 0.5 * (sax[:, :-1] + sax[:, 1:])

    t = diff / slen.unsqueeze(-1)
    rt = rdiff / rlen.unsqueeze(-1)
    dc = torch.linalg.norm((t[:, 1:] - t[:, :-1]) - (rt[:, 1:] - rt[:, :-1]), dim=-1)
    alen = (0.5 * (rlen[:, :-1] + rlen[:, 1:])).clamp(min=eps)
    rad = 0.5 * (wire_diam_mm.view(bsz, 1) if torch.is_tensor(wire_diam_mm) else float(wire_diam_mm))

    nb = torch.zeros((bsz, num_nodes), device=pos.device, dtype=pos.dtype)
    nb[:, 1:-1] = rad * (dc / alen)

    total_strain = nax + nb
    e_mpa_vec = torch.tensor(e_list, device=pos.device, dtype=pos.dtype).view(bsz, 1)

    axial_pct_all = (nax * 100.0).cpu().tolist()
    bending_pct_all = (nb * 100.0).cpu().tolist()
    strain_pct_tensor = total_strain * 100.0
    stress_mpa_tensor = total_strain * e_mpa_vec

    strain_all = strain_pct_tensor.cpu().tolist()
    stress_all = stress_mpa_tensor.cpu().tolist()
    crit_nodes = torch.argmax(stress_mpa_tensor, dim=-1).cpu().tolist()

    results = []
    for b in range(bsz):
        c_node = int(crit_nodes[b])
        max_strain = float(strain_all[b][c_node])
        max_stress = float(stress_all[b][c_node])
        eff_yield = y_list[b] * ret_list[b]
        eff_frac = f_list[b] * ret_list[b]
        if max_stress >= eff_frac:
            status = "Fracture Risk"
        elif max_stress >= eff_yield:
            status = "Yield Warning"
        else:
            status = "Safe"

        results.append(
            {
                "node_axial_strains": [round(float(v), 5) for v in axial_pct_all[b]],
                "node_bending_strains": [round(float(v), 5) for v in bending_pct_all[b]],
                "node_strains": [round(float(v), 5) for v in strain_all[b]],
                "node_stresses_mpa": [round(float(v), 3) for v in stress_all[b]],
                "max_strain_pct": round(max_strain, 4),
                "max_stress_mpa": round(max_stress, 2),
                "critical_node": c_node,
                "critical_zone": map_critical_zone(c_node, mode_list[b], hook_list[b]),
                "safety_status": status,
            }
        )
    return results


@torch.no_grad()
def compute_strain_and_stress(
    pos,
    rest_pos,
    wire_diam_mm: float | torch.Tensor,
    material: str,
    test_mode: str = "pull",
    hook_position: int = 32,
) -> dict:
    """Compute single-wire strain and stress metrics"""
    return compute_batch_strain_and_stress(
        pos,
        rest_pos,
        wire_diam_mm,
        material,
        test_modes=test_mode,
        hook_positions=hook_position,
    )[0]
