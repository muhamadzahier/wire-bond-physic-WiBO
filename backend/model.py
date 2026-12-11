import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from physics import build_wirebond_case, compute_forces, compute_wire_energy

torch.set_num_threads(1)


DEFAULT_MODEL_CONFIG = {
    "model_name": "WiBO v1.0 (85K)",
    "version": "1.0",
    "num_parameters": 85125,
    "model": {
        "num_nodes": 64,
        "node_in_dim": 12,
        "edge_in_dim": 4,
        "hidden_dim": 64,
        "num_mp_layers": 3,
        "hop_offsets": [1, 4, 16],
    },
    "solver": {
        "default_num_steps": 10,
        "max_line_search_halvings": 4,
        "ax_weight": 0.83727348,
    },
}


def build_multihop_neighbors(num_nodes: int = 64, offsets=(1, 4, 16)) -> torch.Tensor:
    offs = []
    for d in offsets:
        offs.extend([-d, d])
    idx = torch.arange(num_nodes).unsqueeze(1) + torch.tensor(offs).unsqueeze(0)
    return idx.clamp(0, num_nodes - 1)


def build_rod_greens(num_nodes: int = 64, pin_l: int = 2, pin_r: int = 2):
    d1 = torch.zeros((num_nodes - 1, num_nodes), dtype=torch.float64)
    for i in range(num_nodes - 1):
        d1[i, i] = -1.0
        d1[i, i + 1] = 1.0
    d1_free = d1[:, pin_l : num_nodes - pin_r]
    ga_f = torch.linalg.inv(
        d1_free.T @ d1_free + 1e-6 * torch.eye(num_nodes - pin_l - pin_r, dtype=torch.float64)
    )
    ga_f = ga_f / ga_f.abs().max()
    g_ax = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    g_ax[pin_l : num_nodes - pin_r, pin_l : num_nodes - pin_r] = ga_f.float()

    d2 = torch.zeros((num_nodes - 2, num_nodes), dtype=torch.float64)
    for i in range(num_nodes - 2):
        d2[i, i] = 1.0
        d2[i, i + 1] = -2.0
        d2[i, i + 2] = 1.0
    d2_free = d2[:, pin_l : num_nodes - pin_r]
    gb_f = torch.linalg.inv(
        d2_free.T @ d2_free + 1e-4 * torch.eye(num_nodes - pin_l - pin_r, dtype=torch.float64)
    )
    gb_f = gb_f / gb_f.abs().max()
    g_bend = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    g_bend[pin_l : num_nodes - pin_r, pin_l : num_nodes - pin_r] = gb_f.float()
    return g_bend, g_ax


class MessagePassingLayer(nn.Module):
    def __init__(self, hidden_dim: int = 64, edge_in_dim: int = 4):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, nbr_idx, edge_feat):
        bsz, num_nodes, hid = h.shape
        k_nbrs = nbr_idx.shape[1]
        h_i = h.unsqueeze(2).expand(bsz, num_nodes, k_nbrs, hid)
        h_j = h[:, nbr_idx]
        msg = self.edge_mlp(torch.cat([h_i, h_j, edge_feat], dim=-1))
        agg = msg.mean(dim=2)
        return self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))


class WiBONet(nn.Module):
    """Multi-hop Graph Neural Network step predictor for 64-node 3D wirebond optimization"""

    def __init__(
        self,
        num_nodes: int = 64,
        node_in_dim: int = 12,
        edge_in_dim: int = 4,
        hidden_dim: int = 64,
        num_mp_layers: int = 3,
        hop_offsets=(1, 4, 16),
    ):
        super().__init__()
        self.register_buffer("nbr_idx", build_multihop_neighbors(num_nodes, hop_offsets))
        g_bend, g_ax = build_rod_greens(num_nodes)
        self.register_buffer("G_bend", g_bend)
        self.register_buffer("G_ax", g_ax)
        self.encoder = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.mp_layers = nn.ModuleList(
            [MessagePassingLayer(hidden_dim, edge_in_dim) for _ in range(num_mp_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        nn.init.normal_(self.head[-1].weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias)
        self.skip_weight = nn.Parameter(torch.tensor(1.0))
        self.ax_logit = nn.Parameter(torch.tensor(1.5))

    def forward(self, pos, f_t, f_prev, dx_prev, stiffness_scale, is_pinned, s_coord):
        free = 1.0 - is_pinned
        nfree = free.sum(dim=1, keepdim=True).clamp(min=1.0)
        f_rms = torch.sqrt(((f_t * free) ** 2).sum(dim=(1, 2), keepdim=True) / (3.0 * nfree) + 1e-16)
        f_t_n = (f_t / f_rms).clamp(-20.0, 20.0)
        f_p_n = (f_prev / f_rms).clamp(-20.0, 20.0)
        dx_rms = torch.sqrt(((dx_prev * free) ** 2).sum(dim=(1, 2), keepdim=True) / (3.0 * nfree) + 1e-16)
        dx_n = torch.where(dx_rms > 1e-12, (dx_prev / dx_rms).clamp(-20.0, 20.0), torch.zeros_like(dx_prev))

        node_feat = torch.cat([f_t_n, f_p_n, dx_n, stiffness_scale, is_pinned, s_coord], dim=-1)
        rel = pos[:, self.nbr_idx] - pos.unsqueeze(2)
        dist = torch.sqrt((rel ** 2).sum(dim=-1, keepdim=True) + 1e-12)
        edge_feat = torch.cat([rel, dist], dim=-1)

        h = self.encoder(node_feat)
        for layer in self.mp_layers:
            h = layer(h, self.nbr_idx, edge_feat)
        raw = self.head(h) + self.skip_weight * f_t_n
        return torch.matmul(self.G_bend, raw) * free


class OnnxWiBONetWrapper:
    """ONNX Runtime wrapper for WiBONet matching PyTorch forward signature"""

    def __init__(self, onnx_path: Path, num_nodes: int = 64, ax_weight: float = 0.83727348):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        _, g_ax = build_rod_greens(num_nodes)
        self.G_ax = g_ax
        self.G_ax_np = g_ax.numpy().astype(np.float32)
        self.ax_weight = float(ax_weight)
        self.in_names = [inp.name for inp in self.session.get_inputs()]
        self.out_name = self.session.get_outputs()[0].name

    def eval(self):
        return self

    def __call__(self, pos, f_t, f_prev, dx_prev, stiffness_scale, is_pinned, s_coord):
        tensors = [pos, f_t, f_prev, dx_prev, stiffness_scale, is_pinned, s_coord]
        feed = {
            name: np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)
            for name, t in zip(self.in_names, tensors)
        }
        out = self.session.run([self.out_name], feed)[0]
        return torch.from_numpy(out).to(device=pos.device, dtype=pos.dtype)


def _thomas_solve_np(diag: np.ndarray, off: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """O(N) vectorized tridiagonal solver for axial inextensibility projection"""
    bsz, m_dim = diag.shape
    c = np.empty((bsz, m_dim - 1), dtype=np.float32)
    d = np.empty((bsz, m_dim), dtype=np.float32)

    inv_b = 1.0 / diag[:, 0]
    c[:, 0] = off[:, 0] * inv_b
    d[:, 0] = rhs[:, 0] * inv_b
    for i in range(1, m_dim - 1):
        inv_b = 1.0 / (diag[:, i] - off[:, i - 1] * c[:, i - 1])
        c[:, i] = off[:, i] * inv_b
        d[:, i] = (rhs[:, i] - off[:, i - 1] * d[:, i - 1]) * inv_b
    inv_b = 1.0 / (diag[:, m_dim - 1] - off[:, m_dim - 2] * c[:, m_dim - 2])
    d[:, m_dim - 1] = (rhs[:, m_dim - 1] - off[:, m_dim - 2] * d[:, m_dim - 2]) * inv_b

    x = np.empty_like(d)
    x[:, m_dim - 1] = d[:, m_dim - 1]
    for i in range(m_dim - 2, -1, -1):
        x[:, i] = d[:, i] - c[:, i] * x[:, i + 1]
    return x


def _energy_np(p, rest0, rlen, rt_curv, k_s, k_b, stiff_mid, ext_f, k_ep, has_ep):
    diff = p[:, 1:] - p[:, :-1]
    slen = np.sqrt((diff * diff).sum(axis=-1) + 1e-16)
    e_s = 0.5 * (k_s * (slen - rlen) ** 2).sum(axis=-1)
    t = diff / slen[..., None]
    dcurv = (t[:, 1:] - t[:, :-1]) - rt_curv
    e_b = 0.5 * (k_b * stiff_mid * (dcurv * dcurv).sum(axis=-1)).sum(axis=-1)
    e_e = -(ext_f * (p - rest0)).sum(axis=(-1, -2))
    total = e_s + e_b + e_e
    if has_ep:
        total = total + 0.5 * (k_ep * ((p - rest0) ** 2).sum(axis=-1)).sum(axis=-1)
    return total


def _forces_np(p, rest0, rlen, rt_curv, k_s, wb, ext_f, k_ep, has_ep, free):
    diff = p[:, 1:] - p[:, :-1]
    slen = np.sqrt((diff * diff).sum(axis=-1) + 1e-16)
    t = diff / slen[..., None]
    g_s = (k_s * (slen - rlen))[..., None] * t
    dcurv = (t[:, 1:] - t[:, :-1]) - rt_curv
    g_c = wb * dcurv
    g_t = np.zeros_like(diff)
    g_t[:, 1:] += g_c
    g_t[:, :-1] -= g_c
    g_b = (g_t - (g_t * t).sum(axis=-1, keepdims=True) * t) / slen[..., None]
    g_d = g_s + g_b
    f = np.zeros_like(p)
    f[:, :-1] += g_d
    f[:, 1:] -= g_d
    f += ext_f
    if has_ep:
        f -= k_ep[..., None] * (p - rest0)
    return f * free


def _directional_newton_np(p, f_t, d_vec, max_step, rest0, rlen, rt_curv, k_s, wb, ext_f, k_ep, has_ep, free):
    bsz = p.shape[0]
    dn = np.sqrt((d_vec * d_vec).sum(axis=(-1, -2), keepdims=True) + 1e-16)
    active = dn > 1e-12
    if not active.any():
        return np.zeros_like(p)
    du = np.where(active, d_vec / np.maximum(dn, 1e-12), 0.0).astype(np.float32)
    fe = _forces_np(p + 1e-4 * du, rest0, rlen, rt_curv, k_s, wb, ext_f, k_ep, has_ep, free)
    gd = (f_t * du).sum(axis=(-1, -2))
    curv = ((f_t - fe) * du).sum(axis=(-1, -2)) / 1e-4
    alpha = np.clip(gd / np.maximum(curv, 1.0), -max_step, max_step)
    alpha = np.where(active.reshape(bsz), alpha, 0.0)
    return (alpha.reshape(bsz, 1, 1) * du).astype(np.float32)


def wibo_solve_onnx_np(onnx_wrapper, init_pos, rest_pos, params, num_steps: int = 10, max_halvings: int = 4, cancel_check=None):
    """Pure-NumPy + ONNX Runtime + O(N) Thomas tridiagonal batched solver"""
    p = np.ascontiguousarray(init_pos.detach().cpu().numpy(), dtype=np.float32)
    rest0 = np.ascontiguousarray(rest_pos.detach().cpu().numpy(), dtype=np.float32)
    k_s = np.ascontiguousarray(params["k_stretch"].detach().cpu().numpy(), dtype=np.float32)
    k_b = np.ascontiguousarray(params["k_bend"].detach().cpu().numpy(), dtype=np.float32)
    stiff = np.ascontiguousarray(params["stiffness_scale"].detach().cpu().numpy(), dtype=np.float32)
    pin = np.ascontiguousarray(params["is_pinned"].detach().cpu().numpy(), dtype=np.float32)
    s_coord = np.ascontiguousarray(params["s_coord"].detach().cpu().numpy(), dtype=np.float32)
    ext_f = np.ascontiguousarray(params["ext_force"].detach().cpu().numpy(), dtype=np.float32)
    k_ep_t = params.get("k_epoxy")
    k_ep = np.ascontiguousarray(k_ep_t.detach().cpu().numpy(), dtype=np.float32) if k_ep_t is not None else np.zeros((p.shape[0], p.shape[1]), dtype=np.float32)
    has_ep = bool((k_ep > 0).any())

    free = (1.0 - pin).astype(np.float32)
    m_free = free[:, :, 0]
    diag_base = (m_free[:, :-1] + m_free[:, 1:] + 1e-4).astype(np.float32)
    stiff_mid = stiff[:, 1:-1, 0]
    wb = (k_b * stiff_mid)[..., None].astype(np.float32)

    rdiff = rest0[:, 1:] - rest0[:, :-1]
    rlen = np.maximum(np.linalg.norm(rdiff, axis=-1), 1e-8).astype(np.float32)
    rt = rdiff / rlen[..., None]
    rt_curv = (rt[:, 1:] - rt[:, :-1]).astype(np.float32)
    l_seg = rlen.mean(axis=-1)

    bsz = p.shape[0]
    fp = np.zeros_like(p)
    dxp = np.zeros_like(p)
    alphas = tuple(0.5 ** k for k in range(max_halvings + 1))

    cur_e = _energy_np(p, rest0, rlen, rt_curv, k_s, k_b, stiff_mid, ext_f, k_ep, has_ep)
    e_hist = [cur_e.tolist()]
    f_hist = []
    a_hist = []
    step_frames = [torch.from_numpy(p.copy())]

    in_names = onnx_wrapper.in_names
    out_name = onnx_wrapper.out_name
    sess = onnx_wrapper.session
    g_ax_np = onnx_wrapper.G_ax_np
    ax_w = onnx_wrapper.ax_weight

    for _ in range(num_steps):
        if cancel_check is not None and cancel_check():
            return torch.from_numpy(p), None

        ft = _forces_np(p, rest0, rlen, rt_curv, k_s, wb, ext_f, k_ep, has_ep, free)
        f_norms = np.linalg.norm(ft, axis=-1).max(axis=-1)
        f_hist.append(f_norms.tolist())

        if float(f_norms.max()) < 1e-9:
            step_frames.append(torch.from_numpy(p.copy()))
            e_hist.append(cur_e.tolist())
            a_hist.append([0.0] * bsz)
            continue

        feed = {
            in_names[0]: p,
            in_names[1]: ft,
            in_names[2]: fp,
            in_names[3]: dxp,
            in_names[4]: stiff,
            in_names[5]: pin,
            in_names[6]: s_coord,
        }
        raw_d = sess.run([out_name], feed)[0]

        diff = p[:, 1:] - p[:, :-1]
        slen = np.maximum(np.linalg.norm(diff, axis=-1), 1e-8)
        t_v = diff / slen[..., None]
        off = -m_free[:, 1:-1] * (t_v[:, :-1] * t_v[:, 1:]).sum(axis=-1)
        j_v = (t_v * (raw_d[:, 1:] - raw_d[:, :-1])).sum(axis=-1)
        lam = _thomas_solve_np(diag_base, off, j_v)
        corr = lam[..., None] * t_v
        db = raw_d.copy()
        db[:, :-1] += m_free[:, :-1, None] * corr
        db[:, 1:] -= m_free[:, 1:, None] * corr

        dxb = _directional_newton_np(p, ft, db * free, 6.0 * l_seg, rest0, rlen, rt_curv, k_s, wb, ext_f, k_ep, has_ep, free)
        dax = np.matmul(g_ax_np, ft) * free
        dxa = _directional_newton_np(p, ft, dax, 3.0 * l_seg, rest0, rlen, rt_curv, k_s, wb, ext_f, k_ep, has_ep, free)
        dx = dxb + ax_w * dxa

        best_alpha = np.zeros(bsz, dtype=np.float32)
        accepted = np.zeros(bsz, dtype=bool)
        new_e = cur_e.copy()

        for alpha in alphas:
            cand_p = p + alpha * dx
            cand_e = _energy_np(cand_p, rest0, rlen, rt_curv, k_s, k_b, stiff_mid, ext_f, k_ep, has_ep)
            better = (~accepted) & (cand_e < cur_e)
            if better.any():
                best_alpha = np.where(better, alpha, best_alpha)
                new_e = np.where(better, cand_e, new_e)
                accepted |= better
            if accepted.all():
                break

        applied_dx = best_alpha.reshape(bsz, 1, 1) * dx
        p = np.ascontiguousarray(p + applied_dx, dtype=np.float32)
        cur_e = new_e
        fp = ft
        dxp = applied_dx
        e_hist.append(cur_e.tolist())
        a_hist.append(best_alpha.tolist())
        step_frames.append(torch.from_numpy(p.copy()))

    f_end = _forces_np(p, rest0, rlen, rt_curv, k_s, wb, ext_f, k_ep, has_ep, free)
    f_hist.append(np.linalg.norm(f_end, axis=-1).max(axis=-1).tolist())

    return torch.from_numpy(p), {
        "step_frames": step_frames,
        "energy_history": e_hist,
        "max_force_history": f_hist,
        "accepted_alphas": a_hist,
    }


def project_inextensible(pos, params, raw_d):
    """Project displacement raw_d onto the axial inextensibility subspace via direct tridiagonal solve"""
    m = 1.0 - params["is_pinned"][:, :, 0]
    diff = pos[:, 1:] - pos[:, :-1]
    slen = torch.linalg.norm(diff, dim=-1).clamp(min=1e-8)
    t = diff / slen.unsqueeze(-1)
    diag = m[:, :-1] + m[:, 1:] + 1e-4
    off = -m[:, 1:-1] * (t[:, :-1] * t[:, 1:]).sum(dim=-1)
    mat_a = torch.diag_embed(diag) + torch.diag_embed(off, offset=1) + torch.diag_embed(off, offset=-1)

    j_v = (t * (raw_d[:, 1:] - raw_d[:, :-1])).sum(dim=-1)
    lam_b = torch.linalg.solve(mat_a, j_v.unsqueeze(-1)).squeeze(-1)
    corr_b = lam_b.unsqueeze(-1) * t

    d_bend = raw_d.clone()
    d_bend[:, :-1] = d_bend[:, :-1] + m[:, :-1].unsqueeze(-1) * corr_b
    d_bend[:, 1:] = d_bend[:, 1:] - m[:, 1:].unsqueeze(-1) * corr_b
    return d_bend


def directional_newton(pos, rest_pos, params, f_t, d_vec, max_step, eps: float = 1e-4):
    bsz = pos.shape[0]
    d_norm = torch.sqrt((d_vec ** 2).sum(dim=(-1, -2), keepdim=True) + 1e-16)
    active = d_norm > 1e-12
    if not bool(active.any().item()):
        return torch.zeros_like(pos)
    d_unit = torch.where(active, d_vec / d_norm.clamp(min=1e-12), torch.zeros_like(d_vec))
    f_eps = compute_forces(pos + eps * d_unit, rest_pos, params)
    g_dot = (f_t * d_unit).sum(dim=(-1, -2))
    curv = ((f_t - f_eps) * d_unit).sum(dim=(-1, -2)) / eps
    alpha = (g_dot / curv.clamp(min=1.0)).clamp(-max_step, max_step)
    alpha = torch.where(active.view(bsz), alpha, torch.zeros_like(alpha))
    return alpha.view(bsz, 1, 1) * d_unit


def compute_wibo_step(model, pos, rest_pos, params, f_t, f_prev, dx_prev):
    free = 1.0 - params["is_pinned"]
    l_seg = torch.linalg.norm(rest_pos[:, 1:] - rest_pos[:, :-1], dim=-1).mean(dim=-1)

    raw_d = model(pos, f_t, f_prev, dx_prev, params["stiffness_scale"], params["is_pinned"], params["s_coord"])
    d_bend = project_inextensible(pos, params, raw_d)
    dx_bend = directional_newton(pos, rest_pos, params, f_t, d_bend * free, 6.0 * l_seg)

    g_ax = model.G_ax.to(pos.device)
    d_ax = torch.matmul(g_ax, f_t) * free
    dx_ax = directional_newton(pos, rest_pos, params, f_t, d_ax, 3.0 * l_seg)
    ax_weight = model.ax_weight if hasattr(model, "ax_weight") else torch.sigmoid(model.ax_logit)
    return dx_bend + ax_weight * dx_ax


def _run_line_search(pos, dx, cur_e, rest_pos, params, alphas):
    bsz = pos.shape[0]
    best_alpha = torch.zeros(bsz, device=pos.device, dtype=pos.dtype)
    accepted = torch.zeros(bsz, device=pos.device, dtype=torch.bool)
    new_e = cur_e.clone()

    for alpha in alphas:
        cand_pos = pos + alpha * dx
        cand_e = compute_wire_energy(cand_pos, rest_pos, params)
        better = (~accepted) & (cand_e < cur_e)
        if better.any():
            best_alpha = torch.where(better, torch.full_like(best_alpha, alpha), best_alpha)
            new_e = torch.where(better, cand_e, new_e)
            accepted = accepted | better
        if accepted.all():
            break

    applied_dx = best_alpha.view(bsz, 1, 1) * dx
    return pos + applied_dx, applied_dx, new_e, best_alpha


@torch.no_grad()
def wibo_solve(model, init_pos, rest_pos, params, num_steps: int = 10, max_halvings: int = 4, cancel_check=None):
    """Run batched WiBONet optimization across B wires simultaneously with Energy Safety Gate"""
    if isinstance(model, OnnxWiBONetWrapper):
        return wibo_solve_onnx_np(model, init_pos, rest_pos, params, num_steps=num_steps, max_halvings=max_halvings, cancel_check=cancel_check)

    model.eval()
    pos = init_pos.clone().detach()
    f_prev = torch.zeros_like(pos)
    dx_prev = torch.zeros_like(pos)
    alphas = tuple(0.5 ** k for k in range(max_halvings + 1))

    cur_e = compute_wire_energy(pos, rest_pos, params)
    e_hist = [cur_e.cpu().tolist()]
    f_hist = []
    a_hist = []
    step_frames = [pos.cpu().clone()]

    for _ in range(num_steps):
        if cancel_check is not None and cancel_check():
            return pos, None

        f_t = compute_forces(pos, rest_pos, params)
        f_norms = torch.linalg.norm(f_t, dim=-1).max(dim=-1).values
        f_hist.append(f_norms.cpu().tolist())

        if float(f_norms.max().item()) < 1e-9:
            step_frames.append(pos.cpu().clone())
            e_hist.append(cur_e.cpu().tolist())
            a_hist.append([0.0] * pos.shape[0])
            continue

        dx = compute_wibo_step(model, pos, rest_pos, params, f_t, f_prev, dx_prev)
        pos, applied_dx, cur_e, best_alpha = _run_line_search(pos, dx, cur_e, rest_pos, params, alphas)
        f_prev = f_t
        dx_prev = applied_dx
        e_hist.append(cur_e.cpu().tolist())
        a_hist.append(best_alpha.cpu().tolist())
        step_frames.append(pos.cpu().clone())

    f_end = compute_forces(pos, rest_pos, params)
    f_hist.append(torch.linalg.norm(f_end, dim=-1).max(dim=-1).values.cpu().tolist())

    return pos, {
        "step_frames": step_frames,
        "energy_history": e_hist,
        "max_force_history": f_hist,
        "accepted_alphas": a_hist,
    }


@torch.no_grad()
def fallback_solve(init_pos, rest_pos, params, num_steps: int = 10, max_halvings: int = 4, cancel_check=None):
    """Built-in batched PyTorch gradient descent solver with rod preconditioning and Energy Safety Gate"""
    pos = init_pos.clone().detach()
    num_nodes = pos.shape[1]
    g_bend, g_ax = build_rod_greens(num_nodes)
    g_bend = g_bend.to(pos.device)
    g_ax = g_ax.to(pos.device)
    free = 1.0 - params["is_pinned"]
    alphas = tuple(0.5 ** k for k in range(max_halvings + 2))

    cur_e = compute_wire_energy(pos, rest_pos, params)
    e_hist = [cur_e.cpu().tolist()]
    f_hist = []
    a_hist = []
    step_frames = [pos.cpu().clone()]

    for _ in range(num_steps):
        if cancel_check is not None and cancel_check():
            return pos, None

        f_t = compute_forces(pos, rest_pos, params)
        f_norms = torch.linalg.norm(f_t, dim=-1).max(dim=-1).values
        f_hist.append(f_norms.cpu().tolist())

        if float(f_norms.max().item()) < 1e-9:
            step_frames.append(pos.cpu().clone())
            e_hist.append(cur_e.cpu().tolist())
            a_hist.append([0.0] * pos.shape[0])
            continue

        l_seg = torch.linalg.norm(rest_pos[:, 1:] - rest_pos[:, :-1], dim=-1).mean(dim=-1)
        raw_d = torch.matmul(g_bend, f_t) * free
        d_bend = project_inextensible(pos, params, raw_d)

        dx_bend = directional_newton(pos, rest_pos, params, f_t, d_bend * free, 6.0 * l_seg)
        d_ax = torch.matmul(g_ax, f_t) * free
        dx_ax = directional_newton(pos, rest_pos, params, f_t, d_ax, 3.0 * l_seg)
        dx = dx_bend + 0.82 * dx_ax

        pos, _, cur_e, best_alpha = _run_line_search(pos, dx, cur_e, rest_pos, params, alphas)
        e_hist.append(cur_e.cpu().tolist())
        a_hist.append(best_alpha.cpu().tolist())
        step_frames.append(pos.cpu().clone())

    f_end = compute_forces(pos, rest_pos, params)
    f_hist.append(torch.linalg.norm(f_end, dim=-1).max(dim=-1).values.cpu().tolist())

    return pos, {
        "step_frames": step_frames,
        "energy_history": e_hist,
        "max_force_history": f_hist,
        "accepted_alphas": a_hist,
    }


class WiBOSolverManager:
    """Loads WiBONet ONNX model first, falls back to PyTorch weights, or uses gradient descent fallback"""

    def __init__(self, root_dir: Path | None = None, model_path: Path | None = None, config_path: Path | None = None):
        self.root_dir = root_dir or Path(__file__).resolve().parent.parent
        self.config = json.loads(json.dumps(DEFAULT_MODEL_CONFIG))
        self.model = None
        self.model_loaded = False
        self.solver_mode = "fallback"
        self.runtime_engine = "fallback"
        self.model_path: str | None = None
        self.num_parameters = 0

        self._load(model_path, config_path)

    def _resolve_config_path(self, config_path: Path | None):
        if config_path is not None:
            cp = Path(config_path)
            return cp if cp.exists() else None
        for cp in [
            self.root_dir / "models" / "wibo_config.json",
            self.root_dir / "models" / "wibo_v1.0_85k_config.json",
            self.root_dir / "wibo_v1.0_85k_config.json",
        ]:
            if cp.exists():
                return cp
        return None

    def _resolve_candidates(self, model_path: Path | None):
        if model_path is not None:
            mp = Path(model_path)
            return [mp] if mp.exists() else []
        return [
            p
            for p in [
                self.root_dir / "models" / "wibo_v1.0_85k.onnx",
                self.root_dir / "models" / "wibo_model.onnx",
                self.root_dir / "wibo_v1.0_85k.onnx",
                self.root_dir / "models" / "wibo_model.pt",
                self.root_dir / "models" / "wibo_v1.0_85k.pt",
                self.root_dir / "wibo_v1.0_85k.pt",
            ]
            if p.exists()
        ]

    def _load(self, model_path: Path | None, config_path: Path | None):
        cp = self._resolve_config_path(config_path)
        if cp is not None:
            try:
                self.config = json.loads(cp.read_text(encoding="utf-8"))
            except Exception:
                pass

        for mp in self._resolve_candidates(model_path):
            try:
                if mp.suffix.lower() == ".onnx":
                    num_nodes = int(self.config.get("model", {}).get("num_nodes", 64))
                    ax_weight = float(self.config.get("solver", {}).get("ax_weight", 0.83727348))
                    net = OnnxWiBONetWrapper(mp, num_nodes=num_nodes, ax_weight=ax_weight)
                    init_pos, rest_pos, params = build_wirebond_case()
                    wibo_solve_onnx_np(net, init_pos, rest_pos, params, num_steps=2)

                    self.model = net
                    self.model_loaded = True
                    self.solver_mode = "onnx"
                    self.runtime_engine = "onnx"
                    self.model_path = str(mp)
                    self.num_parameters = int(self.config.get("num_parameters", 85125))
                    return

                model_cfg = self.config.get("model", DEFAULT_MODEL_CONFIG["model"])
                net = WiBONet(**model_cfg).cpu()
                state = torch.load(mp, map_location="cpu", weights_only=True)
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                net.load_state_dict(state)
                net.eval()

                init_pos, rest_pos, params = build_wirebond_case()
                wibo_solve(net, init_pos, rest_pos, params, num_steps=2)

                self.model = net
                self.model_loaded = True
                self.solver_mode = "pytorch"
                self.runtime_engine = "pytorch"
                self.model_path = str(mp)
                self.num_parameters = int(sum(p.numel() for p in net.parameters()))
                return
            except Exception as exc:
                print(f"[WiBOnet] Failed to load {mp}: {exc}")

        self.model = None
        self.model_loaded = False
        self.solver_mode = "fallback"
        self.runtime_engine = "fallback"

    def solve(self, init_pos, rest_pos, params, num_steps: int = 10, cancel_check=None):
        max_halvings = int(self.config.get("solver", {}).get("max_line_search_halvings", 4))
        if self.model_loaded and self.model is not None:
            return wibo_solve(
                self.model,
                init_pos,
                rest_pos,
                params,
                num_steps=num_steps,
                max_halvings=max_halvings,
                cancel_check=cancel_check,
            )
        return fallback_solve(
            init_pos,
            rest_pos,
            params,
            num_steps=num_steps,
            max_halvings=max_halvings,
            cancel_check=cancel_check,
        )
