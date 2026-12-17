## Surface sampling and patch extraction for ingestion and queries.

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from . import chem
from .parse import Residue

## Bump the schema version when patch values change.
PATCH_SCHEMA_VERSION = "patch-v1"


@dataclass(frozen=True)
class SurfaceConfig:
    ## Solvent-accessible surface sampling (Shrake-Rupley style).
    method: str = "sas_shrake_rupley"
    ## Sample in the molecule's inertia frame to make features rotation-invariant
    ## (up to numerical tolerance).
    canonical_frame: bool = True
    probe_radius: float = 1.5
    sphere_points: int = 128      ## candidate points per atom before occlusion
    target_spacing: float = 1.0   ## subsample to ~1 point per A^2
    knn: int = 10                 ## degree of the surface graph used for geodesics
    max_surface_points: int = 80000


@dataclass(frozen=True)
class PatchConfig:
    geodesic_radius: float = 9.0      ## dMaSIF uses 9 A; MaSIF-site uses 12 A
    n_points: int = 128               ## fixed point budget per patch
    center_spacing: float = 3.0       ## min distance between patch centres
    curvature_scales: Tuple[float, ...] = (2.5, 5.0, 9.0)
    chem_radius: float = 5.0
    buriedness_radius: float = 8.0
    debye_length: float = 8.0         ## screened-Coulomb proxy, Angstrom
    quadric_radius: float = 5.0       ## neighbourhood for the shape-index fit
    max_patches: int = 2048


## Keep feature order in the Parquet metadata.
FEATURE_NAMES: Tuple[str, ...] = (
    "mean_curv_2.5", "mean_curv_5.0", "mean_curv_9.0",
    "shape_index", "gauss_curv",
    "dens_C", "dens_N", "dens_O", "dens_S",
    "dens_hbond_donor", "dens_hbond_acceptor",
    "hydropathy", "electrostatic_proxy", "buriedness",
)
N_FEATURES = len(FEATURE_NAMES)


@dataclass
class Atoms:
    xyz: np.ndarray          ## (N, 3) float64
    radius: np.ndarray       ## (N,)   float64, vdW
    res_index: np.ndarray    ## (N,)   int64, index into the residue list given
    element: np.ndarray      ## (N,)   '<U2'
    donor: np.ndarray        ## (N,)   bool
    acceptor: np.ndarray     ## (N,)   bool
    charge: np.ndarray       ## (N,)   float64, formal charge proxy
    hydropathy: np.ndarray   ## (N,)   float64, Kyte-Doolittle of the residue


def atom_arrays(residues: Sequence[Residue]) -> Atoms:
    xyz: List[Tuple[float, float, float]] = []
    radius: List[float] = []
    res_index: List[int] = []
    element: List[str] = []
    donor: List[bool] = []
    acceptor: List[bool] = []
    charge: List[float] = []
    hyd: List[float] = []

    for i, r in enumerate(residues):
        kd = chem.HYDROPATHY.get(r.resname, 0.0)
        for name, el, xyz_i in zip(r.atom_names, r.elements, r.coords):
            xyz.append(xyz_i)
            radius.append(chem.vdw_radius(el))
            res_index.append(i)
            element.append(el)
            donor.append(chem.is_donor(r.resname, name))
            acceptor.append(chem.is_acceptor(r.resname, name))
            charge.append(chem.FORMAL_CHARGES.get((r.resname, name), 0.0))
            hyd.append(kd)

    if not xyz:
        return Atoms(np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=np.int64),
                     np.zeros(0, dtype="<U2"), np.zeros(0, bool), np.zeros(0, bool),
                     np.zeros(0), np.zeros(0))
    return Atoms(
        np.asarray(xyz, dtype=np.float64),
        np.asarray(radius, dtype=np.float64),
        np.asarray(res_index, dtype=np.int64),
        np.asarray(element, dtype="<U2"),
        np.asarray(donor, dtype=bool),
        np.asarray(acceptor, dtype=bool),
        np.asarray(charge, dtype=np.float64),
        np.asarray(hyd, dtype=np.float64),
    )


@dataclass
class Surface:
    points: np.ndarray    ## (M, 3) world coordinates
    normals: np.ndarray   ## (M, 3) unit, outward
    owner: np.ndarray     ## (M,) int64, index of the atom that generated it
    ## Canonical coordinates make center selection reproducible under rotation.
    ## Equal to points when canonical_frame is disabled.
    canon: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def _fibonacci_sphere(n: int) -> np.ndarray:
    ## Deterministic near-uniform points on the unit sphere (golden spiral).
    k = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * k
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


def canonical_rotation(xyz: np.ndarray) -> np.ndarray:
    ## A rotation determined by the point set itself, not by the axes.
    c = xyz - xyz.mean(axis=0)
    cov = c.T @ c
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    v = v[:, order]
    for k in range(3):
        proj = c @ v[:, k]
        skew = float((proj ** 3).sum())
        if skew < 0:
            v[:, k] = -v[:, k]
    if np.linalg.det(v) < 0:          ## keep it a rotation, not a reflection
        v[:, 2] = -v[:, 2]
    return v


def sample_surface(atoms: Atoms, config: SurfaceConfig = SurfaceConfig()) -> Surface:
    ## Deterministic solvent-accessible surface point cloud with normals.
    if len(atoms.xyz) == 0:
        return Surface(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64),
                       np.zeros((0, 3)))

    if config.canonical_frame:
        Q = canonical_rotation(atoms.xyz)
        centre = atoms.xyz.mean(axis=0)
        local = Atoms(
            xyz=(atoms.xyz - centre) @ Q,
            radius=atoms.radius, res_index=atoms.res_index, element=atoms.element,
            donor=atoms.donor, acceptor=atoms.acceptor, charge=atoms.charge,
            hydropathy=atoms.hydropathy,
        )
        surf = sample_surface(local, replace(config, canonical_frame=False))
        return Surface(points=surf.points @ Q.T + centre,
                       normals=surf.normals @ Q.T,
                       owner=surf.owner,
                       canon=surf.points)

    ext = atoms.radius + config.probe_radius
    unit = _fibonacci_sphere(config.sphere_points)
    tree = cKDTree(atoms.xyz)
    max_ext = float(ext.max())

    pts: List[np.ndarray] = []
    nrm: List[np.ndarray] = []
    own: List[np.ndarray] = []

    for i in range(len(atoms.xyz)):
        cand = atoms.xyz[i] + unit * ext[i]
        ## Only overlapping extended spheres can occlude each other.
        nbrs = tree.query_ball_point(atoms.xyz[i], ext[i] + max_ext)
        nbrs = [j for j in nbrs if j != i]
        keep = np.ones(len(cand), dtype=bool)
        if nbrs:
            nb_xyz = atoms.xyz[nbrs]
            nb_ext = ext[nbrs]
            d2 = ((cand[:, None, :] - nb_xyz[None, :, :]) ** 2).sum(axis=2)
            keep = ~(d2 < (nb_ext ** 2)[None, :]).any(axis=1)
        if not keep.any():
            continue
        pts.append(cand[keep])
        nrm.append(unit[keep])
        own.append(np.full(int(keep.sum()), i, dtype=np.int64))

    if not pts:
        return Surface(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=np.int64),
                       np.zeros((0, 3)))

    points = np.concatenate(pts, axis=0)
    normals = np.concatenate(nrm, axis=0)
    owner = np.concatenate(own, axis=0)

    points, normals, owner = _voxel_subsample(points, normals, owner,
                                              config.target_spacing)
    if len(points) > config.max_surface_points:
        step = int(np.ceil(len(points) / config.max_surface_points))
        points, normals, owner = points[::step], normals[::step], owner[::step]
    return Surface(points, normals, owner, canon=points)


def _voxel_subsample(points: np.ndarray, normals: np.ndarray, owner: np.ndarray,
                     spacing: float):
    ## One point per voxel: the one closest to the voxel centre. Deterministic.
    if spacing <= 0 or len(points) == 0:
        return points, normals, owner
    origin = points.min(axis=0)
    cell = np.floor((points - origin) / spacing).astype(np.int64)
    centre = origin + (cell + 0.5) * spacing
    d2 = ((points - centre) ** 2).sum(axis=1)
    ## Break voxel ties by distance to the voxel center, then index.
    key = (cell[:, 0].astype(np.int64) * 1_000_003 ** 2
           + cell[:, 1].astype(np.int64) * 1_000_003
           + cell[:, 2].astype(np.int64))
    order = np.lexsort((np.arange(len(points)), d2, key))
    key_sorted = key[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = key_sorted[1:] != key_sorted[:-1]
    sel = np.sort(order[first])
    return points[sel], normals[sel], owner[sel]


def surface_graph(points: np.ndarray, knn: int) -> csr_matrix:
    ## Symmetric kNN graph with Euclidean edge weights.
    n = len(points)
    if n == 0:
        return csr_matrix((0, 0))
    k = min(knn + 1, n)
    tree = cKDTree(points)
    dist, idx = tree.query(points, k=k)
    rows = np.repeat(np.arange(n), k - 1)
    cols = idx[:, 1:].ravel()
    vals = dist[:, 1:].ravel()
    g = csr_matrix((vals, (rows, cols)), shape=(n, n))
    return g.maximum(g.T)


def point_features(surface: Surface, atoms: Atoms,
                   config: PatchConfig = PatchConfig(),
                   active: Optional[np.ndarray] = None) -> np.ndarray:
    ## Compute the (M, N_FEATURES) array in FEATURE_NAMES order.
    m = len(surface.points)
    out = np.zeros((m, N_FEATURES), dtype=np.float32)
    if m == 0:
        return out
    act = np.ones(m, dtype=bool) if active is None else np.asarray(active, dtype=bool)
    act_idx = np.nonzero(act)[0]
    if act_idx.size == 0:
        return out

    p, nrm = surface.points, surface.normals
    ptree = cKDTree(p)
    atree = cKDTree(atoms.xyz)

    ## Multi-scale mean curvature
    ## H(i) ~= -(1/|N|) sum_j 2 * (p_j - p_i) . n_i / |p_j - p_i|^2
    ## Sign convention: convex (a bump sticking out) is POSITIVE.
    for col, scale in enumerate(config.curvature_scales[:3]):
        nbrs = ptree.query_ball_point(p[act_idx], scale)
        for row, i in enumerate(act_idx):
            lst = nbrs[row]
            if len(lst) < 2:
                continue
            j = np.asarray([x for x in lst if x != i], dtype=np.int64)
            if j.size == 0:
                continue
            d = p[j] - p[i]
            d2 = (d * d).sum(axis=1)
            good = d2 > 1e-8
            if not good.any():
                continue
            out[i, col] = -2.0 * np.mean((d[good] @ nrm[i]) / d2[good])

    ## Shape index and Gaussian curvature from a quadric fit
    si, kg = _quadric_curvatures(p, nrm, ptree, config.quadric_radius, act_idx)
    out[:, 3] = si
    out[:, 4] = kg

    el = atoms.element
    is_c, is_n, is_o = (el == "C"), (el == "N"), (el == "O")
    is_s = (el == "S") | (el == "SE")

    nbrs = atree.query_ball_point(p[act_idx], config.chem_radius)
    lam = config.debye_length
    for row, i in enumerate(act_idx):
        lst = nbrs[row]
        if not lst:
            continue
        j = np.asarray(lst, dtype=np.int64)
        d = np.linalg.norm(atoms.xyz[j] - p[i], axis=1)
        d = np.maximum(d, 0.5)
        w = np.exp(-d / 2.0)          ## soft, monotone distance weight
        wsum = w.sum()
        out[i, 5] = w[is_c[j]].sum()
        out[i, 6] = w[is_n[j]].sum()
        out[i, 7] = w[is_o[j]].sum()
        out[i, 8] = w[is_s[j]].sum()
        out[i, 9] = w[atoms.donor[j]].sum()
        out[i, 10] = w[atoms.acceptor[j]].sum()
        out[i, 11] = float((w * atoms.hydropathy[j]).sum() / wsum) / 4.5
        q = atoms.charge[j]
        nz = q != 0.0
        if nz.any():
            out[i, 12] = float((q[nz] * np.exp(-d[nz] / lam) / d[nz]).sum())

    bur = atree.query_ball_point(p[act_idx], config.buriedness_radius,
                                 return_length=True)
    out[act_idx, 13] = bur.astype(np.float32) / 50.0
    return out


def _quadric_curvatures(p: np.ndarray, nrm: np.ndarray, ptree: cKDTree,
                        radius: float, act_idx: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray]:
    m = len(p)
    si = np.zeros(m, dtype=np.float32)
    kg = np.zeros(m, dtype=np.float32)
    nbrs = ptree.query_ball_point(p[act_idx], radius)
    for row, i in enumerate(act_idx):
        lst = nbrs[row]
        j = np.asarray([x for x in lst if x != i], dtype=np.int64)
        if j.size < 6:
            continue
        n_i = nrm[i]
        e1, e2 = _tangent_basis(n_i)
        d = p[j] - p[i]
        x = d @ e1
        y = d @ e2
        z = d @ n_i
        A = np.stack([0.5 * x * x, x * y, 0.5 * y * y], axis=1)
        try:
            coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        except np.linalg.LinAlgError:
            continue
        a, b, c = coef
        shape = np.array([[a, b], [b, c]], dtype=np.float64)
        k1, k2 = np.linalg.eigvalsh(shape)[::-1]   ## k1 >= k2
        ## Flip the sign because convex neighbors have negative local z.
        k1, k2 = -k1, -k2
        kg[i] = float(k1 * k2)
        denom = k1 - k2
        if abs(denom) > 1e-9:
            si[i] = float((2.0 / np.pi) * np.arctan((k1 + k2) / denom))
    return si, kg


def _tangent_basis(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ## Deterministic orthonormal tangent basis for a unit normal.
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= max(np.linalg.norm(e1), 1e-12)
    e2 = np.cross(n, e1)
    return e1, e2


@dataclass
class Patch:
    patch_id: str
    source_id: str
    source_kind: str
    chain_id: str
    side: str                 ## "binder" | "target"
    fragment_id: Optional[str]
    center_point_index: int
    center_residue_seq: int
    center_residue_icode: str
    center_residue_name: str
    center_xyz: Tuple[float, float, float]
    center_normal: Tuple[float, float, float]
    n_points: int
    point_xyz: np.ndarray       ## (n_points, 3) in the patch local frame
    point_normal: np.ndarray    ## (n_points, 3) in the patch local frame
    point_feat: np.ndarray      ## (n_points, N_FEATURES)
    point_geo: np.ndarray       ## (n_points,) geodesic distance from the centre
    point_mask: np.ndarray      ## (n_points,) bool; False = padding
    is_interface: bool
    frame: np.ndarray           ## (3, 3) rows = local x, y, z in world coords
    schema_version: str = PATCH_SCHEMA_VERSION


def choose_centers(surface: Surface, config: PatchConfig,
                   allowed: Optional[np.ndarray] = None) -> np.ndarray:
    ## Greedy, deterministic centre selection with a minimum spacing.
    m = len(surface.points)
    if m == 0:
        return np.zeros(0, dtype=np.int64)
    idx = np.arange(m) if allowed is None else np.nonzero(allowed)[0]
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    ## Sort in the canonical frame for rotation-independent center selection.
    key = surface.canon if len(surface.canon) == m else surface.points
    order = idx[np.lexsort((key[idx, 2], key[idx, 1], key[idx, 0]))]
    chosen: List[int] = []
    chosen_xyz: List[np.ndarray] = []
    spacing2 = config.center_spacing ** 2
    for i in order:
        pi = surface.points[i]
        ok = True
        for q in chosen_xyz:
            if float(((pi - q) ** 2).sum()) < spacing2:
                ok = False
                break
        if ok:
            chosen.append(int(i))
            chosen_xyz.append(pi)
            if len(chosen) >= config.max_patches:
                break
    return np.asarray(chosen, dtype=np.int64)


def patch_frame(surface: Surface, members: np.ndarray, center: int) -> np.ndarray:
    ## Local frame: z = centre normal, x from the patch's in-plane spread.
    z = surface.normals[center] / max(np.linalg.norm(surface.normals[center]), 1e-12)
    e1, e2 = _tangent_basis(z)
    d = surface.points[members] - surface.points[center]
    u = d @ e1
    v = d @ e2
    cov = np.array([[float((u * u).sum()), float((u * v).sum())],
                    [float((u * v).sum()), float((v * v).sum())]])
    w, vec = np.linalg.eigh(cov)
    principal = vec[:, int(np.argmax(w))]
    x = principal[0] * e1 + principal[1] * e2
    x /= max(np.linalg.norm(x), 1e-12)
    proj = d @ x
    skew = float((proj ** 3).sum())
    if skew < 0:
        x = -x
    elif skew == 0.0 and proj.size and float(proj[np.argmax(np.abs(proj))]) < 0:
        x = -x
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=0)


def extract_patches(residues: Sequence[Residue],
                    source_id: str,
                    chain_id: str,
                    side: str = "target",
                    fragment_id: Optional[str] = None,
                    source_kind: str = "pdb",
                    surface_config: SurfaceConfig = SurfaceConfig(),
                    patch_config: PatchConfig = PatchConfig(),
                    interface_residue_indices: Sequence[int] = (),
                    centers_on_interface_only: bool = False,
                    precomputed: Optional[Tuple[Atoms, Surface, csr_matrix]] = None,
                    centers: Optional[np.ndarray] = None,
                    ) -> List[Patch]:
    if precomputed is None:
        atoms, surface, graph = build_surface_once(residues, surface_config)
    else:
        atoms, surface, graph = precomputed

    m = len(surface.points)
    if m == 0:
        return []

    iface = set(int(i) for i in interface_residue_indices)
    point_res = atoms.res_index[surface.owner] if len(atoms.res_index) else np.zeros(m, np.int64)
    on_iface = np.isin(point_res, list(iface)) if iface else np.zeros(m, dtype=bool)

    if centers is None:
        allowed = on_iface if (centers_on_interface_only and on_iface.any()) else None
        centers = choose_centers(surface, patch_config, allowed)
    else:
        ## Use caller-supplied centers for uploaded proteins.
        ## The rest of patch extraction is shared with the library.
        centers = np.asarray(centers, dtype=np.int64)
        if centers.size and (centers.min() < 0 or centers.max() >= m):
            raise ValueError(f"centre index out of range for {m} surface points")
    if centers.size == 0:
        return []

    ## Run Dijkstra once for all centers with the patch radius as the limit.
    geo = dijkstra(graph, directed=False, indices=centers,
                   limit=patch_config.geodesic_radius)

    ## Compute features only for points included in a patch.
    active = np.isfinite(geo).any(axis=0)
    feats = point_features(surface, atoms, patch_config, active=active)

    patches: List[Patch] = []
    k = patch_config.n_points
    for row, center in enumerate(centers):
        dist = geo[row]
        members = np.nonzero(np.isfinite(dist))[0]
        if members.size < 8:
            continue
        ## Keep the k nearest points by geodesic distance.
        order = members[np.lexsort((members, dist[members]))]
        sel = order[:k]
        n_sel = len(sel)

        frame = patch_frame(surface, sel, int(center))
        rel = surface.points[sel] - surface.points[center]

        pxyz = np.zeros((k, 3), dtype=np.float32)
        pnrm = np.zeros((k, 3), dtype=np.float32)
        pfeat = np.zeros((k, N_FEATURES), dtype=np.float32)
        pgeo = np.zeros(k, dtype=np.float32)
        pmask = np.zeros(k, dtype=bool)

        pxyz[:n_sel] = (rel @ frame.T).astype(np.float32)
        pnrm[:n_sel] = (surface.normals[sel] @ frame.T).astype(np.float32)
        pfeat[:n_sel] = feats[sel]
        pgeo[:n_sel] = dist[sel].astype(np.float32)
        pmask[:n_sel] = True

        cres_i = int(point_res[center]) if len(residues) else 0
        cres = residues[cres_i] if 0 <= cres_i < len(residues) else None

        ## For merged chains, label each patch by its center residue's chain.
        own_chain = cres.chain_id if cres is not None else chain_id
        ## Key patch IDs on center position so reordered ATOM records preserve IDs.
        cx, cy, cz = surface.points[center]
        pos_key = f"{cx:.2f}_{cy:.2f}_{cz:.2f}"
        ## Include the fragment in binder IDs to distinguish overlapping windows.
        ## Target patches have no fragment and retain the previous ID format.
        frag_key = f"_{fragment_id}" if fragment_id else ""
        patches.append(Patch(
            patch_id=(f"{source_id}_{own_chain}_{side}{frag_key}_{pos_key}"
                      f"_{PATCH_SCHEMA_VERSION}"),
            source_id=source_id,
            source_kind=source_kind,
            chain_id=own_chain,
            side=side,
            fragment_id=fragment_id,
            center_point_index=int(center),
            center_residue_seq=cres.resseq if cres else -1,
            center_residue_icode=cres.icode if cres else " ",
            center_residue_name=cres.resname if cres else "UNK",
            center_xyz=tuple(float(v) for v in surface.points[center]),
            center_normal=tuple(float(v) for v in surface.normals[center]),
            n_points=n_sel,
            point_xyz=pxyz, point_normal=pnrm, point_feat=pfeat,
            point_geo=pgeo, point_mask=pmask,
            is_interface=bool(on_iface[center]),
            frame=frame,
        ))
    return patches


def build_surface_once(residues: Sequence[Residue],
                       surface_config: SurfaceConfig = SurfaceConfig()):
    ## Build (atoms, surface, graph) for reuse across several patch calls.
    atoms = atom_arrays(residues)
    surface = sample_surface(atoms, surface_config)
    graph = surface_graph(surface.points, surface_config.knn)
    return atoms, surface, graph
