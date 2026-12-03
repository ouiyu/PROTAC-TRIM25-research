"""Evaluate generated TRIM-domain folds, Zn coordination, and dimer geometry."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import mdtraj as md
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "outputs" / "trim25_benchmark_20261128"
SPECS = {
    "ring_apo": ("5EYA", ["C"], 0),
    "ring_zn": ("5EYA", ["C"], 2),
    "pml_b1_zn": ("2MVW", ["A"], 2),
    "trim28_b2_zn": ("2YVR", ["A"], 2),
    "ring_dimer_apo": ("5EYA", ["C", "B"], 0),
    "ring_dimer_zn": ("5EYA", ["C", "B"], 4),
    "ring_e2ub_zn": ("5EYA", ["C", "B", "A", "D", "E", "F"], 4),
    "coil_dimer": ("4CFG", ["A", "B"], 0),
    "multidomain_dimer": ("6FLN", ["A", "B"], 0),
}
OFFSETS = {"coil_dimer": 193}
PROPAGATED = {f"{name}_prop100ns": spec for name, spec in SPECS.items()
              if name != "multidomain_dimer"}


def read_reference(pdb):
    d = MMCIF2Dict(str(ROOT / "raw" / f"{pdb}.cif"))
    col = {k.replace("_atom_site.", ""): v for k, v in d.items() if k.startswith("_atom_site.")}
    atoms = {}
    zn = []
    for i, chain in enumerate(col["label_asym_id"]):
        if col["pdbx_PDB_model_num"][i] != "1":
            continue
        alt = col.get("label_alt_id", ["."] * len(col["label_asym_id"]))[i]
        if alt not in (".", "?", "A"):
            continue
        xyz = np.array([float(col[k][i]) for k in ("Cartn_x", "Cartn_y", "Cartn_z")])
        if col["label_comp_id"][i] == "ZN":
            zn.append((chain, col["auth_asym_id"][i], xyz))
        elif col["group_PDB"][i] == "ATOM" and col["label_seq_id"][i] not in (".", "?"):
            key = (chain, int(col["label_seq_id"][i]), col["label_atom_id"][i])
            atoms.setdefault(key, xyz)
    return atoms, zn


def read_nmr_ca_models(pdb, chain):
    d = MMCIF2Dict(str(ROOT / "raw" / f"{pdb}.cif"))
    c = {k.replace("_atom_site.", ""): v for k, v in d.items() if k.startswith("_atom_site.")}
    models = {}
    for i, ch in enumerate(c["label_asym_id"]):
        if ch == chain and c["label_atom_id"][i] == "CA":
            xyz = np.array([float(c[k][i]) for k in ("Cartn_x", "Cartn_y", "Cartn_z")])
            models.setdefault(int(c["pdbx_PDB_model_num"][i]), {})[int(c["label_seq_id"][i])] = xyz
    return models


def align_rmsd(x, y):
    if len(x) < 3:
        return float("nan")
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, _, vt = np.linalg.svd(xc.T @ yc)
    s = np.diag([1., 1., np.linalg.det(u @ vt)])
    xfit = xc @ u @ s @ vt
    return float(np.sqrt(np.mean(np.sum((xfit - yc) ** 2, axis=1))))


def ref_coordination(ref_atoms, ref_zn, chain):
    candidates = [(seq, atom, xyz) for (c, seq, atom), xyz in ref_atoms.items()
                  if c == chain and atom in ("SG", "ND1", "NE2")]
    result = []
    for _, auth, z in ref_zn:
        lig = [(seq, atom, float(np.linalg.norm(xyz-z))) for seq, atom, xyz in candidates
               if np.linalg.norm(xyz-z) < 2.8]
        if len(lig) >= 3:
            result.append({"auth_chain": auth, "coordination": lig})
    return result


def pred_atom_maps(traj, frame, nproteins):
    maps, zinc = [], []
    for ci, chain in enumerate(traj.topology.chains):
        residues = list(chain.residues)
        if ci < nproteins:
            m = {}
            for ri, res in enumerate(residues, 1):
                for atom in res.atoms:
                    m[(ri, atom.name)] = traj.xyz[frame, atom.index] * 10
            maps.append(m)
        else:
            for atom in chain.atoms:
                if atom.element.symbol.upper() == "ZN":
                    zinc.append(traj.xyz[frame, atom.index] * 10)
    return maps, zinc


def zn_metrics(ref_atoms, ref_zn, ref_chains, pred_maps, pred_zn, offset):
    groups = []
    for ci, chain in enumerate(ref_chains[:len(pred_maps)]):
        for group in ref_coordination(ref_atoms, ref_zn, chain):
            ligands = [(ci, seq-offset, atom, dist) for seq, atom, dist in group["coordination"]]
            if len(ligands) >= 3:
                groups.append(ligands)
    if not groups or not pred_zn:
        return {"expected_zn": len(groups), "measured_bonds": 0}
    cost = np.full((len(groups), len(pred_zn)), 1e6)
    for gi, group in enumerate(groups):
        points = [pred_maps[ci].get((seq, atom)) for ci, seq, atom, _ in group]
        points = [p for p in points if p is not None]
        if points:
            for zi, z in enumerate(pred_zn):
                cost[gi, zi] = np.mean([np.linalg.norm(p-z) for p in points])
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(cost)
    distances, ref_dist = [], []
    for gi, zi in zip(rows, cols):
        for ci, seq, atom, d0 in groups[gi]:
            p = pred_maps[ci].get((seq, atom))
            if p is not None:
                distances.append((atom, float(np.linalg.norm(p-pred_zn[zi]))))
                ref_dist.append(d0)
    strict = sum(2.2 <= d <= 2.5 for _, d in distances)
    typed = sum((2.2 <= d <= 2.5 if a == "SG" else 1.9 <= d <= 2.3)
                for a, d in distances)
    ref_window = sum(abs(d-d0) <= 0.3 for (_, d), d0 in zip(distances, ref_dist))
    return {"expected_zn": len(groups), "measured_bonds": len(distances),
            "zn_bond_median_A": float(np.median([x[1] for x in distances])) if distances else None,
            "zn_strict_2p2_2p5_fraction": strict/len(distances) if distances else None,
            "zn_type_aware_fraction": typed/len(distances) if distances else None,
            "zn_within_0p3A_of_reference_fraction": ref_window/len(distances) if distances else None,
            "reference_bond_median_A": float(np.median(ref_dist)) if ref_dist else None,
            "reference_strict_2p2_2p5_fraction":
                sum(2.2 <= d <= 2.5 for d in ref_dist)/len(ref_dist) if ref_dist else None}


def ca_rmsd(pred_maps, ref_atoms, ref_chains, offset):
    xs, ys = [], []
    for ci, chain in enumerate(ref_chains[:len(pred_maps)]):
        for (c, seq, atom), xyz in ref_atoms.items():
            if c == chain and atom == "CA":
                p = pred_maps[ci].get((seq-offset, "CA"))
                if p is not None:
                    xs.append(p); ys.append(xyz)
    return len(xs), align_rmsd(np.array(xs), np.array(ys))


def subset_ca_rmsd(pred_maps, ref_atoms, ref_chains, lo, hi):
    xs, ys = [], []
    for ci, chain in enumerate(ref_chains):
        for seq in range(lo, hi + 1):
            p = pred_maps[ci].get((seq, "CA"))
            q = ref_atoms.get((chain, seq, "CA"))
            if p is not None and q is not None:
                xs.append(p); ys.append(q)
    return align_rmsd(np.array(xs), np.array(ys))


def multidomain_metrics(pred_maps, ref_atoms, reference_chains=("A", "B")):
    options = []
    for ref_chains in (reference_chains, reference_chains[::-1]):
        parts = {}
        for domain, lo, hi in (("coil", 1, 175), ("pry", 251, 445), ("all", 1, 445)):
            xs, ys = [], []
            for ci, ref_chain in enumerate(ref_chains):
                for seq in range(lo, hi + 1):
                    p = pred_maps[ci].get((seq, "CA"))
                    q = ref_atoms.get((ref_chain, seq, "CA"))
                    if p is not None and q is not None:
                        xs.append(p); ys.append(q)
            parts[domain] = (np.array(xs), np.array(ys))
        px, qx = parts["coil"]
        u, _, vt = np.linalg.svd((px-px.mean(0)).T @ (qx-qx.mean(0)))
        mat = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
        pry_x, pry_y = parts["pry"]
        transformed_pry = (pry_x-px.mean(0)) @ mat + qx.mean(0)
        options.append({
            "chain_mapping": list(ref_chains),
            "ca_rmsd_A": align_rmsd(*parts["all"]),
            "coil_ca_rmsd_A": align_rmsd(px, qx),
            "pry_ca_rmsd_A": align_rmsd(pry_x, pry_y),
            "pry_individual_ca_rmsd_median_A": float(np.median([
                subset_ca_rmsd([pred_maps[ci]], ref_atoms, [ref_chain], 251, 445)
                for ci, ref_chain in enumerate(ref_chains)])),
            "pry_rmsd_after_coil_fit_A": float(np.sqrt(np.mean(np.sum((transformed_pry-pry_y)**2, axis=1)))),
        })
    return min(options, key=lambda x: x["ca_rmsd_A"])


def chain_direction(m):
    ca = [xyz for (ri, atom), xyz in sorted(m.items()) if atom == "CA"]
    if len(ca) < 30:
        return None
    v = np.mean(ca[-15:], 0) - np.mean(ca[:15], 0)
    return v / np.linalg.norm(v)


def interchain_contacts(a, b):
    aa = np.array([xyz for (ri, atom), xyz in a.items() if atom not in ("N", "CA", "C", "O") and not atom.startswith("H")])
    bb = np.array([xyz for (ri, atom), xyz in b.items() if atom not in ("N", "CA", "C", "O") and not atom.startswith("H")])
    if not len(aa) or not len(bb):
        return 0
    return int(np.sum(cdist(aa, bb) < 5.0))


def main():
    results = {}
    for name, (pdb, chains, nzn) in {**SPECS, **PROPAGATED}.items():
        base_name = name.removesuffix("_prop100ns")
        out = OUT / name
        if not (out / "samples.xtc").exists():
            results[name] = {"status": "not_generated"}
            continue
        traj = md.load(str(out / "samples.xtc"), top=str(out / "topology.cif"))
        source_traj = None
        if name.endswith("_prop100ns"):
            source_dir = OUT / base_name
            source_traj = md.load(str(source_dir / "samples.xtc"),
                                  top=str(source_dir / "topology.cif"))
            if source_traj.n_frames != traj.n_frames:
                raise ValueError(f"Propagation frame count mismatch for {name}")
        ref_atoms, ref_zn = read_reference(pdb)
        ref_assembly2 = read_reference("6FLN-assembly2")[0] if base_name == "multidomain_dimer" else None
        nmr_models = read_nmr_ca_models(pdb, chains[0]) if base_name == "pml_b1_zn" else None
        offset = OFFSETS.get(base_name, 0)
        frames = []
        for fi in range(traj.n_frames):
            maps, zinc = pred_atom_maps(traj, fi, len(chains))
            nca, rmsd = ca_rmsd(maps, ref_atoms, chains, offset)
            row = {"frame": fi, "aligned_ca_count": nca, "ca_rmsd_A": rmsd}
            if base_name.startswith("ring_"):
                ring_chains = chains[:2] if "dimer" in base_name or "e2ub" in base_name else chains[:1]
                row["ring_core_ca_rmsd_A"] = subset_ca_rmsd(
                    maps, ref_atoms, ring_chains, 9, 84)
            if source_traj is not None:
                start_maps, _ = pred_atom_maps(source_traj, fi, len(chains))
                pairs = [(p, start_maps[ci][key]) for ci, m in enumerate(maps)
                         for key, p in m.items() if key[1] == "CA" and key in start_maps[ci]]
                row["paired_ca_rmsd_A"] = align_rmsd(
                    np.array([p for p, _ in pairs]), np.array([q for _, q in pairs]))
            if base_name == "multidomain_dimer":
                assembly1 = multidomain_metrics(maps, ref_atoms)
                assembly2 = multidomain_metrics(maps, ref_assembly2, ("C", "C-2"))
                row["assembly1_ca_rmsd_A"] = assembly1["ca_rmsd_A"]
                row["assembly2_ca_rmsd_A"] = assembly2["ca_rmsd_A"]
                row["assembly1_pry_after_coil_fit_A"] = assembly1["pry_rmsd_after_coil_fit_A"]
                row["assembly2_pry_after_coil_fit_A"] = assembly2["pry_rmsd_after_coil_fit_A"]
                best_assembly = min((("1", assembly1), ("2", assembly2)), key=lambda x: x[1]["ca_rmsd_A"])
                row.update(best_assembly[1])
                row["reference_assembly"] = best_assembly[0]
            if nmr_models:
                model_scores = []
                for ref_model in nmr_models.values():
                    ids = sorted(i for i in ref_model if (i, "CA") in maps[0])
                    model_scores.append(align_rmsd(
                        np.array([maps[0][(i, "CA")] for i in ids]),
                        np.array([ref_model[i] for i in ids])))
                row["ca_rmsd_nmr_best_A"] = min(model_scores)
            if nzn:
                row.update(zn_metrics(ref_atoms, ref_zn, chains, maps, zinc, offset))
            if len(chains) >= 2:
                row["interchain_heavy_contacts_lt5A"] = interchain_contacts(maps[0], maps[1])
                d0, d1 = chain_direction(maps[0]), chain_direction(maps[1])
                if d0 is not None and d1 is not None:
                    row["n_to_c_direction_dot"] = float(d0 @ d1)
            frames.append(row)
        physicality = json.loads((out / "physicality.json").read_text()) if (out / "physicality.json").exists() else None
        results[name] = {"status": "generated", "n_frames": len(frames),
                         "physicality": physicality, "frames": frames}
        print(name, len(frames), "CA RMSD median", np.median([x["ca_rmsd_A"] for x in frames]))
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
