#!/usr/bin/env python3
"""Rigidly place generated ligands into experimental reference pockets."""

import argparse
import json
from pathlib import Path

import mdtraj as md
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from rdkit import Chem
from scipy.spatial.transform import Rotation
from bioemu2.structure.templates import _assign_mol_atom_names


CONFIG = {
    "BRD4_VHL1": ("3MXF", "far"),
    "WDR5_JQ1": ("4QL1", "far"),
    "BRD4_minusJQ1": ("3MXF", "matched"),
    "VHL_MS67N": ("7JTP", "vhl_core"),
    "VHL_MS67": ("7JTP", "vhl_core"),
}
REF_INFO = {
    "3MXF": ("T1_preparation/references/3MXF_clean_reference.cif", "A", "B", "JQ1"),
    "4QL1": ("binary_positive_20261128/raw/4QL1.cif", "A", "C", "35Q"),
    "7JTP": ("negative_controls_20261128/raw/7JTP.cif", "C", "F", "X6M"),
}


def read_atoms(path):
    d = MMCIF2Dict(str(path))
    keys = ("label_asym_id", "label_seq_id", "label_atom_id", "label_comp_id", "type_symbol",
            "label_alt_id", "Cartn_x", "Cartn_y", "Cartn_z")
    out = {k: d["_atom_site." + k] for k in keys}
    out["xyz"] = np.array([[float(out["Cartn_" + a][i]) for a in "xyz"]
                           for i in range(len(out["label_atom_id"]))])
    return out


def select(data, chain, heavy=True):
    return [i for i, c in enumerate(data["label_asym_id"])
            if c == chain and (not heavy or data["type_symbol"][i].upper() not in ("H", "D"))
            and data["label_alt_id"][i] in (".", "?", "A")]


def ca_map(data, chain):
    return {int(data["label_seq_id"][i]): i for i in select(data, chain)
            if data["label_atom_id"][i] == "CA"}


def fit(moving, target):
    cm, ct = moving.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((moving - cm).T @ (target - ct))
    fix = np.diag([1., 1., np.linalg.det(u @ vt)])
    rot = u @ fix @ vt
    return rot, ct - cm @ rot


def reference_transform(ref, pred, ref_pchain, ref_lchain, frame_xyz):
    rp, rl = select(ref, ref_pchain), select(ref, ref_lchain)
    near = np.sqrt(np.min(np.sum((ref["xyz"][rp, None, :] - ref["xyz"][None, rl, :]) ** 2,
                                 axis=2), axis=1)) <= 8.0
    pocket = {int(ref["label_seq_id"][i]) for i, hit in zip(rp, near) if hit}
    rc, pc = ca_map(ref, ref_pchain), ca_map(pred, "A")
    common = sorted(pocket & rc.keys() & pc.keys())
    if len(common) < 3:
        raise ValueError("Too few shared pocket CA atoms")
    rot, tr = fit(ref["xyz"][[rc[i] for i in common]], frame_xyz[[pc[i] for i in common]])
    return ref["xyz"] @ rot + tr, len(common)


def ccd_graph(ccd_path):
    d = MMCIF2Dict(str(ccd_path))
    names, elements = d["_chem_comp_atom.atom_id"], d["_chem_comp_atom.type_symbol"]
    charges = d["_chem_comp_atom.charge"]
    rw = Chem.RWMol()
    index = {}
    kept_names = []
    for name, element, charge in zip(names, elements, charges):
        if element.upper() in ("H", "D"):
            continue
        atom = Chem.Atom(element.capitalize())
        atom.SetFormalCharge(int(charge))
        index[name] = rw.AddAtom(atom)
        kept_names.append(name)
    types = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE,
             "TRIP": Chem.BondType.TRIPLE}
    for a, b, kind in zip(d["_chem_comp_bond.atom_id_1"], d["_chem_comp_bond.atom_id_2"],
                          d["_chem_comp_bond.value_order"]):
        if a in index and b in index:
            rw.AddBond(index[a], index[b], types[kind])
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol, kept_names


def smiles_to_ccd_names(smiles, ccd_path):
    mol = Chem.MolFromSmiles(smiles)
    named = Chem.AddHs(mol)
    _assign_mol_atom_names(named)
    generated_names = [named.GetAtomWithIdx(i).GetProp("name") for i in range(mol.GetNumAtoms())]
    ccd, ccd_names = ccd_graph(ccd_path)
    match = ccd.GetSubstructMatch(mol, useChirality=False)
    if len(match) != mol.GetNumAtoms():
        raise ValueError("SMILES and CCD chemical graphs do not match")
    return {generated_names[i]: ccd_names[j] for i, j in enumerate(match)}


def clash_metrics(ligand, protein):
    min_d = np.sqrt(np.min(np.sum((ligand[:, None, :] - protein[None, :, :]) ** 2,
                                   axis=2), axis=1))
    return float(np.sum(np.maximum(3.0 - min_d, 0.0) ** 2)), int(np.sum(min_d < 2.0)), float(min_d.min())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=CONFIG)
    parser.add_argument("--root", type=Path, default=Path("/root/bioemu2"))
    args = parser.parse_args()
    root, target = args.root, args.target
    ref_id, mode = CONFIG[target]
    ref_file, ref_pchain, ref_lchain, ref_code = REF_INFO[ref_id]
    reference = read_atoms(root / ref_file)
    src = root / "outputs/negative_controls_20261128" / f"{target}_generated"
    dst = root / "outputs/negative_controls_20261128" / f"{target}_preplaced"
    dst.mkdir(parents=True, exist_ok=False)
    pred = read_atoms(src / "topology.cif")
    traj = md.load_xtc(str(src / "samples.xtc"), top=str(src / "topology.cif"))
    if traj.n_atoms != len(pred["xyz"]):
        raise ValueError("Generated topology/trajectory atom count mismatch")
    lig_idx = select(pred, "B")
    protein_idx = select(pred, "A")
    ref_lig_idx = select(reference, ref_lchain)
    ref_protein_idx = select(reference, ref_pchain)
    ref_lig_by_name = {reference["label_atom_id"][i]: i for i in ref_lig_idx}
    pred_lig_by_name = {pred["label_atom_id"][i]: i for i in lig_idx}
    if len(pred_lig_by_name) != len(lig_idx):
        raise ValueError("Duplicate generated ligand atom names")
    map_to_ref = None
    if mode != "far":
        if target == "VHL_MS67":
            map_to_ref = {name: name for name in pred_lig_by_name}
        else:
            import yaml
            system = yaml.safe_load((root / "negative_controls_20261128/systems" / f"{target}.yaml").read_text())
            smiles = system["entities"][1]["smiles"]
            map_to_ref = smiles_to_ccd_names(smiles, root / "negative_controls_20261128/raw" / f"{ref_code}_ccd.cif")
        if set(map_to_ref.values()) != set(ref_lig_by_name):
            raise ValueError("Ligand atom graph mapping is incomplete")
    if mode == "vhl_core":
        ref_min_d = np.sqrt(np.min(np.sum((reference["xyz"][ref_lig_idx, None, :] -
                                          reference["xyz"][None, ref_protein_idx, :]) ** 2,
                                         axis=2), axis=1))
        core_names = {reference["label_atom_id"][i] for i, d in zip(ref_lig_idx, ref_min_d)
                      if d <= 5.0}
        if len(core_names) < 8:
            raise ValueError("VHL ligand core too small")
    frames = []
    diagnostics = []
    for f in range(traj.n_frames):
        xyz = np.asarray(traj.xyz[f], dtype=float) * 10.0
        ref_xyz, ca_count = reference_transform(reference, pred, ref_pchain, ref_lchain, xyz)
        moving = xyz[lig_idx]
        if mode == "far":
            center = ref_xyz[ref_lig_idx].mean(0)
            nearby = xyz[protein_idx]
            nearby = nearby[np.linalg.norm(nearby - center, axis=1) < 20.0]
            centered = moving - moving.mean(0)
            rng = np.random.default_rng(20261128 + f)
            rotations = [np.eye(3)] + [Rotation.random(random_state=rng).as_matrix() for _ in range(63)]
            candidates = [centered @ rot + center for rot in rotations]
            scores = [clash_metrics(c, nearby)[0] for c in candidates]
            best = int(np.argmin(scores))
            new_ligand = candidates[best]
            fit_rmsd = None
            rotation_index = best
        else:
            pairs = [(pred_lig_by_name[pn], ref_lig_by_name[rn]) for pn, rn in map_to_ref.items()
                     if mode == "matched" or rn in core_names]
            pidx, ridx = zip(*pairs)
            rot, tr = fit(xyz[list(pidx)], ref_xyz[list(ridx)])
            new_ligand = moving @ rot + tr
            fit_rmsd = float(np.sqrt(np.mean(np.sum((xyz[list(pidx)] @ rot + tr - ref_xyz[list(ridx)]) ** 2, axis=1))))
            rotation_index = None
        score, clash_count, min_distance = clash_metrics(new_ligand, xyz[protein_idx])
        placed = xyz.copy()
        placed[lig_idx] = new_ligand
        frames.append(placed / 10.0)
        diagnostics.append({"frame": f, "pocket_ca_count": ca_count,
                            "ligand_fit_rmsd_A": fit_rmsd, "rotation_index": rotation_index,
                            "clash_score": score, "protein_ligand_clashes_lt2_A": clash_count,
                            "min_protein_ligand_A": min_distance})
    result = md.Trajectory(np.stack(frames), traj.topology)
    result.save_xtc(str(dst / "preplaced.xtc"))
    (dst / "preplacement.json").write_text(json.dumps({"target": target, "reference": ref_id,
        "mode": mode, "frame_count": traj.n_frames, "diagnostics": diagnostics}, indent=2))
    print(target, "placed", traj.n_frames, "median clashes <2A", np.median([d["protein_ligand_clashes_lt2_A"] for d in diagnostics]))


if __name__ == "__main__":
    main()
