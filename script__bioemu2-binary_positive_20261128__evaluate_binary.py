#!/usr/bin/env python3
"""Evaluate BioEmu2 binary positive controls against experimental pockets."""

import argparse
import csv
import json
from pathlib import Path

import mdtraj as md
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


TARGETS = {
    "3MXF": ("JQ1", "A", "B"),
    "4QL1": ("35Q", "A", "C"),
}


def atoms(path, chain, ligand_chain):
    raw = MMCIF2Dict(str(path))
    fields = {name: raw["_atom_site." + name] for name in (
        "label_asym_id", "label_comp_id", "label_atom_id", "label_seq_id",
        "auth_seq_id", "type_symbol", "label_alt_id",
        "Cartn_x", "Cartn_y", "Cartn_z",
    )}
    keep = [i for i, c in enumerate(fields["label_asym_id"])
            if c in (chain, ligand_chain) and fields["label_alt_id"][i] in (".", "?", "A")]
    result = {k: [v[i] for i in keep] for k, v in fields.items()}
    result["xyz"] = np.array([[float(fields["Cartn_" + axis][i]) for axis in "xyz"]
                              for i in keep])
    return result


def heavy_indices(data, chain):
    return [i for i, c in enumerate(data["label_asym_id"])
            if c == chain and data["type_symbol"][i].upper() not in ("H", "D")]


def ligand_map(data, chain, code):
    pairs = [(data["label_atom_id"][i], i) for i in heavy_indices(data, chain)
             if data["label_comp_id"][i] == code]
    result = dict(pairs)
    if len(result) != len(pairs) or not result:
        raise ValueError("Ligand atom names are missing or duplicated")
    return result


def ca_map(data, chain):
    result = {}
    for i in heavy_indices(data, chain):
        if data["label_atom_id"][i] == "CA":
            result[int(data["label_seq_id"][i])] = i
    return result


def distances(a, b):
    return np.sqrt(np.min(np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2), axis=1))


def transform(xyz, moving, fixed):
    center_m, center_f = moving.mean(0), fixed.mean(0)
    u, _, vt = np.linalg.svd((moving - center_m).T @ (fixed - center_f))
    correction = np.diag([1., 1., np.linalg.det(u @ vt)])
    return (xyz - center_m) @ (u @ correction @ vt) + center_f


def contact_set(data, xyz, protein, ligand):
    hits = distances(xyz[protein], xyz[ligand]) <= 4.5
    return {int(data["label_seq_id"][i]) for i, hit in zip(protein, hits) if hit}


def asn140_pair(ref, protein, ref_ligand):
    candidates = [i for i in protein if ref["label_comp_id"][i] == "ASN"
                  and ref["auth_seq_id"][i] == "140" and ref["label_atom_id"][i] == "ND2"]
    if len(candidates) != 1:
        raise ValueError("Expected one Asn140 ND2 in 3MXF reference")
    donor = candidates[0]
    acceptors = [i for i in ref_ligand.values() if ref["type_symbol"][i] in ("N", "O")]
    acceptor = min(acceptors, key=lambda i: np.linalg.norm(ref["xyz"][donor] - ref["xyz"][i]))
    return (int(ref["label_seq_id"][donor]), ref["label_atom_id"][acceptor],
            float(np.linalg.norm(ref["xyz"][donor] - ref["xyz"][acceptor])))


def evaluate(target, stage, reference_path, output_dir):
    code, ref_protein_chain, ref_ligand_chain = TARGETS[target]
    ref = atoms(reference_path, ref_protein_chain, ref_ligand_chain)
    pred = atoms(output_dir / "topology.cif", "A", "B")
    traj = md.load_xtc(str(output_dir / "samples.xtc"), top=str(output_dir / "topology.cif"))
    if traj.n_atoms != len(pred["xyz"]):
        raise ValueError(f"{target}/{stage}: trajectory/topology atom count mismatch")
    if [a.name for a in traj.topology.atoms] != pred["label_atom_id"]:
        raise ValueError(f"{target}/{stage}: trajectory/topology atom order mismatch")
    phys = json.loads((output_dir / "physicality.json").read_text())
    if len(phys) != traj.n_frames:
        raise ValueError("physicality count mismatch")

    rl = ligand_map(ref, ref_ligand_chain, code)
    pl = ligand_map(pred, "B", code)
    if not set(rl) <= set(pl):
        raise ValueError(f"{target}: reference ligand atoms missing in prediction: {set(rl) - set(pl)}")
    names = sorted(rl)
    ri, pi = [rl[n] for n in names], [pl[n] for n in names]
    rp, pp = heavy_indices(ref, ref_protein_chain), heavy_indices(pred, "A")
    pocket = {int(ref["label_seq_id"][i]) for i, d in
              zip(rp, distances(ref["xyz"][rp], ref["xyz"][ri])) if d <= 8.0}
    rc, pc = ca_map(ref, ref_protein_chain), ca_map(pred, "A")
    common = sorted(pocket & rc.keys() & pc.keys())
    if len(common) < 3:
        raise ValueError("Insufficient common pocket CA atoms")
    rca, pca = [rc[i] for i in common], [pc[i] for i in common]
    ref_contacts = contact_set(ref, ref["xyz"], rp, ri)
    hb_pair = asn140_pair(ref, rp, rl) if target == "3MXF" else None
    rows = []
    for frame in range(traj.n_frames):
        xyz = np.asarray(traj.xyz[frame], dtype=float) * 10.0
        aligned = transform(xyz, xyz[pca], ref["xyz"][rca])
        ligand_rmsd = float(np.sqrt(np.mean(np.sum((aligned[pi] - ref["xyz"][ri]) ** 2, axis=1))))
        contacts = contact_set(pred, xyz, pp, pi)
        union = ref_contacts | contacts
        row = {
            "target": target, "stage": stage, "frame": frame,
            "reference_ligand_heavy_atoms": len(rl),
            "model_ligand_heavy_atoms": len(pl),
            "unresolved_reference_atoms": ",".join(sorted(set(pl) - set(rl))),
            "physicality": phys[frame].get("status", phys[frame].get("passed", "unknown")),
            "pocket_ca_count": len(common),
            "pocket_ca_rmsd_A": round(float(np.sqrt(np.mean(np.sum((aligned[pca] - ref["xyz"][rca]) ** 2, axis=1)))), 3),
            "ligand_rmsd_A": round(ligand_rmsd, 3),
            "ligand_rmsd_lt2": ligand_rmsd < 2.0,
            "reference_contact_count": len(ref_contacts),
            "predicted_contact_count": len(contacts),
            "contact_recall": round(len(ref_contacts & contacts) / len(ref_contacts), 3),
            "contact_jaccard": round(len(ref_contacts & contacts) / len(union), 3),
            "pocket_location": len(ref_contacts & contacts) / len(ref_contacts) >= 0.5,
            "asn140_nd2_ligand_A": "", "asn140_distance_le3p5": "",
        }
        if hb_pair:
            seq, ligand_atom, reference_distance = hb_pair
            donor = next(i for i in pp if pred["label_seq_id"][i] == str(seq)
                         and pred["label_atom_id"][i] == "ND2")
            distance = float(np.linalg.norm(xyz[donor] - xyz[pl[ligand_atom]]))
            row["asn140_nd2_ligand_A"] = round(distance, 3)
            row["asn140_distance_le3p5"] = distance <= 3.5
            row["asn140_ligand_atom"] = ligand_atom
            row["asn140_reference_A"] = round(reference_distance, 3)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/root/bioemu2"))
    args = p.parse_args()
    root = args.root
    paths = {
        "3MXF": root / "T1_preparation/references/3MXF_clean_reference.cif",
        "4QL1": root / "binary_positive_20261128/raw/4QL1.cif",
    }
    outroot = root / "outputs/binary_positive_20261128"
    rows = []
    for target in TARGETS:
        for stage, directory in (("generated", root / "outputs/T1_C0/3MXF" if target == "3MXF" else outroot / "4QL1_generated_v2"),
                                 ("propagated_1ns", outroot / f"{target}_propagated_1ns")):
            if (directory / "samples.xtc").exists():
                rows.extend(evaluate(target, stage, paths[target], directory))
    if not rows:
        raise ValueError("No results found")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (outroot / "pose_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for target in TARGETS:
        for stage in ("generated", "propagated_1ns"):
            group = [r for r in rows if r["target"] == target and r["stage"] == stage]
            if group:
                summary[f"{target}_{stage}"] = {
                    "n": len(group), "ligand_rmsd_lt2": sum(r["ligand_rmsd_lt2"] for r in group),
                    "pocket_location": sum(r["pocket_location"] for r in group),
                    "ligand_rmsd_median_A": round(float(np.median([r["ligand_rmsd_A"] for r in group])), 3),
                    "ligand_rmsd_range_A": [min(r["ligand_rmsd_A"] for r in group), max(r["ligand_rmsd_A"] for r in group)],
                    "contact_recall_median": round(float(np.median([r["contact_recall"] for r in group])), 3),
                    "protein_physicality_passed": sum(r["physicality"] == "passed" for r in group),
                    "asn140_distance_le3p5": sum(r["asn140_distance_le3p5"] is True for r in group),
                }
    (outroot / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
