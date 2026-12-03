#!/usr/bin/env python3
"""First-pass C0 pose evaluation for 3MXF/JQ1 and 4ZC9/4MW.

Align each prediction on experimental pocket C-alpha atoms, then compare
ligand heavy atoms by CCD atom name. RMSDs here are not symmetry-corrected.
No model inference or network access is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mdtraj as md
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


TARGETS = {"3MXF": "JQ1", "4ZC9": "4MW"}
POCKET_RADIUS_A = 8.0
CONTACT_CUTOFF_A = 4.5


def cif_atoms(path: Path) -> dict[str, object]:
    data = MMCIF2Dict(str(path))
    tag = "_atom_site."
    names = list(data[tag + "label_atom_id"])
    chains = list(data[tag + "label_asym_id"])
    residues = list(data[tag + "label_comp_id"])
    seq_ids = list(data[tag + "label_seq_id"])
    elements = list(data[tag + "type_symbol"])
    coords = np.stack(
        [np.asarray(data[tag + "Cartn_" + axis], dtype=float) for axis in "xyz"],
        axis=1,
    )
    if len(names) != len(coords):
        raise ValueError(f"{path}: atom names and coordinates have different lengths")
    return {
        "names": names,
        "chains": chains,
        "residues": residues,
        "seq_ids": seq_ids,
        "elements": elements,
        "coords": coords,
    }


def atom_indices(atoms: dict[str, object], chain: str, *, heavy: bool = True) -> list[int]:
    return [
        i for i, (asym, element) in enumerate(zip(atoms["chains"], atoms["elements"]))
        if asym == chain and (not heavy or element.upper() not in {"H", "D"})
    ]


def protein_ca(atoms: dict[str, object]) -> dict[int, int]:
    result = {}
    for i in atom_indices(atoms, "A"):
        if atoms["names"][i] == "CA":
            seq_id = int(atoms["seq_ids"][i])
            if seq_id in result:
                raise ValueError(f"Duplicate protein CA for residue {seq_id}")
            result[seq_id] = i
    return result


def ligand_by_name(atoms: dict[str, object], code: str) -> dict[str, int]:
    result = {}
    for i in atom_indices(atoms, "B"):
        if atoms["residues"][i] != code:
            raise ValueError(f"Unexpected component on ligand chain B: {atoms['residues'][i]}")
        name = atoms["names"][i]
        if name in result:
            raise ValueError(f"Duplicate ligand atom name {name}")
        result[name] = i
    if not result:
        raise ValueError(f"No heavy atoms found for ligand {code} on chain B")
    return result


def min_distances(xyz_a: np.ndarray, xyz_b: np.ndarray) -> np.ndarray:
    """For each atom in xyz_a, return its closest distance to xyz_b, in Å."""
    return np.sqrt(np.min(np.sum((xyz_a[:, None] - xyz_b[None]) ** 2, axis=2), axis=1))


def align_to_reference(
    predicted_xyz: np.ndarray, predicted_ca_idx: list[int],
    reference_xyz: np.ndarray, reference_ca_idx: list[int],
) -> np.ndarray:
    moving = predicted_xyz[predicted_ca_idx]
    fixed = reference_xyz[reference_ca_idx]
    moving_center = moving.mean(axis=0)
    fixed_center = fixed.mean(axis=0)
    u, _, vt = np.linalg.svd((moving - moving_center).T @ (fixed - fixed_center))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    return (predicted_xyz - moving_center) @ rotation + fixed_center


def rmsd(xyz_a: np.ndarray, xyz_b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((xyz_a - xyz_b) ** 2, axis=1))))


def contact_residues(atoms: dict[str, object], coords: np.ndarray, ligand_idx: list[int]) -> set[int]:
    protein_idx = atom_indices(atoms, "A")
    distances = min_distances(coords[protein_idx], coords[ligand_idx])
    return {
        int(atoms["seq_ids"][i])
        for i, dist in zip(protein_idx, distances)
        if dist <= CONTACT_CUTOFF_A
    }


def evaluate_one(root: Path, pdb_id: str, code: str) -> list[dict[str, object]]:
    ref_path = root / "T1_preparation" / "references" / f"{pdb_id}_clean_reference.cif"
    output = root / "outputs" / "T1_C0" / pdb_id
    top_path = output / "topology.cif"
    report = json.loads((output / "physicality.json").read_text())
    trajectory = md.load_xtc(str(output / "samples.xtc"), top=str(top_path))
    reference = cif_atoms(ref_path)
    predicted = cif_atoms(top_path)

    # XTC coordinates must use exactly the atom order of topology.cif.
    topology_names = [atom.name for atom in trajectory.topology.atoms]
    if topology_names != predicted["names"] or trajectory.n_atoms != len(predicted["names"]):
        raise ValueError(f"{pdb_id}: MDTraj and topology.cif atom orders differ")
    if len(report) != trajectory.n_frames or [item["frame"] for item in report] != list(
        range(trajectory.n_frames)
    ):
        raise ValueError(f"{pdb_id}: physicality frame IDs do not match XTC frames")

    ref_ligand = ligand_by_name(reference, code)
    pred_ligand = ligand_by_name(predicted, code)
    if set(ref_ligand) != set(pred_ligand):
        raise ValueError(
            f"{pdb_id}: ligand atom-name mismatch; "
            f"reference-only={sorted(set(ref_ligand) - set(pred_ligand))}, "
            f"prediction-only={sorted(set(pred_ligand) - set(ref_ligand))}"
        )
    ligand_names = sorted(ref_ligand)
    ref_lig_idx = [ref_ligand[name] for name in ligand_names]
    pred_lig_idx = [pred_ligand[name] for name in ligand_names]

    ref_protein_idx = atom_indices(reference, "A")
    ref_protein_dist = min_distances(
        reference["coords"][ref_protein_idx], reference["coords"][ref_lig_idx]
    )
    pocket_residues = {
        int(reference["seq_ids"][i])
        for i, dist in zip(ref_protein_idx, ref_protein_dist)
        if dist <= POCKET_RADIUS_A
    }
    ref_ca = protein_ca(reference)
    pred_ca = protein_ca(predicted)
    align_residues = sorted(pocket_residues & ref_ca.keys() & pred_ca.keys())
    if len(align_residues) < 3:
        raise ValueError(f"{pdb_id}: only {len(align_residues)} shared pocket CA atoms")
    ref_ca_idx = [ref_ca[resid] for resid in align_residues]
    pred_ca_idx = [pred_ca[resid] for resid in align_residues]

    # Ligand atoms touching experimental protein define a local binding-end
    # metric for 4MW; this is not a chemical warhead annotation.
    ref_contact_atom_names = [
        name for name in ligand_names
        if min_distances(
            reference["coords"][[ref_ligand[name]]],
            reference["coords"][ref_protein_idx],
        )[0] <= CONTACT_CUTOFF_A
    ]
    if not ref_contact_atom_names:
        raise ValueError(f"{pdb_id}: no reference ligand atoms contact the protein")
    ref_contact_idx = [ref_ligand[name] for name in ref_contact_atom_names]
    pred_contact_idx = [pred_ligand[name] for name in ref_contact_atom_names]
    ref_contacts = contact_residues(reference, reference["coords"], ref_lig_idx)

    rows = []
    for frame in range(trajectory.n_frames):
        pred_xyz = np.asarray(trajectory.xyz[frame], dtype=float) * 10.0
        aligned = align_to_reference(pred_xyz, pred_ca_idx, reference["coords"], ref_ca_idx)
        pred_contacts = contact_residues(predicted, pred_xyz, pred_lig_idx)
        shared_contacts = len(ref_contacts & pred_contacts)
        union_contacts = len(ref_contacts | pred_contacts)
        rows.append({
            "pdb_id": pdb_id,
            "frame": frame,
            "physicality": report[frame]["status"],
            "pocket_ca_count": len(align_residues),
            "pocket_ca_rmsd_A": round(rmsd(aligned[pred_ca_idx], reference["coords"][ref_ca_idx]), 3),
            "ligand_rmsd_A": round(rmsd(aligned[pred_lig_idx], reference["coords"][ref_lig_idx]), 3),
            "contact_ligand_rmsd_A": round(
                rmsd(aligned[pred_contact_idx], reference["coords"][ref_contact_idx]), 3
            ),
            "reference_contact_residues": len(ref_contacts),
            "predicted_contact_residues": len(pred_contacts),
            "contact_recall": round(shared_contacts / len(ref_contacts), 3) if ref_contacts else None,
            "contact_jaccard": round(shared_contacts / union_contacts, 3) if union_contacts else None,
        })
    print(
        f"{pdb_id}: {trajectory.n_frames} frames, {len(ligand_names)} ligand heavy atoms, "
        f"{len(ref_contact_atom_names)} reference-contacting ligand atoms, "
        f"{len(align_residues)} pocket CAs"
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent,
        help="BioEmu2 project root (default: parent of T1_preparation)",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    all_rows = []
    for pdb_id, code in TARGETS.items():
        all_rows.extend(evaluate_one(root, pdb_id, code))
    destination = root / "outputs" / "T1_C0" / "pose_metrics.csv"
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved {len(all_rows)} per-frame rows to {destination}")
    for pdb_id in TARGETS:
        rows = [row for row in all_rows if row["pdb_id"] == pdb_id]
        ligand = np.array([row["ligand_rmsd_A"] for row in rows])
        binding_end = np.array([row["contact_ligand_rmsd_A"] for row in rows])
        print(
            f"{pdb_id}: ligand RMSD min/median {ligand.min():.2f}/{np.median(ligand):.2f} Å; "
            f"contact-atom RMSD min/median {binding_end.min():.2f}/{np.median(binding_end):.2f} Å; "
            f"frames with ligand RMSD <=2 Å: {np.count_nonzero(ligand <= 2)}/{len(rows)}"
        )
    print("RMSDs use CCD atom names and are not symmetry-corrected.")


if __name__ == "__main__":
    main()
