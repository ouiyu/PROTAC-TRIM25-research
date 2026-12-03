"""Audit metal geometry and Cys exposure for the four monomer ensembles."""
import csv
import itertools
import json
from pathlib import Path

from bioemu2 import System
from bioemu2.trajectory_io import save_mdtraj_cif_frame
import mdtraj as md
import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUTPUT = ROOT / "results"
MANIFEST = json.loads((ROOT / "systems/cases.json").read_text())
ONSITE = (2.1, 2.4)
NEAR_ZINC = 2.8
DONORS = {"CYS": {"SG"}, "HIS": {"ND1", "NE2"}}


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_case(name, spec):
    folder = RUNS / name
    system = System.from_yaml(ROOT / "systems" / f"{name}.yaml")
    expected = system.topology
    trajectory = md.load_xtc(str(folder / "samples.xtc"), top=str(folder / "topology.cif"))
    actual_atoms = [(a.name, a.element.symbol, a.residue.chain.index) for a in trajectory.topology.atoms]
    expected_atoms = [(a.name, a.element.symbol, a.residue.chain.index) for a in expected.atoms]
    if actual_atoms != expected_atoms:
        raise ValueError(f"{name}: generated topology differs in atom name, order, element or chain")
    trajectory.topology = expected
    frames = json.loads((folder / "physicality.json").read_text())
    if [r["frame"] for r in frames] != list(range(trajectory.n_frames)):
        raise ValueError(f"{name}: Physicality does not cover the complete ensemble")
    protein = [a for a in expected.atoms if a.residue.chain.chain_id == "A"]
    ca = {a.residue.resSeq + spec["start"] - 1: a.index for a in protein if a.name == "CA"}
    expected_residues = set(range(spec["start"], spec["end"] + 1))
    if set(ca) != expected_residues:
        raise ValueError(f"{name}: incomplete or mismatched protein C-alpha numbering")
    zinc = [a for a in expected.atoms if a.element.symbol.upper() == "ZN"]
    if len(zinc) != spec["zinc"]:
        raise ValueError(f"{name}: observed zinc count differs from the planned count")
    return trajectory, frames, protein, ca, zinc


def audit_sites(xyz, zinc, donors, native_resnum):
    rows, ligands = [], []
    for ion in zinc:
        coords = xyz[ion.index]
        donor_distances = np.linalg.norm(xyz[[a.index for a in donors]] - coords, axis=1)
        selected = {}
        for distance, atom in sorted(zip(donor_distances, donors), key=lambda pair: pair[0]):
            if distance <= NEAR_ZINC:
                selected.setdefault(native_resnum(atom), (float(distance), atom))
        angle_vectors = [xyz[a.index] - coords for _, a in selected.values()]
        angles = [np.degrees(np.arccos(np.clip(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1)))
                  for x, y in itertools.combinations(angle_vectors, 2) if np.linalg.norm(x) * np.linalg.norm(y) > 0]
        angles_ok = len(angles) == 6 and min(angles) >= 70 and max(angles) <= 145
        strict = len(selected) == 4 and all(ONSITE[0] <= d <= ONSITE[1] for d, _ in selected.values())
        row = dict(
            zinc_chain=ion.residue.chain.chain_id,
            donors_le2p8A=len(selected),
            donors_2p1_to_2p4A=sum(ONSITE[0] <= d <= ONSITE[1] for d, _ in selected.values()),
            strict_distance_pass=strict,
            geometry_pass=bool(strict and angles_ok),
            angle_min_deg=min(angles, default=None), angle_max_deg=max(angles, default=None),
            donors_all_in_100_190=bool(selected) and all(100 <= residue <= 190 for residue in selected),
            shared_donor_residues="",
            donors=";".join(f"{resid}:{a.residue.name}:{a.name}:{d:.3f}" for resid, (d, a) in selected.items()),
        )
        ligands.append(set(selected))
        rows.append(row)
    for i, row in enumerate(rows):
        shared = set.union(set(), *(ligands[i] & group for j, group in enumerate(ligands) if j != i))
        row["shared_donor_residues"] = ";".join(map(str, sorted(shared)))
        row["geometry_pass"] = row["geometry_pass"] and not shared
    return rows


def superposed_rmsd(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    handed = np.diag([1., 1., np.linalg.det(u @ vt)])
    return float(np.sqrt(np.mean(np.sum((x @ u @ handed @ vt - y) ** 2, axis=-1))))


def audit_case(name, spec):
    trajectory, physicality, protein, ca, zinc = load_case(name, spec)
    native_resnum = lambda atom: atom.residue.resSeq + spec["start"] - 1
    sulfur = {native_resnum(a): a for a in protein if a.residue.name == "CYS" and a.name == "SG"}
    if not set(MANIFEST["target_cys"]) <= set(sulfur):
        raise ValueError(f"{name}: missing sulfur coordinates in the target region")
    donors = [a for a in protein if a.name in DONORS.get(a.residue.name, ())]
    sasa = md.shrake_rupley(trajectory, n_sphere_points=960, probe_radius=0.14,
                           change_radii={"Zn": 0.139}, mode="atom") * 100
    site_rows, sulfur_rows, frame_rows = [], [], []
    coords = trajectory.xyz * 10
    b_box = [ca[i] for i in range(100, 191)]
    ring = [ca[i] for i in range(1, 84)] if spec["start"] == 1 else []
    for frame, xyz in enumerate(coords):
        sites = audit_sites(xyz, zinc, donors, native_resnum)
        site_rows.extend(dict(case=name, frame=frame, **s) for s in sites)
        good = sum(r["geometry_pass"] for r in sites)
        stat = physicality[frame]["status"]
        frame_rows.append(dict(case=name, frame=frame, physicality=stat,
                               physicality_reason=physicality[frame]["reason"], zn_count=len(zinc),
                               distance_pass_sites=sum(r["strict_distance_pass"] for r in sites),
                               geometry_pass_sites=good,
                               bbox_geometry_pass_sites=sum(r["geometry_pass"] and r["donors_all_in_100_190"]
                                                            for r in sites),
                               passes_receptor_qc=(good == len(zinc) and stat == "passed"),
                               ring_to_bbox_ca_pairs_le8A=int((cdist(xyz[ring], xyz[b_box]) <= 8).sum()) if ring else None))
        zn_xyz = xyz[[a.index for a in zinc]]
        for res in MANIFEST["target_cys"]:
            atom = sulfur[res]
            distances = np.linalg.norm(zn_xyz - xyz[atom.index], axis=1)
            closest = int(np.argmin(distances))
            value = float(distances[closest])
            sulfur_rows.append(dict(case=name, frame=frame, uniprot_cys=res,
                                    local_residue=atom.residue.resSeq,
                                    sg_sasa_A2=float(sasa[frame, atom.index]),
                                    nearest_zn_chain=zinc[closest].residue.chain.chain_id,
                                    nearest_zn_A=value, near_zn_le2p8A=value <= NEAR_ZINC,
                                    model_passes_receptor_qc=frame_rows[-1]["passes_receptor_qc"]))
    target = OUTPUT / "models" / name
    target.mkdir(parents=True, exist_ok=True)
    for i in range(trajectory.n_frames):
        save_mdtraj_cif_frame(trajectory[i], target / f"frame_{i:02d}.cif")
    return frame_rows, site_rows, sulfur_rows, coords[:, b_box]


def main():
    OUTPUT.mkdir(exist_ok=True)
    frames, sites, sulfurs, folds = [], [], [], {}
    for name, spec in MANIFEST["cases"].items():
        if not (RUNS / name / "samples.xtc").is_file():
            continue
        frame_rows, site_rows, sulfur_rows, folds[name] = audit_case(name, spec)
        frames.extend(frame_rows)
        sites.extend(site_rows)
        sulfurs.extend(sulfur_rows)
        print(name, "frames", len(frame_rows), "passing full QC",
              sum(r["passes_receptor_qc"] for r in frame_rows), flush=True)
    write_rows(OUTPUT / "frame_qc.csv", frames)
    write_rows(OUTPUT / "zinc_sites.csv", sites)
    write_rows(OUTPUT / "cys_metrics.csv", sulfurs)
    sulfur_summary = []
    for name in folds:
        for cys in MANIFEST["target_cys"]:
            group = [r for r in sulfurs if r["case"] == name and r["uniprot_cys"] == cys]
            sasa = [r["sg_sasa_A2"] for r in group]
            distances = [r["nearest_zn_A"] for r in group]
            sulfur_summary.append(dict(case=name, uniprot_cys=cys, samples=len(group),
                                       sg_sasa_median_A2=float(np.median(sasa)),
                                       sg_sasa_min_A2=min(sasa), sg_sasa_max_A2=max(sasa),
                                       nearest_zn_median_A=float(np.median(distances)),
                                       near_zn_frames=sum(r["near_zn_le2p8A"] for r in group),
                                       qualified_frames=sum(r["model_passes_receptor_qc"] for r in group)))
    write_rows(OUTPUT / "cys_summary.csv", sulfur_summary)
    summaries = []
    for name in folds:
        group = [r for r in frames if r["case"] == name]
        summaries.append(dict(case=name, **MANIFEST["cases"][name],
                              n=len(group), physicality_pass=sum(r["physicality"] == "passed" for r in group),
                              best_distance_pass_sites=max(r["distance_pass_sites"] for r in group),
                              best_geometry_pass_sites=max(r["geometry_pass_sites"] for r in group),
                              best_bbox_geometry_pass_sites=max(r["bbox_geometry_pass_sites"] for r in group),
                              receptor_qc_pass=sum(r["passes_receptor_qc"] for r in group)))
    write_rows(OUTPUT / "summary.csv", summaries)
    comparisons = []
    for a, b in itertools.combinations_with_replacement(folds, 2):
        pairs = itertools.combinations(folds[a], 2) if a == b else itertools.product(folds[a], folds[b])
        differences = [superposed_rmsd(x, y) for x, y in pairs]
        if not differences:
            continue
        comparisons.append(dict(case_a=a, case_b=b, comparisons=len(differences),
                                bbox_ca_rmsd_median_A=float(np.median(differences)),
                                bbox_ca_rmsd_min_A=min(differences), bbox_ca_rmsd_max_A=max(differences)))
    write_rows(OUTPUT / "bbox_context.csv", comparisons)


if __name__ == "__main__":
    main()
