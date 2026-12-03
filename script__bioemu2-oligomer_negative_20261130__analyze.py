"""Quantify oligomer contacts, chain separation and reference RING interfaces."""
import argparse
import csv
import itertools
import json
from pathlib import Path

from bioemu2 import System, save_frames
import mdtraj as md
import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
NAMES = ("RING_WT", "RING_V72R", "BRD4_BD1_2mer", "BRD4_BD1_4mer")


def load(name, directory):
    system = System.from_yaml(ROOT / "input" / f"{name}.yaml")
    trajectory = md.load_xtc(str(directory / "samples.xtc"), top=str(directory / "topology.cif"))
    from compatible_cli import validate_x0
    return validate_x0(trajectory, system)


def fit(moving, target):
    cm, ct = moving.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((moving-cm).T @ (target-ct))
    rot = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    return rot, ct - cm @ rot


def rmsd(moving, target):
    rot, shift = fit(moving, target)
    return float(np.sqrt(np.mean(np.sum((moving @ rot + shift - target) ** 2, axis=-1))))


def preplace(name, out, count):
    source = load(name, ROOT / "runs/structure" / name / "generated")
    ref = json.loads((ROOT / "input/ring_reference.json").read_text())
    xyz = source.xyz[:count].copy() * 10
    top = source.topology
    for chain in list(top.chains)[:2]:
        known = ref[chain.chain_id]
        lookup = {(a.residue.resSeq, a.name): a.index for a in chain.atoms}
        for k in range(count):
            original = xyz[k].copy()
            for residue in chain.residues:
                native = known.get(str(residue.resSeq), {})
                anchors = [(lookup[residue.resSeq, n], native[n]) for n in ("N", "CA", "C")
                           if n in native]
                if len(anchors) < 3:
                    anchors = [(a.index, known[str(a.residue.resSeq)]["CA"])
                               for a in chain.atoms if a.name == "CA" and str(a.residue.resSeq) in known]
                rot, shift = fit(original[[i for i, _ in anchors]], np.array([p for _, p in anchors]))
                for atom in residue.atoms:
                    if atom.name in native and not (name == "RING_V72R" and residue.resSeq == 75
                                                    and atom.name not in ("N", "CA", "C", "O", "CB")):
                        xyz[k, atom.index] = native[atom.name]
                    else:
                        xyz[k, atom.index] = original[atom.index] @ rot + shift
    zinc = [a.index for a in top.atoms if a.element.symbol.upper() == "ZN"]
    native_zinc = np.array(ref["zinc"])
    if len(native_zinc) != len(zinc):
        raise ValueError("Unexpected number of reference zinc ions")
    for k in range(count):
        remaining = list(range(len(native_zinc)))
        for index in zinc:
            # Assign the two nearest zinc sites to each RING in chain order.
            chain_id = "A" if index in zinc[:2] else "B"
            ligands = [p for atoms in ref[chain_id].values() for n, p in atoms.items()
                       if n in ("SG", "ND1", "NE2")]
            j = min(remaining, key=lambda j: np.sort(cdist(native_zinc[j:j+1], ligands)[0])[:4].sum())
            xyz[k, index] = native_zinc[j]
            remaining.remove(j)
    save_frames(md.Trajectory(xyz / 10, top), out)
    print(name, "crystal interface starts", count, top.n_atoms, flush=True)


def chain_contacts(xyz, atoms_a, atoms_b):
    idx_a, idx_b = [a.index for a in atoms_a], [a.index for a in atoms_b]
    distances = cdist(xyz[idx_a], xyz[idx_b])
    ia, ib = np.nonzero(distances <= 5)
    contacts = {(atoms_a[i].residue.resSeq, atoms_b[j].residue.resSeq) for i, j in zip(ia, ib)}
    return contacts, float(distances.min()), int((distances < 2).sum())


def largest_component(count, edges):
    groups = [{i} for i in range(count)]
    for a, b in edges:
        ga = next(g for g in groups if a in g)
        gb = next(g for g in groups if b in g)
        if ga is not gb:
            ga.update(gb)
            groups.remove(gb)
    return max(map(len, groups))


def ring_reference():
    ref = json.loads((ROOT / "input/ring_reference.json").read_text())
    a, b = [], []
    for chain, target in (("A", a), ("B", b)):
        for i, atoms in ref[chain].items():
            for name, xyz in atoms.items():
                if name[0] not in ("H", "D"):
                    target.append((int(i), name, xyz))
    distances = cdist([x for _, _, x in a], [x for _, _, x in b])
    ia, ib = np.nonzero(distances <= 5)
    return ref, {(a[i][0], b[j][0]) for i, j in zip(ia, ib)}


def assign_chains(xyz, start, atoms):
    """Resolve equivalent homomer labels before measuring loss of starting contacts."""
    ca = [[a.index for a in chain if a.name == "CA"] for chain in atoms]
    target = np.concatenate([start[ix] for ix in ca])
    return min(itertools.permutations(range(len(ca))),
               key=lambda permutation: rmsd(np.concatenate([xyz[ca[i]] for i in permutation]), target))


def write_table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score():
    result = ROOT / "results"
    result.mkdir(exist_ok=True)
    ref, native_contacts = ring_reference()
    rows, summary = [], []
    for mode in ("equilibrium", "structure", "crystal"):
        for name in NAMES:
            base = ROOT / "runs" / mode / name
            start_name = "preplaced" if mode == "crystal" else "generated"
            if not (base / start_name / "samples.xtc").is_file():
                continue
            start = load(name, base / start_name)
            atoms = [list(chain.atoms) for chain in start.topology.chains
                     if any(a.name == "CA" for a in chain.atoms)]
            pairs = list(itertools.combinations(range(len(atoms)), 2))
            for stage in (start_name, "prop10ns", "prop100ns"):
                directory = base / stage
                if not (directory / "samples.xtc").is_file():
                    continue
                traj = load(name, directory)
                if traj.n_frames != start.n_frames:
                    raise ValueError(f"{directory}: mismatched frame count")
                phys_path = directory / "physicality.json"
                phys = json.loads(phys_path.read_text()) if phys_path.is_file() else []
                all_edges = [[] for _ in range(traj.n_frames)]
                stage_rows = []
                for frame, xyz in enumerate(traj.xyz * 10):
                    initial = start.xyz[frame] * 10
                    order = assign_chains(xyz, initial, atoms) if stage != start_name else tuple(range(len(atoms)))
                    for a, b in pairs:
                        actual_a, actual_b = order[a], order[b]
                        contacts, minimum, clashes = chain_contacts(xyz, atoms[actual_a], atoms[actual_b])
                        starting_contacts, start_minimum, _ = chain_contacts(initial, atoms[a], atoms[b])
                        if contacts:
                            all_edges[frame].append((a, b))
                        centroid = np.linalg.norm(xyz[[v.index for v in atoms[actual_a]]].mean(0) -
                                                  xyz[[v.index for v in atoms[actual_b]]].mean(0))
                        row = dict(mode=mode, case=name, stage=stage, frame=frame,
                                   pair=f"{chr(65+a)}{chr(65+b)}", matched_chains="".join(chr(65+i) for i in order),
                                   residue_contacts_5A=len(contacts), minimum_A=minimum, atom_clashes_lt2A=clashes,
                                   centroid_distance_A=float(centroid), start_contacts_5A=len(starting_contacts),
                                   contact_retention=len(contacts & starting_contacts) / len(starting_contacts)
                                   if starting_contacts else None,
                                   contact_jaccard=len(contacts & starting_contacts) / len(contacts | starting_contacts)
                                   if contacts | starting_contacts else None,
                                   start_minimum_A=start_minimum, separated_gt8A=minimum > 8,
                                   ring_native_contact_recall=None, ring_fold_A_rmsd_A=None,
                                   ring_fold_B_rmsd_A=None,
                                   physicality=phys[frame]["status"] if phys else None)
                        if name.startswith("RING"):
                            row["ring_native_contact_recall"] = max(
                                len(contacts & native_contacts), len({(y, x) for x, y in contacts} & native_contacts)
                            ) / len(native_contacts)
                            for label, ci in (("A", actual_a), ("B", actual_b)):
                                ca = {x.residue.resSeq: x.index for x in atoms[ci] if x.name == "CA"}
                                common = sorted(i for i in ca if str(i) in ref["A"])
                                row[f"ring_fold_{label}_rmsd_A"] = rmsd(xyz[[ca[i] for i in common]],
                                    np.array([ref["A"][str(i)]["CA"] for i in common]))
                        stage_rows.append(row)
                rows.extend(stage_rows)
                retention = [r["contact_retention"] for r in stage_rows if r["contact_retention"] is not None]
                summary.append(dict(mode=mode, case=name, stage=stage, n_frames=traj.n_frames,
                    n_pairs=len(pairs), contact_pairs=sum(r["residue_contacts_5A"] > 0 for r in stage_rows),
                    separated_pairs_gt8A=sum(r["separated_gt8A"] for r in stage_rows),
                    pairs_with_lt2A_clashes=sum(r["atom_clashes_lt2A"] > 0 for r in stage_rows),
                    contact_count_median=float(np.median([r["residue_contacts_5A"] for r in stage_rows])),
                    contact_retention_median=float(np.median(retention)) if retention else None,
                    no_interface_frames=sum(not edges for edges in all_edges),
                    fully_connected_frames=sum(largest_component(len(atoms), edges) == len(atoms) for edges in all_edges),
                    physicality_pass=sum(p["status"] == "passed" for p in phys) if phys else None,
                    ring_native_contact_recall_median=float(np.median([r["ring_native_contact_recall"] for r in stage_rows]))
                    if name.startswith("RING") else None))
                print(mode, name, stage, traj.n_frames, summary[-1]["contact_count_median"], flush=True)
    if rows:
        write_table(result / "pair_metrics.csv", rows)
        write_table(result / "summary.csv", summary)
        indexed = {(r["mode"], r["case"], r["stage"]): r for r in summary}
        comparisons = []
        for mutant in summary:
            if mutant["case"] != "RING_V72R":
                continue
            wt = indexed.get((mutant["mode"], "RING_WT", mutant["stage"]))
            if wt is None:
                continue
            row = dict(mode=mutant["mode"], stage=mutant["stage"],
                       WT_n=wt["n_frames"], V72R_n=mutant["n_frames"])
            for key in ("contact_count_median", "contact_retention_median",
                        "ring_native_contact_recall_median", "no_interface_frames",
                        "separated_pairs_gt8A", "physicality_pass", "pairs_with_lt2A_clashes"):
                row[f"WT_{key}"], row[f"V72R_{key}"] = wt[key], mutant[key]
            comparisons.append(row)
        if comparisons:
            write_table(result / "ring_WT_V72R_comparison.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preplace")
    pre.add_argument("case", choices=("RING_WT", "RING_V72R"))
    pre.add_argument("--out", type=Path, required=True)
    pre.add_argument("--count", type=int, required=True)
    sub.add_parser("score")
    args = parser.parse_args()
    if args.command == "preplace":
        preplace(args.case, args.out, args.count)
    else:
        score()
