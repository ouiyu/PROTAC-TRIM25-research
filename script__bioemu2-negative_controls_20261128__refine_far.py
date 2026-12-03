#!/usr/bin/env python3
"""Remove severe starting clashes from rigidly preplaced far negatives."""

import argparse
import json
from pathlib import Path

import mdtraj as md
import numpy as np
from scipy.spatial.transform import Rotation


def stats(ligand, protein):
    distances = np.sqrt(np.min(np.sum((ligand[:, None] - protein[None]) ** 2, axis=2), axis=1))
    score = float(np.sum(np.maximum(3.0 - distances, 0.0) ** 2))
    return score, int(np.sum(distances < 2.0)), float(np.min(distances))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=("BRD4_VHL1", "WDR5_JQ1"))
    parser.add_argument("--root", type=Path, default=Path("/root/bioemu2"))
    args = parser.parse_args()
    base = args.root / "outputs/negative_controls_20261128"
    top = base / f"{args.target}_generated/topology.cif"
    src = base / f"{args.target}_preplaced/preplaced.xtc"
    out = base / f"{args.target}_preplaced_refined"
    out.mkdir(exist_ok=False)
    traj = md.load_xtc(str(src), top=str(top))
    lig = [a.index for a in traj.topology.atoms if a.residue.chain.index == 1 and a.element.symbol != "H"]
    pro = [a.index for a in traj.topology.atoms if a.residue.chain.index == 0 and a.element.symbol != "H"]
    frames = []
    records = []
    for f in range(traj.n_frames):
        xyz = np.asarray(traj.xyz[f], dtype=float) * 10.0
        orig = xyz[lig]
        center = orig.mean(0)
        protein = xyz[pro]
        protein = protein[np.linalg.norm(protein - center, axis=1) < 18.0]
        centered = orig - center
        rng = np.random.default_rng(6241128 + f)
        candidates = [(orig, 0.0, 0.0)]
        for _ in range(255):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = rng.uniform(-0.6, 0.6)
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            shift = direction * rng.uniform(0.0, 2.0)
            rotated = centered @ Rotation.from_rotvec(axis * angle).as_matrix() + center + shift
            candidates.append((rotated, float(np.linalg.norm(shift)), abs(float(angle))))
        ranked = []
        for index, (candidate, shift, angle) in enumerate(candidates):
            score, clashes, min_d = stats(candidate, protein)
            ranked.append((clashes * 100.0 + score + 0.2 * shift ** 2 + 0.1 * angle ** 2,
                           index, score, clashes, min_d, shift, angle))
        _, best, score, clashes, min_d, shift, angle = min(ranked)
        placed = xyz.copy()
        placed[lig] = candidates[best][0]
        frames.append(placed / 10.0)
        records.append({"frame": f, "candidate_index": best, "clash_score": score,
                        "clashes_lt2_A": clashes, "min_protein_ligand_A": min_d,
                        "centroid_shift_A": shift, "rotation_angle_rad": angle})
    md.Trajectory(np.stack(frames), traj.topology).save_xtc(str(out / "preplaced.xtc"))
    (out / "refinement.json").write_text(json.dumps(records, indent=2))
    print(args.target, "refined", len(records), "frames, severe clashes", sum(r["clashes_lt2_A"] for r in records),
          "worst min distance", min(r["min_protein_ligand_A"] for r in records))


if __name__ == "__main__":
    main()
