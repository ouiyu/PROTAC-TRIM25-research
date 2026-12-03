"""Score TRIM25 RING-RING predictions against 5EYA with DockQ 2."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import mdtraj as md
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "outputs" / "trim25_benchmark_20261128"
DOCKQ = Path("/root/autodl-tmp/dockq-venv/bin/DockQ")


def pdb_atom(serial, atom, resname, chain, resid, xyz, element):
    return (f"ATOM  {serial:5d} {atom:4s} {resname:3s} {chain}{resid:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.:6.2f}{20.:6.2f}"
            f"          {element:>2s}\n")


def make_reference(path):
    d = MMCIF2Dict(str(ROOT / "raw" / "5EYA.cif"))
    c = {k.replace("_atom_site.", ""): v for k, v in d.items() if k.startswith("_atom_site.")}
    lines, serial = [], 1
    for chain_in, chain_out in (("C", "A"), ("B", "B")):
        for i, ci in enumerate(c["label_asym_id"]):
            if ci != chain_in or c["group_PDB"][i] != "ATOM" or c["pdbx_PDB_model_num"][i] != "1":
                continue
            if c["label_alt_id"][i] not in (".", "?", "A"):
                continue
            xyz = [float(c[k][i]) for k in ("Cartn_x", "Cartn_y", "Cartn_z")]
            lines.append(pdb_atom(serial, c["label_atom_id"][i], c["label_comp_id"][i],
                                  chain_out, int(c["label_seq_id"][i]), xyz, c["type_symbol"][i]))
            serial += 1
        lines.append("TER\n")
    path.write_text("".join(lines) + "END\n")


def make_model(traj, frame, path):
    lines, serial = [], 1
    for ci, chain in enumerate(list(traj.topology.chains)[:2]):
        for ri, res in enumerate(chain.residues, 1):
            for atom in res.atoms:
                xyz = traj.xyz[frame, atom.index] * 10
                lines.append(pdb_atom(serial, atom.name, res.name, "AB"[ci], ri,
                                      xyz, atom.element.symbol))
                serial += 1
        lines.append("TER\n")
    path.write_text("".join(lines) + "END\n")


def main():
    work = ROOT / "dockq"
    work.mkdir(exist_ok=True)
    ref = work / "5EYA_ring_reference.pdb"
    make_reference(ref)
    results = {}
    for name in ("ring_dimer_apo", "ring_dimer_zn", "ring_e2ub_zn",
                 "ring_dimer_apo_prop100ns", "ring_dimer_zn_prop100ns", "ring_e2ub_zn_prop100ns"):
        source = OUT / name
        if not (source / "samples.xtc").exists():
            results[name] = {"status": "not_generated"}
            continue
        traj = md.load(str(source / "samples.xtc"), top=str(source / "topology.cif"))
        samples = []
        for i in range(traj.n_frames):
            model = work / f"{name}_{i:02d}.pdb"
            report = work / f"{name}_{i:02d}.json"
            make_model(traj, i, model)
            command = [str(DOCKQ), str(model), str(ref), "--no_align", "--mapping", "AB:AB", "--json", str(report)]
            run = subprocess.run(command, capture_output=True, text=True)
            samples.append({"frame": i, "returncode": run.returncode,
                            "json": json.loads(report.read_text()) if report.exists() else None,
                            "stdout": run.stdout[-3000:], "stderr": run.stderr[-1000:]})
        results[name] = samples
        print(name, len(samples), "successes", sum(x["returncode"] == 0 for x in samples))
    (ROOT / "dockq_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
