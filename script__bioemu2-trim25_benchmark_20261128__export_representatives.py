"""Export one inspectable structure per benchmark condition."""
from __future__ import annotations

import json
from pathlib import Path

import mdtraj as md

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "outputs" / "trim25_benchmark_20261128"
metrics = json.loads((ROOT / "metrics.json").read_text())
dockq = json.loads((ROOT / "dockq_results.json").read_text())
dest = ROOT / "representatives"
dest.mkdir(exist_ok=True)
manifest = {}

for name, record in metrics.items():
    if record["status"] != "generated":
        continue
    frames = record["frames"]
    passed = {x["frame"] for x in record["physicality"] if x["status"] == "passed"}
    eligible = [f for f in frames if f["frame"] in passed] or frames
    if name in dockq and isinstance(dockq[name], list):
        score = {x["frame"]: x["json"]["best_dockq"] for x in dockq[name] if x["json"]}
        chosen = max(eligible, key=lambda f: score.get(f["frame"], -1))
        choice = "highest DockQ among physicality-passed; if none passed, highest DockQ"
    elif name.startswith("ring_"):
        chosen = min(eligible, key=lambda f: f["ring_core_ca_rmsd_A"])
        choice = "lowest RING core C-alpha RMSD among physicality-passed"
    elif name == "multidomain_dimer":
        chosen = min(eligible, key=lambda f: f["pry_rmsd_after_coil_fit_A"])
        choice = "lowest PRYSPRY RMSD after COIL alignment among physicality-passed"
    elif name == "pml_b1_zn" or name.startswith("pml_b1_zn_prop"):
        chosen = min(eligible, key=lambda f: f["ca_rmsd_nmr_best_A"])
        choice = "lowest C-alpha RMSD to any deposited NMR conformer among physicality-passed"
    else:
        chosen = min(eligible, key=lambda f: f["ca_rmsd_A"])
        choice = "lowest C-alpha RMSD among physicality-passed"
    source = OUT / name
    traj = md.load(str(source / "samples.xtc"), top=str(source / "topology.cif"))
    for serial, atom in enumerate(traj.topology.atoms, 1):
        atom.serial = serial  # CIF loader may keep atom serials as strings; PDB writer needs ints.
    chain_map = {}
    for index, chain in enumerate(traj.topology.chains):
        original = chain.chain_id
        chain.chain_id = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[index]  # PDB allows one character.
        chain_map[original] = chain.chain_id
    path = dest / f"{name}_representative.pdb"
    traj[chosen["frame"]].save_pdb(str(path))
    manifest[name] = {"frame": chosen["frame"], "path": str(path),
                      "physicality_passed": chosen["frame"] in passed,
                      "selection": choice, "pdb_chain_map": chain_map}
    print(name, chosen["frame"], "physicality", chosen["frame"] in passed)

(dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
