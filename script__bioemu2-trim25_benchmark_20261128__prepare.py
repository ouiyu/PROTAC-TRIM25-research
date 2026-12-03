"""Create reproducible BioEmu2 systems from the cited PDB sequence records."""
from __future__ import annotations

import json
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from bioemu2 import Atom, Bond, Ligand, Protein, System


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
SYSTEMS = ROOT / "systems"
SYSTEMS.mkdir(exist_ok=True)


def sequence(pdb: str, entity: str = "1") -> str:
    data = MMCIF2Dict(str(RAW / f"{pdb}.cif"))
    index = data["_entity_poly.entity_id"].index(entity)
    return data["_entity_poly.pdbx_seq_one_letter_code_can"][index].replace("\n", "")


def save(name: str, proteins: list[tuple[str, str]], zinc: list[str] = (), bonds: list[Bond] | None = None) -> None:
    system = System(
        [Protein(sequence=seq, asym_ids=[chain]) for chain, seq in proteins]
        + ([Ligand(ccd_code="ZN", asym_ids=list(zinc))] if zinc else []),
        bonds=bonds or [],
    )
    system.to_yaml(SYSTEMS / f"{name}.yaml")
    print(name, [(c, len(s)) for c, s in proteins], "Zn", len(zinc), "atoms", system.topology.n_atoms)


ring = sequence("5EYA", "2")
pml_b1 = sequence("2MVW")
trim28_b2 = sequence("2YVR")
coil_full = sequence("4CFG")
coil = coil_full[193:357]  # label_seq_id 194-357, contiguous observed reference
multidomain = sequence("6FLN")  # includes crystallographically missing linker
e2 = sequence("5EYA", "1")
ub = sequence("5EYA", "3")

save("ring_apo", [("A", ring)])
save("ring_zn", [("A", ring)], ["Z1", "Z2"])
save("pml_b1_zn", [("A", pml_b1)], ["Z1", "Z2"])
save("trim28_b2_zn", [("A", trim28_b2)], ["Z1", "Z2"])
save("ring_dimer_apo", [("A", ring), ("B", ring)])
save("ring_dimer_zn", [("A", ring), ("B", ring)], ["Z1", "Z2", "Z3", "Z4"])
e2ub_bonds = [Bond(
    atom1=Atom(name="NZ", res_name="LYS", res_id=87, asym_id=e2_chain),
    atom2=Atom(name="C", res_name="GLY", res_id=76, asym_id=ub_chain),
) for e2_chain, ub_chain in (("C", "E"), ("D", "F"))]
save("ring_e2ub_zn", [("A", ring), ("B", ring), ("C", e2), ("D", e2), ("E", ub), ("F", ub)], ["Z1", "Z2", "Z3", "Z4"], e2ub_bonds)
save("coil_dimer", [("A", coil), ("B", coil)])
save("multidomain_dimer", [("A", multidomain), ("B", multidomain)])

(ROOT / "constructs.json").write_text(json.dumps({
    "5EYA_RING": {"sequence": ring, "reference_chain": "C", "reference_label_seq_id": [1, 86]},
    "2MVW_TRIM19_B1": {"sequence": pml_b1, "reference_chain": "A", "reference_label_seq_id": [1, 51]},
    "2YVR_TRIM28_B2": {"sequence": trim28_b2, "reference_chain": "A", "reference_label_seq_id": [1, 50]},
    "4CFG_TRIM25_COIL": {"sequence": coil, "reference_chains": ["A", "B"], "reference_label_seq_id": [194, 357]},
    "6FLN_TRIM25_COIL_PRYSPRY": {"sequence": multidomain, "reference_chains": ["A", "B"], "reference_label_seq_id": [1, 445]},
}, indent=2))
