"""Extract input sequences and observed atoms from the PDB biological assemblies."""
import gzip
import json
from pathlib import Path

import gemmi
import yaml

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
ASSEMBLIES = WORKSPACE / "bioemu2/experiments/protac_capability_validation/T4_protac_ternary/assemblies"
PRIOR = ROOT.parent / "experiments_rerun_20261129/input/negative_controls_20261128/systems"
CASES = {
    "6BN7_dBET23": ("6BN7", "CB", "RN3", "B", True),
    "5T35_MZ1": ("5T35", "ADBC", "759", "D", False),
    "7JTP_MS67": ("7JTP", "ALJK", "X6M", "A", False),
    "7JTP_MS67_matched": ("7JTP", "ALJK", "X6M", "A", False),
    "7JTP_MS67N": ("7JTP", "ALJK", "X6M", "A", False),
}


def observed_atoms(residue):
    atoms = {}
    occupancies = {}
    for atom in residue:
        if atom.element.is_hydrogen or atom.occ <= 0:
            continue
        if atom.occ > occupancies.get(atom.name, 0):
            atoms[atom.name] = list(atom.pos)
            occupancies[atom.name] = atom.occ
    return atoms


def prepare(name, pdb, chains, code, parent, has_zinc):
    structure = gemmi.read_structure(str(ASSEMBLIES / f"{pdb}-assembly1.cif"))
    model = structure[0]
    entities = []
    proteins = {}
    for output_id, source_id in zip("ABCD", chains):
        residues = list(model[source_id].get_polymer())
        start, end = residues[0].label_seq, residues[-1].label_seq
        entity = structure.get_entity_of(model[source_id].get_polymer())
        sequence = gemmi.one_letter_code(entity.full_sequence[start-1:end])
        entities.append(dict(entity_type="protein", asym_ids=[output_id], sequence=sequence))
        numbering = {r.label_seq-start+1: r.seqid.num for r in residues}
        proteins[output_id] = dict(
            source_chain=source_id, sequence=sequence, numbering=numbering,
            atoms={r.label_seq-start+1: observed_atoms(r) for r in residues},
        )
    ligand = next(r for r in model[parent] if r.name == code)
    if name in {"7JTP_MS67_matched", "7JTP_MS67N"}:
        smiles = yaml.safe_load((PRIOR / "VHL_MS67N.yaml").read_text())["entities"][1]["smiles"]
        if name == "7JTP_MS67_matched":
            negative_ring = "N4C[C@H](C[C@@H]4"
            if smiles.count(negative_ring) != 1:
                raise ValueError("Could not uniquely find the MS67N hydroxyproline ring")
            smiles = smiles.replace(negative_ring, "N4C[C@@H](C[C@H]4")
        entities.append(dict(entity_type="ligand", asym_ids=["L"], smiles=smiles))
    else:
        entities.append(dict(entity_type="ligand", asym_ids=["L"], ccd_code=code))
    ions = {}
    if has_zinc:
        entities.append(dict(entity_type="ligand", asym_ids=["Z"], ccd_code="ZN"))
        ions["Z"] = observed_atoms(next(r for r in model[parent] if r.name == "ZN"))
    reference = dict(pdb=pdb, proteins=proteins, ligand=observed_atoms(ligand),
                     ions=ions, ligand_code=code)
    path = ROOT / "input"
    with gzip.open(path / f"{name}.json.gz", "wt", encoding="utf-8") as file:
        json.dump(reference, file, separators=(",", ":"))
    (path / f"{name}.yaml").write_text(yaml.safe_dump(dict(entities=entities, bonds=[])), encoding="utf-8")
    print(name, [(c, data["source_chain"], len(data["sequence"]), len(data["atoms"]))
                 for c, data in proteins.items()], code, len(reference["ligand"]), ions)


if __name__ == "__main__":
    for case, spec in CASES.items():
        prepare(case, *spec)
