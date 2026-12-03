"""Repair only the missing LYS141 side-chain heavy atoms in 3MXF and 4ZC9.

Run in the server BioEmu2 environment after installing PDBFixer/OpenMM:

    cd /root/bioemu2
    python T1_preparation/repair_3mxf_4zc9_lys141.py

Inputs in T1_preparation/raw and references are read-only. The script models
the protein side chain with PDBFixer, transfers only CD/CE/NZ to a metadata-
restored copy of the cleaned complex, then checks BioEmu2 atom mapping. It
does not add hydrogens, missing residues, or change existing atom coordinates.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import traceback
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBIO, Select
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.mmcifio import MMCIFIO

from check_bioemu2_compatibility import digest, restore_metadata


PDB_IDS = ("3MXF", "4ZC9")
TARGET_CHAIN = "A"
TARGET_AUTH_RESIDUE = "141"
TARGET_NAME = "LYS"
MISSING_ATOMS = {"CD", "CE", "NZ"}


class ProteinOnly(Select):
    def accept_chain(self, chain):
        return chain.id == TARGET_CHAIN

    def accept_residue(self, residue):
        return residue.id[0] == " "


def atom_rows(cif: dict) -> list[dict[str, str]]:
    keys = [key for key in cif if key.startswith("_atom_site.")]
    length = len(cif["_atom_site.id"])
    if any(not isinstance(cif[key], list) or len(cif[key]) != length for key in keys):
        raise ValueError("Inconsistent atom_site column lengths")
    return [{key: cif[key][i] for key in keys} for i in range(length)]


def target_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row for row in rows
        if row["_atom_site.auth_asym_id"] == TARGET_CHAIN
        and row["_atom_site.auth_seq_id"] == TARGET_AUTH_RESIDUE
        and row["_atom_site.label_comp_id"] == TARGET_NAME
    ]


def ensure_expected_input(clean_path: Path) -> dict[str, str]:
    rows = atom_rows(MMCIF2Dict(str(clean_path)))
    target = target_rows(rows)
    if len(target) != 6:
        raise ValueError(f"Expected six existing LYS141 atoms, found {len(target)}")
    names = {row["_atom_site.label_atom_id"] for row in target}
    if names != {"N", "CA", "C", "O", "CB", "CG"}:
        raise ValueError(f"Unexpected existing LYS141 atoms: {sorted(names)}")
    if any(row["_atom_site.label_alt_id"] not in (".", "?") for row in target):
        raise ValueError("LYS141 has alternate conformers; manual review required")
    return {row["_atom_site.label_atom_id"]: row["_atom_site.id"] for row in target}


def model_missing_atoms(clean_path: Path, protein_pdb: Path) -> dict[str, np.ndarray]:
    try:
        from pdbfixer import PDBFixer
        from openmm import unit
    except ImportError as exc:
        raise RuntimeError(
            "PDBFixer/OpenMM is required. Install in the server environment, "
            "for example: conda install -c conda-forge pdbfixer"
        ) from exc

    structure = MMCIFParser(QUIET=True).get_structure("protein", str(clean_path))
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(protein_pdb), select=ProteinOnly())
    fixer = PDBFixer(filename=str(protein_pdb))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()

    target = None
    target_missing_atoms = None
    unexpected = []
    for residue, atoms in fixer.missingAtoms.items():
        found = {atom.name for atom in atoms}
        if (
            residue.chain.id == TARGET_CHAIN
            and residue.id == TARGET_AUTH_RESIDUE
            and residue.name == TARGET_NAME
        ):
            target = residue
            target_missing_atoms = atoms
            if found != MISSING_ATOMS:
                raise ValueError(f"PDBFixer found {sorted(found)} for LYS141, expected {sorted(MISSING_ATOMS)}")
        elif found:
            unexpected.append(f"{residue.chain.id}:{residue.id}:{residue.name}={sorted(found)}")
    if target is None or unexpected:
        raise ValueError(f"Unexpected PDBFixer missing-atom inventory: target={target}, others={unexpected}")

    fixer.missingAtoms = {target: target_missing_atoms}
    fixer.missingTerminals = {}
    fixer.addMissingAtoms()
    result = {}
    for atom in fixer.topology.atoms():
        residue = atom.residue
        if (
            residue.chain.id == TARGET_CHAIN
            and residue.id == TARGET_AUTH_RESIDUE
            and residue.name == TARGET_NAME
            and atom.name in MISSING_ATOMS
        ):
            result[atom.name] = np.asarray(
                fixer.positions[atom.index].value_in_unit(unit.angstrom), dtype=float
            )
    if set(result) != MISSING_ATOMS:
        raise ValueError(f"PDBFixer returned {sorted(result)}, expected {sorted(MISSING_ATOMS)}")
    return result


def distance_qc(rows: list[dict[str, str]], added: dict[str, np.ndarray]) -> dict:
    others = []
    ligand = []
    target = target_rows(rows)
    cg_row = next(row for row in target if row["_atom_site.label_atom_id"] == "CG")
    cg = np.array([float(cg_row[f"_atom_site.Cartn_{axis}"]) for axis in "xyz"])
    bond_lengths = {
        "CG-CD": float(np.linalg.norm(cg - added["CD"])),
        "CD-CE": float(np.linalg.norm(added["CD"] - added["CE"])),
        "CE-NZ": float(np.linalg.norm(added["CE"] - added["NZ"])),
    }
    if any(not 1.2 <= length <= 1.8 for length in bond_lengths.values()):
        raise ValueError(f"Implausible modeled LYS141 bond lengths: {bond_lengths}")
    for row in rows:
        if row["_atom_site.type_symbol"].upper() in {"H", "D"}:
            continue
        xyz = np.array([
            float(row[f"_atom_site.Cartn_{axis}"]) for axis in "xyz"
        ])
        is_target = row in target
        if not is_target:
            others.append(xyz)
        if row["_atom_site.group_PDB"] == "HETATM":
            ligand.append(xyz)
    new = np.array(list(added.values()))
    min_other = float(np.linalg.norm(new[:, None, :] - np.array(others)[None, :, :], axis=2).min())
    min_ligand = float(np.linalg.norm(new[:, None, :] - np.array(ligand)[None, :, :], axis=2).min())
    return {
        "modeled_bond_lengths_A": {key: round(value, 3) for key, value in bond_lengths.items()},
        "min_distance_to_other_residues_A": round(min_other, 3),
        "min_distance_to_ligand_A": round(min_ligand, 3),
        "clash_review_required": min(min_other, min_ligand) < 2.0,
    }


def write_repaired(restored_path: Path, output_path: Path, added: dict[str, np.ndarray]) -> dict:
    cif = MMCIF2Dict(str(restored_path))
    original = atom_rows(cif)
    target = target_rows(original)
    template = next(row for row in target if row["_atom_site.label_atom_id"] == "CG")
    geometry = distance_qc(original, added)
    target_indices = [i for i, row in enumerate(original) if row in target]
    if target_indices != list(range(target_indices[0], target_indices[-1] + 1)):
        raise ValueError("Existing LYS141 atoms are not contiguous in atom_site")
    insert_at = target_indices[-1] + 1
    new_rows = []
    for atom_name in ("CD", "CE", "NZ"):
        new = template.copy()
        new["_atom_site.type_symbol"] = atom_name[0]
        new["_atom_site.label_atom_id"] = atom_name
        if "_atom_site.auth_atom_id" in new:
            new["_atom_site.auth_atom_id"] = atom_name
        for axis, value in zip("xyz", added[atom_name], strict=True):
            new[f"_atom_site.Cartn_{axis}"] = f"{value:.3f}"
        new["_atom_site.occupancy"] = "1.00"
        new_rows.append(new)
    repaired = original[:insert_at] + new_rows + original[insert_at:]
    for atom_id, row in enumerate(repaired, start=1):
        row["_atom_site.id"] = str(atom_id)
    for key in [key for key in cif if key.startswith("_atom_site.")]:
        cif[key] = [row[key] for row in repaired]
    writer = MMCIFIO()
    writer.set_dict(cif)
    writer.save(str(output_path))

    final = atom_rows(MMCIF2Dict(str(output_path)))
    original_after = final[:insert_at] + final[insert_at + 3:]
    if len(final) != len(original) + 3 or any(
        {key: value for key, value in old.items() if key != "_atom_site.id"}
        != {key: value for key, value in new.items() if key != "_atom_site.id"}
        for old, new in zip(original, original_after, strict=True)
    ):
        output_path.unlink(missing_ok=True)
        raise ValueError("Existing atom_site values other than serial IDs changed")
    if {row["_atom_site.label_atom_id"] for row in target_rows(final)} != {
        "N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"
    }:
        output_path.unlink(missing_ok=True)
        raise ValueError("Final LYS141 atom inventory is incomplete")
    return geometry


def repair_one(pdb_id: str, root: Path, output_dir: Path) -> dict:
    raw = root / "raw" / f"{pdb_id}.cif"
    clean = root / "references" / f"{pdb_id}_clean_reference.cif"
    output = output_dir / f"{pdb_id}_lys141_repaired.cif"
    if not raw.is_file() or not clean.is_file():
        raise FileNotFoundError(f"Missing raw or clean reference for {pdb_id}")
    ensure_expected_input(clean)
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        protein_pdb = temp / f"{pdb_id}_protein_only.pdb"
        restored = temp / f"{pdb_id}_metadata_restored.cif"
        restore_metadata(raw, clean, restored, pdb_id)
        added = model_missing_atoms(clean, protein_pdb)
        geometry = write_repaired(restored, output, added)
    result = {
        "pdb_id": pdb_id,
        "input": str(clean),
        "input_sha256": digest(clean),
        "output": str(output),
        "output_sha256": digest(output),
        "added_atoms": sorted(MISSING_ATOMS),
        "existing_atom_coordinates_unchanged": True,
        "atom_site_ids_renumbered": True,
        **geometry,
    }
    try:
        from bioemu2 import System, map_cif_atom_order

        system = System.from_cif(output)
        result["system_status"] = "pass"
        x0 = map_cif_atom_order(system, output)
        result["mapping_status"] = "pass"
        result["n_atoms"] = x0.n_atoms
    except Exception:
        result["mapping_status"] = "fail"
        result["mapping_error"] = traceback.format_exc()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.input_root.resolve()
    output_dir = (args.output_dir or root / "repaired_3mxf_4zc9").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for pdb_id in PDB_IDS:
        try:
            result = repair_one(pdb_id, root, output_dir)
        except Exception:
            result = {"pdb_id": pdb_id, "status": "repair_failed", "error": traceback.format_exc()}
        results.append(result)
        print(f"{pdb_id}: {result.get('mapping_status', result.get('status'))}", flush=True)
    report = output_dir / "repair_report.json"
    report.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
