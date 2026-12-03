"""Check five cleaned T1 structures with the actual BioEmu2 import/mapping API.

Run on a machine with BioEmu2 installed:

    cd /root/bioemu2
    python T1_preparation/check_bioemu2_compatibility.py

The script does not rerun cleaning, repair missing atoms, load model weights, or
use a GPU. It first tests each existing clean reference. Because the current
clean CIF files lost metadata required by System.from_cif(), it then creates a
metadata-restored copy from the matching raw CIF and tests that copy as well.
The original files are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from collections import defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.mmcifio import MMCIFIO


PDB_IDS = ("3MXF", "4ZC9", "6W74", "6GFY", "8Y59")


def values(data: dict, key: str) -> list[str]:
    value = data[key]
    return value if isinstance(value, list) else [value]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_empty_metadata(data: dict) -> list[str]:
    """Write missing metadata as CIF '?' instead of an invalid empty token."""
    changed = []
    for key, value in data.items():
        if key == "data_":
            continue
        items = value if isinstance(value, list) else [value]
        if "" not in items:
            continue
        if key.startswith("_atom_site."):
            raise ValueError(f"Empty atom-site field cannot be normalized safely: {key}")
        data[key] = ["?" if item == "" else item for item in items]
        changed.append(key)
    return changed


def observed_missing_residues(data: dict) -> dict[str, list[int]]:
    full: dict[str, set[int]] = defaultdict(set)
    for entity, number in zip(
        values(data, "_entity_poly_seq.entity_id"),
        values(data, "_entity_poly_seq.num"),
        strict=True,
    ):
        full[entity].add(int(number))
    present: dict[tuple[str, str], set[int]] = defaultdict(set)
    for chain, entity, number in zip(
        values(data, "_atom_site.label_asym_id"),
        values(data, "_atom_site.label_entity_id"),
        values(data, "_atom_site.label_seq_id"),
        strict=True,
    ):
        if entity in full and number not in (".", "?"):
            present[(chain, entity)].add(int(number))
    return {
        chain: sorted(full[entity] - positions)
        for (chain, entity), positions in present.items()
    }


def restore_metadata(raw_path: Path, clean_path: Path, output_path: Path, pdb_id: str) -> dict:
    """Add only required sequence/ligand metadata; preserve every atom_site value."""
    raw = MMCIF2Dict(str(raw_path))
    clean = MMCIF2Dict(str(clean_path))
    raw_sequences = {
        entity: ("".join(canonical.split()), "".join(unexpanded.split()))
        for entity, canonical, unexpanded in zip(
            values(raw, "_entity_poly.entity_id"),
            values(raw, "_entity_poly.pdbx_seq_one_letter_code_can"),
            values(raw, "_entity_poly.pdbx_seq_one_letter_code"),
            strict=True,
        )
    }
    clean_entities = values(clean, "_entity_poly.entity_id")
    clean_sequences = values(clean, "_entity_poly.pdbx_seq_one_letter_code")
    for entity, sequence in zip(clean_entities, clean_sequences, strict=True):
        if entity not in raw_sequences or "".join(sequence.split()) != raw_sequences[entity][1]:
            raise ValueError(f"{pdb_id}: cleaned entity {entity} sequence differs from raw CIF")
    clean["_entity_poly.pdbx_seq_one_letter_code_can"] = [
        raw_sequences[entity][0] for entity in clean_entities
    ]

    raw_ligands = dict(
        zip(
            values(raw, "_pdbx_entity_nonpoly.entity_id"),
            values(raw, "_pdbx_entity_nonpoly.comp_id"),
            strict=True,
        )
    )
    retained = sorted(
        set(values(clean, "_atom_site.label_entity_id")) - set(clean_entities), key=int
    )
    for entity in retained:
        if entity not in raw_ligands:
            raise ValueError(f"{pdb_id}: retained non-polymer entity {entity} absent in raw CIF")
        observed = {
            residue
            for item_entity, residue in zip(
                values(clean, "_atom_site.label_entity_id"),
                values(clean, "_atom_site.label_comp_id"),
                strict=True,
            )
            if item_entity == entity
        }
        if observed != {raw_ligands[entity]}:
            raise ValueError(f"{pdb_id}: retained entity {entity} CCD mismatch: {observed}")
    clean["_pdbx_entity_nonpoly.entity_id"] = retained
    clean["_pdbx_entity_nonpoly.comp_id"] = [raw_ligands[entity] for entity in retained]
    clean["data_"] = pdb_id
    clean["_entry.id"] = [pdb_id]
    normalized_fields = normalize_empty_metadata(clean)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = MMCIFIO()
    writer.set_dict(clean)
    writer.save(str(output_path))
    restored = MMCIF2Dict(str(output_path))
    before = {key: value for key, value in MMCIF2Dict(str(clean_path)).items() if key.startswith("_atom_site.")}
    after = {key: value for key, value in restored.items() if key.startswith("_atom_site.")}
    if before != after:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"{pdb_id}: atom_site changed during metadata restoration")
    return {
        "clean_sha256": digest(clean_path),
        "metadata_restored_sha256": digest(output_path),
        "retained_ligands": {entity: raw_ligands[entity] for entity in retained},
        "normalized_empty_metadata_fields": normalized_fields,
        "missing_whole_residue_label_positions": observed_missing_residues(restored),
        "atom_site_unchanged": True,
    }


def check_with_bioemu2(cif_path: Path, system_class, mapper) -> dict:
    result: dict = {"path": str(cif_path)}
    try:
        system = system_class.from_cif(cif_path)
        result["system_status"] = "pass"
        result["chains"] = system.chain_ids
    except Exception:
        result["system_status"] = "fail"
        result["system_error"] = traceback.format_exc()
        return result
    try:
        x0 = mapper(system, cif_path)
        result["mapping_status"] = "pass"
        result["n_atoms"] = x0.n_atoms
        result["n_frames"] = x0.n_frames
    except Exception:
        result["mapping_status"] = "fail"
        result["mapping_error"] = traceback.format_exc()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root", type=Path, default=Path(__file__).resolve().parent,
        help="T1_preparation folder containing raw/ and references/",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Folder for metadata-restored CIFs and JSON report",
    )
    args = parser.parse_args()
    root = args.input_root.resolve()
    output = (args.output_dir or root / "compatibility").resolve()

    from bioemu2 import System, map_cif_atom_order

    results = []
    for pdb_id in PDB_IDS:
        raw = root / "raw" / f"{pdb_id}.cif"
        clean = root / "references" / f"{pdb_id}_clean_reference.cif"
        restored = output / f"{pdb_id}_metadata_restored.cif"
        if not raw.is_file() or not clean.is_file():
            raise FileNotFoundError(f"Missing input for {pdb_id}: {raw} or {clean}")
        entry: dict = {"pdb_id": pdb_id}
        entry["clean_reference"] = check_with_bioemu2(clean, System, map_cif_atom_order)
        try:
            entry["metadata_repair"] = restore_metadata(raw, clean, restored, pdb_id)
            entry["metadata_restored"] = check_with_bioemu2(restored, System, map_cif_atom_order)
        except Exception:
            entry["metadata_repair_error"] = traceback.format_exc()
        results.append(entry)
        clean_status = entry["clean_reference"]["system_status"]
        restored_result = entry.get("metadata_restored", {})
        restored_status = restored_result.get("system_status", "not_checked")
        mapping_status = restored_result.get("mapping_status", "not_checked")
        print(
            f"{pdb_id}: clean System={clean_status}; "
            f"restored System={restored_status}; restored mapping={mapping_status}",
            flush=True,
        )

    output.mkdir(parents=True, exist_ok=True)
    report = output / "bioemu2_compatibility_report.json"
    report.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Detailed errors: {report}")


if __name__ == "__main__":
    main()
