"""Build matched crystal starts and score BioEmu2 ternary ensembles."""
import argparse
import csv
import gzip
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from bioemu2 import System, save_frames
from bioemu2.structure.templates import _assign_mol_atom_names
import mdtraj as md
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdFMCS
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parent
CASES = ("7JTP_MS67_matched", "7JTP_MS67N", "5T35_MZ1", "6BN7_dBET23", "7JTP_MS67")
MODES = ("equilibrium", "structure", "crystal")
BONDS = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE,
         "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}


def reference(case):
    with gzip.open(ROOT / "input" / f"{case}.json.gz", "rt") as file:
        ref = json.load(file)
    for chain in ref["proteins"].values():
        chain["atoms"] = {int(i): atoms for i, atoms in chain["atoms"].items()}
        chain["numbering"] = {int(i): n for i, n in chain["numbering"].items()}
    return ref


def system(case):
    return System.from_yaml(ROOT / "input" / f"{case}.yaml")


def ccd(code):
    data = MMCIF2Dict(str(ROOT / f"{code}.cif"))
    graph = Chem.RWMol()
    names = []
    entries = zip(*(data[f"_chem_comp_atom.{key}"] for key in ("atom_id", "type_symbol", "charge")))
    for name, element, charge in entries:
        if element.upper() in {"H", "D"}:
            continue
        atom = Chem.Atom(element.capitalize())
        atom.SetFormalCharge(int(charge))
        graph.AddAtom(atom)
        names.append(name)
    indices = {name: i for i, name in enumerate(names)}
    entries = zip(*(data[f"_chem_comp_bond.{key}"] for key in
                    ("atom_id_1", "atom_id_2", "value_order")))
    for a, b, bond in entries:
        if a in indices and b in indices:
            graph.AddBond(indices[a], indices[b], BONDS[bond])
    mol = graph.GetMol()
    Chem.SanitizeMol(mol)
    canonical = next(s for kind, s in zip(data["_pdbx_chem_comp_descriptor.type"],
                                          data["_pdbx_chem_comp_descriptor.descriptor"])
                     if kind == "SMILES_CANONICAL")
    return mol, names, canonical


def proline_centers(mol):
    motif = Chem.MolFromSmarts("[C;R]1([O;H1])[C;R][C;R][N;R][C;R]1")
    matches = mol.GetSubstructMatches(motif)
    if len(matches) != 1:
        raise ValueError(f"Expected one hydroxyproline match, found {len(matches)}")
    c4, oxygen, c3, c2, nitrogen, c5 = matches[0]
    outside = [n.GetIdx() for n in mol.GetAtomWithIdx(c2).GetNeighbors()
               if n.GetIdx() not in (c3, nitrogen)]
    if len(outside) != 1:
        raise ValueError("Expected one exocyclic heavy group at proline C2")
    return (c4, oxygen, c3, c5), (c2, outside[0], c3, nitrogen)


def ligand_maps(case, ref):
    graph, names, canonical = ccd(ref["ligand_code"])
    mappings = []
    if case in {"7JTP_MS67_matched", "7JTP_MS67N"}:
        doc = yaml.safe_load((ROOT / "input" / f"{case}.yaml").read_text())
        ligand = Chem.MolFromSmiles(doc["entities"][-1]["smiles"])
        matched_active = Chem.Mol(ligand)
        if case == "7JTP_MS67N":
            for center, *_ in proline_centers(ligand):
                matched_active.GetAtomWithIdx(center).InvertChirality()
        active = Chem.MolFromSmiles(canonical)
        if Chem.MolToSmiles(matched_active) != Chem.MolToSmiles(active):
            raise ValueError(f"{case} stereochemistry does not match CCD X6M with the specified inversions")
        named = Chem.AddHs(ligand)
        _assign_mol_atom_names(named)
        pred_names = [named.GetAtomWithIdx(i).GetProp("name") for i in range(ligand.GetNumAtoms())]
        matches = graph.GetSubstructMatches(ligand, uniquify=False)
        for match in matches:
            mappings.append(dict(zip(pred_names, (names[j] for j in match))))
    else:
        for match in graph.GetSubstructMatches(graph, uniquify=False):
            mappings.append(dict(zip(names, (names[j] for j in match))))
    if not mappings or set(mappings[0].values()) != set(ref["ligand"]):
        raise ValueError(f"{case}: CCD and observed ligand atoms are not identical")
    return graph, names, mappings


def positions(topology):
    return {(a.residue.chain.chain_id, a.residue.resSeq, a.name): a.index for a in topology.atoms}


def by_chain(topology, chain):
    return {a.name: a.index for a in topology.atoms if a.residue.chain.chain_id == chain}


def load_trajectory(case, directory):
    top = system(case).topology
    xyz = md.formats.XTCTrajectoryFile(str(directory / "samples.xtc"))
    with xyz:
        coords = xyz.read()[0]
    data = MMCIF2Dict(str(directory / "topology.cif"))
    symbols = [v.upper() for v in data["_atom_site.type_symbol"]]
    names = data["_atom_site.label_atom_id"]
    if symbols != [a.element.symbol.upper() for a in top.atoms] or names != [a.name for a in top.atoms]:
        raise ValueError(f"Atom order does not match System for {directory}")
    return md.Trajectory(coords, top)


def fit(moving, target):
    cm, ct = moving.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((moving - cm).T @ (target - ct))
    rot = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    return rot, ct - cm @ rot


def rmsd(pred, ref):
    return float(np.sqrt(np.mean(np.sum((pred - ref) ** 2, axis=-1))))


def native_ligand(case, ref, graph, names):
    xyz = {name: np.asarray(coord) for name, coord in ref["ligand"].items()}
    if case != "7JTP_MS67N":
        return xyz
    for c, external, first, second in proline_centers(graph):
        center, substituent, a, b = (xyz[names[i]] for i in (c, external, first, second))
        normal = np.cross(a-center, b-center)
        normal /= np.linalg.norm(normal)
        vector = substituent - center
        projection = np.dot(vector, normal)
        if abs(projection) < 0.4:
            raise ValueError("Crystal hydroxyproline center is nearly planar")
        mirrored = vector - 2 * projection * normal
        rotation, _ = Rotation.align_vectors(mirrored[None, :], vector[None, :])
        bond = graph.GetBondBetweenAtoms(c, external)
        cut = Chem.FragmentOnBonds(graph, [bond.GetIdx()], addDummies=False)
        branch = next(component for component in Chem.GetMolFrags(cut) if external in component)
        if c in branch:
            raise ValueError("Hydroxyproline substituent must be connected by one bond")
        for i in branch:
            xyz[names[i]] = rotation.apply(xyz[names[i]] - center) + center
        if not np.isclose(np.dot(xyz[names[external]] - center, normal), -projection):
            raise ValueError("Inversion did not produce the opposite orientation")
    return xyz


def ligand_with_3d_chirality(graph, coords):
    mol = Chem.Mol(graph)
    conf = Chem.Conformer(len(coords))
    for i, coord in enumerate(coords):
        conf.SetAtomPosition(i, coord)
    mol.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def relaxed_inactive_ligand(ref, graph, names):
    """Relax the inverted VHL end against the frozen crystal receptor."""
    rough = native_ligand("7JTP_MS67N", ref, graph, names)
    pos = np.array([rough[name] for name in names])
    start = ligand_with_3d_chirality(graph, pos)
    expected = Chem.MolFromSmiles(yaml.safe_load(
        (ROOT / "input/7JTP_MS67N.yaml").read_text())["entities"][-1]["smiles"])
    if Chem.MolToSmiles(start) != Chem.MolToSmiles(expected):
        raise ValueError("3D inversion failed to recreate the specified MS67N stereochemistry")
    mol = Chem.AddHs(start, addCoords=True)
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    if props is None:
        raise ValueError("MS67N does not have complete MMFF94s atom parameters")
    explicit = mol.GetConformer().GetPositions()
    oh, c2 = proline_centers(graph)
    cut = Chem.FragmentOnBonds(graph, [graph.GetBondBetweenAtoms(*c2[:2]).GetIdx()], addDummies=False)
    branch = next(ids for ids in Chem.GetMolFrags(cut) if c2[1] in ids)
    flexible = set(branch) | set(oh) | set(c2)
    mobile = sorted(flexible | {neighbor.GetIdx() for i in flexible
                               for neighbor in mol.GetAtomWithIdx(i).GetNeighbors()
                               if neighbor.GetAtomicNum() == 1})
    heavy = sorted(flexible)
    branch_with_h = sorted(set(branch) | {neighbor.GetIdx() for i in branch
                                         for neighbor in mol.GetAtomWithIdx(i).GetNeighbors()
                                         if neighbor.GetAtomicNum() == 1})
    receptor = np.array([x for protein in ref["proteins"].values()
                         for atoms in protein["atoms"].values() for x in atoms.values()])
    receptor = receptor[cdist(receptor, explicit[heavy]).min(1) <= 12.]
    fixed_end = sorted(flexible - set(branch) - {oh[1]})
    candidates = []
    axis_origin, axis_tip = explicit[list(c2[:2])]
    axis = axis_tip - axis_origin
    axis /= np.linalg.norm(axis)
    for angle in (0, 60, 120, 180, 240, 300):
        xyz = explicit.copy()
        xyz[branch_with_h] = Rotation.from_rotvec(np.deg2rad(angle) * axis).apply(
            explicit[branch_with_h] - axis_origin) + axis_origin
        conf = mol.GetConformer()
        for i, coord in enumerate(xyz):
            conf.SetAtomPosition(i, coord)
        forcefield = AllChem.MMFFGetMoleculeForceField(mol, props, nonBondedThresh=100.0)

        def loss(variables):
            xyz[mobile] = variables.reshape(-1, 3)
            coords = tuple(xyz.ravel())
            value = forcefield.CalcEnergy(coords)
            gradient = np.asarray(forcefield.CalcGrad(coords)).reshape(-1, 3)
            diff = xyz[heavy, None, :] - receptor[None, :, :]
            distance = np.maximum(np.linalg.norm(diff, axis=2), 1e-6)
            overlap = np.maximum(2.8 - distance, 0)
            displacement = xyz[fixed_end] - explicit[fixed_end]
            value += 40 * np.sum(overlap ** 2) + 6 * np.sum(displacement ** 2)
            gradient[heavy] -= (80 * overlap[:, :, None] * diff / distance[:, :, None]).sum(1)
            gradient[fixed_end] += 12 * displacement
            return value, gradient[mobile].ravel()

        result = minimize(loss, xyz[mobile].ravel(), jac=True, method="L-BFGS-B",
                          options={"maxiter": 350, "ftol": 1e-7})
        xyz[mobile] = result.x.reshape(-1, 3)
        trial = xyz[:len(names)].copy()
        actual = ligand_with_3d_chirality(graph, trial)
        if Chem.MolToSmiles(actual) == Chem.MolToSmiles(expected):
            candidates.append((result.fun, trial))
    if not candidates:
        raise ValueError("No relaxed MS67N start retained all six stipulated stereocenters")
    _, best = min(candidates, key=lambda candidate: candidate[0])
    return dict(zip(names, best))


def fill_atoms(frame, atoms, keys):
    """Fit missing side chains locally and complete loops using flanking Cα atoms."""
    filled = {}
    residues = sorted(atoms)
    missing_residues = sorted({i for i, _ in keys} - set(residues))
    anchors = {}
    for _, group in itertools.groupby(enumerate(missing_residues), key=lambda pair: pair[1]-pair[0]):
        loop = [i for _, i in group]
        left = [i for i in residues if i < loop[0]][-3:]
        right = [i for i in residues if i > loop[-1]][:3]
        for i in loop:
            anchors[i] = [(j, "CA") for j in left + right if "CA" in atoms[j]]
    for i, name in keys:
        if name in atoms.get(i, {}):
            filled[i, name] = atoms[i][name]
            continue
        if i not in anchors:
            local = [(i, n) for n in ("N", "CA", "C", "CB") if n in atoms.get(i, {}) and (i, n) in frame]
            if len(local) < 3:
                local = [(j, "CA") for j in sorted(residues, key=lambda j: abs(j-i))
                         if (j, "CA") in frame and "CA" in atoms[j]][:6]
            anchors[i] = local
        local = anchors[i]
        if len(local) < 3:
            raise ValueError(f"Too few crystallographic anchors for residue {i}")
        rot, shift = fit(np.asarray([frame[k] for k in local]),
                         np.asarray([atoms[j][n] for j, n in local]))
        filled[i, name] = frame[i, name] @ rot + shift
    return filled


def preplace(case, out, count):
    ref = reference(case)
    graph, names, maps = ligand_maps(case, ref)
    active_case = "7JTP_MS67_matched" if case == "7JTP_MS67N" else case
    source = load_trajectory(active_case, ROOT / "runs/equilibrium" / active_case / "generated")
    top = system(case).topology
    coords = np.empty((count, top.n_atoms, 3))
    source_keys, dest_keys = positions(source.topology), positions(top)
    for chain, data in ref["proteins"].items():
        keys = {(i, n): idx for (c, i, n), idx in dest_keys.items() if c == chain}
        for k in range(count):
            frame = {key: source.xyz[k, source_keys[(chain, *key)]] * 10 for key in keys}
            filled = fill_atoms(frame, data["atoms"], keys)
            for key, idx in keys.items():
                coords[k, idx] = filled[key]
    ligand = (relaxed_inactive_ligand(ref, graph, names) if case == "7JTP_MS67N"
              else native_ligand(case, ref, graph, names))
    for name, idx in by_chain(top, "L").items():
        coords[:, idx] = ligand[maps[0][name]]
    for ion, atoms in ref["ions"].items():
        for name, idx in by_chain(top, ion).items():
            coords[:, idx] = atoms[name]
    save_frames(md.Trajectory(coords / 10.0, top), out)
    start_ligand = np.asarray([ligand[n] for n in names])
    diagnostic = {}
    for chain in "AB":
        protein = np.array([x for atoms in ref["proteins"][chain]["atoms"].values() for x in atoms.values()])
        distances = cdist(start_ligand, protein).min(1)
        diagnostic[chain] = dict(minimum_A=round(float(distances.min()), 3),
                                 ligand_atoms_closer_than_2A=int((distances < 2).sum()))
    (out / "preplacement.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
    print("Reference crystal mapping complete", case, count, top.n_atoms)


def pdb_entry(serial, atom, chain, num, residue, coord):
    x, y, z = coord
    return (f"ATOM  {serial:5d} {atom:>4} {residue:3} {chain}{num:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {atom[0]:>2}\n")


def write_pdb(path, entries):
    with path.open("w") as file:
        for serial, (chain, num, residue, name, coord) in enumerate(entries, 1):
            file.write(pdb_entry(serial, name, chain, num, residue, coord))
        file.write("END\n")


def dockq(model_path, native_path):
    json_path = model_path.with_suffix(".json")
    result = subprocess.run(
        [os.environ["DOCKQ"], str(model_path), str(native_path), "--mapping", "AB:AB",
         "--no_align", "--n_cpu", "1", "--json", str(json_path)],
        check=False, capture_output=True, text=True,
    )
    if result.returncode or not json_path.is_file():
        raise RuntimeError(f"DockQ failed: {result.stdout}\n{result.stderr}")
    output = json.loads(json_path.read_text())
    return float(output["best_result"]["AB"]["DockQ"])


def contacts(distances, residues_a, residues_b, cutoff):
    ia, ib = np.nonzero(distances <= cutoff)
    return set(zip(residues_a[ia], residues_b[ib]))


def jq1_core(code, graph, names):
    jq1, _, _ = ccd("JQ1")
    mcs = rdFMCS.FindMCS([graph, jq1], bondCompare=rdFMCS.BondCompare.CompareAny,
                        ringMatchesRingOnly=True, completeRingsOnly=True, timeout=15)
    query = Chem.MolFromSmarts(mcs.smartsString)
    matches = graph.GetSubstructMatches(query)
    if mcs.canceled or mcs.numAtoms < 23 or len(matches) != 1:
        raise ValueError(f"Uncertain JQ1 core mapping for {code}: {mcs.numAtoms} atoms, {len(matches)} matches")
    return [names[i] for i in matches[0]]


def pocket_data(protein, ligand):
    residues = np.array([i for i, atom_data in protein.items() for _ in atom_data])
    xyz = np.asarray([x for atom_data in protein.values() for x in atom_data.values()])
    nearby = set(residues[cdist(xyz, ligand).min(1) <= 8])
    return [i for i in sorted(nearby) if "CA" in protein[i]]


def score_stage(case, mode, stage, directory, ref, ligand_graph, ligand_names, maps):
    traj = load_trajectory(case, directory)
    top = traj.topology
    keys = positions(top)
    ligand_indices = by_chain(top, "L")
    ab_atoms = {c: [a for a in top.atoms if a.residue.chain.chain_id == c] for c in "AB"}
    pidx = {c: [a.index for a in atoms] for c, atoms in ab_atoms.items()}
    pres = {c: np.array([a.residue.resSeq for a in atoms]) for c, atoms in ab_atoms.items()}
    native_atoms = {c: [(i, name, xyz) for i, atoms in ref["proteins"][c]["atoms"].items()
                         for name, xyz in atoms.items() if (c, i, name) in keys]
                    for c in "AB"}
    native_xyz = {c: np.array([x for _, _, x in atoms]) for c, atoms in native_atoms.items()}
    native_idx = {c: [keys[c, i, n] for i, n, _ in atoms] for c, atoms in native_atoms.items()}
    native_res = {c: np.array([i for i, _, _ in atoms]) for c, atoms in native_atoms.items()}
    native_contacts = contacts(cdist(native_xyz["A"], native_xyz["B"]),
                               native_res["A"], native_res["B"], 5)
    ref_lig = ref["ligand"]
    core = jq1_core(ref["ligand_code"], ligand_graph, ligand_names) if not case.startswith("7JTP") else list(ref_lig)
    core_ref = np.array([ref_lig[n] for n in core])
    core_maps = [[ligand_indices[next(p for p, r in mapping.items() if r == n)] for n in core]
                 for mapping in maps]
    pocket = pocket_data(ref["proteins"]["A"]["atoms"], core_ref)
    ca_idx = [keys["A", i, "CA"] for i in pocket]
    ca_ref = np.array([ref["proteins"]["A"]["atoms"][i]["CA"] for i in pocket])
    salt = {}
    salt_native = {}
    for asp, arg in [(172, 107), (172, 108)] if case.startswith("7JTP") else []:
        ai = next(i for i, n in ref["proteins"]["A"]["numbering"].items() if n == asp)
        bi = next(i for i, n in ref["proteins"]["B"]["numbering"].items() if n == arg)
        a_names, b_names = ("OD1", "OD2"), ("NE", "NH1", "NH2")
        salt[arg] = ([keys["A", ai, a] for a in a_names], [keys["B", bi, a] for a in b_names])
        salt_native[arg] = float(cdist(
            [ref["proteins"]["A"]["atoms"][ai][a] for a in a_names],
            [ref["proteins"]["B"]["atoms"][bi][a] for a in b_names],
        ).min())
    reference_ligand = np.array([ref_lig[maps[0][name]] for name in ligand_indices])
    native_lp = cdist(reference_ligand, native_xyz["A"]).min(1) <= 4.5
    native_le = cdist(reference_ligand, native_xyz["B"]).min(1) <= 4.5
    ref_poi_contacts = contacts(cdist(native_xyz["A"], reference_ligand),
                                native_res["A"], np.arange(len(reference_ligand)), 4.5)
    ref_e3_contacts = contacts(cdist(native_xyz["B"], reference_ligand),
                               native_res["B"], np.arange(len(reference_ligand)), 4.5)
    ligand_order = list(ligand_indices.values())
    physicality_file = directory / "physicality.json"
    physicality = json.loads(physicality_file.read_text()) if physicality_file.is_file() else []
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        model_path, native_path = Path(temp) / "model.pdb", Path(temp) / "native.pdb"
        write_pdb(native_path, [(c, i, top.atom(keys[c, i, n]).residue.name, n, x)
                                for c, atoms in native_atoms.items() for i, n, x in atoms])
        for k, coord in enumerate(traj.xyz * 10):
            write_pdb(model_path, [(a.residue.chain.chain_id, a.residue.resSeq,
                                   a.residue.name, a.name, coord[a.index])
                                  for c in "AB" for a in ab_atoms[c]])
            dockq_score = dockq(model_path, native_path)
            ppi = cdist(coord[pidx["A"]], coord[pidx["B"]])
            match_ppi = cdist(coord[native_idx["A"]], coord[native_idx["B"]])
            obs_contacts = contacts(match_ppi, native_res["A"], native_res["B"], 5)
            engaged = contacts(ppi, pres["A"], pres["B"], 5)
            rot, shift = fit(coord[ca_idx], ca_ref)
            ligand_rmsd = min(rmsd(coord[ix] @ rot + shift, core_ref) for ix in core_maps)
            lp_dist = cdist(coord[pidx["A"]], coord[ligand_order])
            le_dist = cdist(coord[pidx["B"]], coord[ligand_order])
            ligand_poi, ligand_e3 = lp_dist.min(0), le_dist.min(0)
            ligand_labels = np.arange(len(ligand_order))
            poi_contacts = contacts(lp_dist, pres["A"], ligand_labels, 4.5)
            e3_contacts = contacts(le_dist, pres["B"], ligand_labels, 4.5)
            rows.append(dict(
                case=case, mode=mode, stage=stage, frame=k, dockq=dockq_score,
                ligand_rmsd_A=ligand_rmsd, ligand_rmsd_atom_count=len(core),
                interface_contacts=len(engaged), ref_interface_contacts=len(native_contacts),
                interface_contact_recall=len(obs_contacts & native_contacts) / len(native_contacts),
                interface_contact_jaccard=len(obs_contacts & native_contacts) / len(obs_contacts | native_contacts),
                poi_e3_min_A=ppi.min(), ligand_poi_min_A=ligand_poi.min(), ligand_e3_min_A=ligand_e3.min(),
                ligand_poi_contact_recall=(ligand_poi[native_lp] <= 4.5).mean(),
                ligand_e3_contact_recall=(ligand_e3[native_le] <= 4.5).mean(),
                ligand_poi_native_pair_recall=len(poi_contacts & ref_poi_contacts) / len(ref_poi_contacts),
                ligand_e3_native_pair_recall=len(e3_contacts & ref_e3_contacts) / len(ref_e3_contacts),
                ligand_poi_clashes=int((ligand_poi < 2).sum()),
                ligand_e3_clashes=int((ligand_e3 < 2).sum()),
                d172_r107_A=cdist(coord[salt[107][0]], coord[salt[107][1]]).min() if salt else None,
                d172_r108_A=cdist(coord[salt[108][0]], coord[salt[108][1]]).min() if salt else None,
                physicality=physicality[k]["status"] if isinstance(physicality, list) and physicality else None,
            ))
    return rows, core, native_contacts, salt_native


def save_table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(out):
    out.mkdir(parents=True, exist_ok=True)
    rows, summary, definitions = [], [], {}
    for case in CASES:
        ref = reference(case)
        graph, names, maps = ligand_maps(case, ref)
        for mode in MODES:
            for dirpath in sorted((ROOT / "runs" / mode / case).glob("*")):
                if not (dirpath / "samples.xtc").is_file():
                    continue
                group, core, native_contacts, salt = score_stage(
                    case, mode, dirpath.name, dirpath, ref, graph, names, maps)
                definitions[case] = dict(pdb=ref["pdb"], rmsd_reference_atoms=core,
                                         crystal_interface_contacts=len(native_contacts),
                                         d172_reference_distances_A=salt)
                rows.extend(group)
                medians = {f"{key}_median": round(float(np.median([r[key] for r in group])), 3)
                           if group[0][key] is not None else None for key in (
                               "dockq", "ligand_rmsd_A", "interface_contacts", "interface_contact_recall",
                               "interface_contact_jaccard", "ligand_poi_contact_recall",
                               "ligand_e3_contact_recall", "ligand_poi_native_pair_recall",
                               "ligand_e3_native_pair_recall", "poi_e3_min_A",
                               "d172_r107_A", "d172_r108_A")}
                summary.append(dict(
                    case=case, mode=mode, stage=dirpath.name, n=len(group),
                    dockq_gt_0p49=sum(r["dockq"] > .49 for r in group),
                    jQ1_lt2_A=sum(r["ligand_rmsd_A"] < 2 for r in group) if not salt else None,
                    brd4_both_thresholds=sum(r["dockq"] > .49 and r["ligand_rmsd_A"] < 2 for r in group)
                    if not salt else None,
                    d172_r107_le3p5_A=sum(r["d172_r107_A"] <= 3.5 for r in group) if salt else None,
                    d172_r108_le3p5_A=sum(r["d172_r108_A"] <= 3.5 for r in group) if salt else None,
                    d172_r107_within_crystal_plus_0p5_A=sum(r["d172_r107_A"] <= salt[107] + .5 for r in group)
                    if salt else None,
                    d172_r108_within_crystal_plus_0p5_A=sum(r["d172_r108_A"] <= salt[108] + .5 for r in group)
                    if salt else None,
                    no_interface_contacts=sum(r["interface_contacts"] == 0 for r in group),
                    physicality_pass=sum(r["physicality"] == "passed" for r in group)
                    if group[0]["physicality"] is not None else None,
                    ligand_e3_clash_frames=sum(r["ligand_e3_clashes"] > 0 for r in group),
                    **medians,
                ))
                print(case, mode, dirpath.name, len(group), medians["dockq_median"], flush=True)
    if not rows:
        raise ValueError("No stages available to score")
    save_table(out / "per_frame.csv", rows)
    save_table(out / "summary.csv", summary)
    indexed = {(r["case"], r["mode"], r["stage"]): r for r in summary}
    comparison = []
    for pos in summary:
        if pos["case"] != "7JTP_MS67_matched":
            continue
        neg = indexed.get(("7JTP_MS67N", pos["mode"], pos["stage"]))
        if neg is None:
            continue
        pair = dict(mode=pos["mode"], stage=pos["stage"], MS67_n=pos["n"], MS67N_n=neg["n"])
        for key in ("dockq_gt_0p49", "dockq_median", "no_interface_contacts",
                    "interface_contact_recall_median", "ligand_poi_native_pair_recall_median",
                    "ligand_e3_native_pair_recall_median", "d172_r107_le3p5_A",
                    "d172_r108_le3p5_A", "d172_r107_within_crystal_plus_0p5_A",
                    "d172_r108_within_crystal_plus_0p5_A"):
            pair[f"MS67_{key}"], pair[f"MS67N_{key}"] = pos[key], neg[key]
        comparison.append(pair)
    if comparison:
        save_table(out / "ms67_control_comparison.csv", comparison)
    (out / "definitions.json").write_text(json.dumps(definitions, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("preplace")
    start.add_argument("case", choices=CASES)
    start.add_argument("--out", type=Path, required=True)
    start.add_argument("--count", type=int, required=True)
    scorer = sub.add_parser("score")
    scorer.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.action == "preplace":
        preplace(args.case, args.out, args.count)
    else:
        score(args.out)
