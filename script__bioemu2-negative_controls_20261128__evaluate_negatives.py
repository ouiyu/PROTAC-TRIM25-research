#!/usr/bin/env python3
"""Measure pocket localization and contact changes for matched BioEmu2 controls."""

import csv
import json
from pathlib import Path

import mdtraj as md
import numpy as np
import yaml

from make_preplaced import read_atoms, select, ca_map, fit, smiles_to_ccd_names


ROOT = Path('/root/bioemu2')
OUT = ROOT / 'outputs/negative_controls_20261128'
CONFIG = {
    'BRD4_minusJQ1': ('3MXF', 'A', 'B', 'JQ1', 'near'),
    'BRD4_VHL1': ('3MXF', 'A', 'B', 'JQ1', 'far'),
    'WDR5_JQ1': ('4QL1', 'A', 'C', '35Q', 'far'),
    'VHL_MS67N': ('7JTP', 'C', 'F', 'X6M', 'near_core'),
    'VHL_MS67': ('7JTP', 'C', 'F', 'X6M', 'positive_core'),
    'BRD4_JQ1': ('3MXF', 'A', 'B', 'JQ1', 'positive'),
    'WDR5_OICR': ('4QL1', 'A', 'C', '35Q', 'positive'),
}
REF = {
    '3MXF': ROOT / 'T1_preparation/references/3MXF_clean_reference.cif',
    '4QL1': ROOT / 'binary_positive_20261128/raw/4QL1.cif',
    '7JTP': ROOT / 'negative_controls_20261128/raw/7JTP.cif',
}


def atom_distance_to_set(x, y):
    return np.sqrt(np.min(np.sum((x[:, None] - y[None]) ** 2, axis=2), axis=1))


def contact_set(data, xyz, protein_idx, ligand_idx, threshold=4.5):
    distances = atom_distance_to_set(xyz[protein_idx], xyz[ligand_idx])
    return {int(data['label_seq_id'][i]) for i, d in zip(protein_idx, distances) if d <= threshold}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def load_traj(path, topology):
    return md.load_xtc(str(path), top=str(topology))


def source_paths(name):
    if name == 'BRD4_JQ1':
        source = ROOT / 'outputs/T1_C0/3MXF'
    elif name == 'WDR5_OICR':
        source = ROOT / 'outputs/binary_positive_20261128/4QL1_generated_v2'
    else:
        source = OUT / f'{name}_generated'
    if name in ('BRD4_JQ1', 'WDR5_OICR'):
        start = source / 'samples.xtc'
    elif name in ('BRD4_VHL1', 'WDR5_JQ1'):
        start = OUT / f'{name}_preplaced_refined/preplaced.xtc'
    else:
        start = OUT / f'{name}_preplaced/preplaced.xtc'
    return source, start


def ligand_mapping(name, pred, ref, ref_lchain, code):
    pred_by_name = {pred['label_atom_id'][i]: i for i in select(pred, 'B')}
    ref_by_name = {ref['label_atom_id'][i]: i for i in select(ref, ref_lchain)
                   if ref['label_comp_id'][i] == code}
    if name in ('BRD4_VHL1', 'WDR5_JQ1'):
        return [], []
    if name in ('BRD4_minusJQ1', 'VHL_MS67N'):
        system = yaml.safe_load((ROOT / 'negative_controls_20261128/systems' / f'{name}.yaml').read_text())
        smiles = system['entities'][1]['smiles']
        by_name = smiles_to_ccd_names(smiles, ROOT / 'negative_controls_20261128/raw' / f'{code}_ccd.cif')
    else:
        by_name = {n: n for n in pred_by_name}
    pairs = [(pred_by_name[n], ref_by_name[r]) for n, r in by_name.items()
             if n in pred_by_name and r in ref_by_name]
    if len(pairs) < 8:
        raise ValueError(f'{name}: only {len(pairs)} mapped atoms')
    return [p for p, _ in pairs], [r for _, r in pairs]


def evaluate(name):
    ref_id, pchain, lchain, code, kind = CONFIG[name]
    ref = read_atoms(REF[ref_id])
    source, start_file = source_paths(name)
    topology = source / 'topology.cif'
    pred = read_atoms(topology)
    rp, pp = select(ref, pchain), select(pred, 'A')
    rl, pl = select(ref, lchain), select(pred, 'B')
    map_pred, map_ref = ligand_mapping(name, pred, ref, lchain, code)
    if kind.endswith('core'):
        core = set(i for i, d in zip(rl, atom_distance_to_set(ref['xyz'][rl], ref['xyz'][rp])) if d <= 5)
        map_pairs = [(p, r) for p, r in zip(map_pred, map_ref) if r in core]
        map_pred, map_ref = [p for p, _ in map_pairs], [r for _, r in map_pairs]
        ref_ligand = list(core)
        pred_ligand = map_pred
    else:
        ref_ligand, pred_ligand = rl, pl
    if len(ref_ligand) < 8 or len(pred_ligand) < 8:
        raise ValueError(f'{name}: too few ligand atoms')
    pocket = {int(ref['label_seq_id'][i]) for i, d in zip(rp, atom_distance_to_set(ref['xyz'][rp], ref['xyz'][ref_ligand])) if d <= 8}
    rc, pc = ca_map(ref, pchain), ca_map(pred, 'A')
    shared = sorted(pocket & rc.keys() & pc.keys())
    if len(shared) < 3:
        raise ValueError(f'{name}: only {len(shared)} shared pocket residues')
    rca, pca = [rc[i] for i in shared], [pc[i] for i in shared]
    ref_contacts = contact_set(ref, ref['xyz'], rp, ref_ligand)
    ref_center = ref['xyz'][ref_ligand].mean(0)
    generated = load_traj(source / 'samples.xtc', topology)
    starting = load_traj(start_file, topology)
    if generated.n_frames != 32 or starting.n_frames != 32:
        raise ValueError(f'{name}: expected 32 frames')
    stages = [('generated', generated), ('preplaced', starting)]
    for lag in (10, 100):
        output = OUT / f'{name}_prop{lag}ns/samples.xtc'
        if output.exists():
            stages.append((f'{lag}ns', load_traj(output, topology)))
    start_contacts = []
    start_centers = []
    start_clashes = []
    for f in range(32):
        x = np.asarray(starting.xyz[f]) * 10
        rot, trans = fit(x[pca], ref['xyz'][rca])
        start_centers.append((x[pred_ligand] @ rot + trans).mean(0))
        start_contacts.append(contact_set(pred, x, pp, pred_ligand))
        start_clashes.append(float(atom_distance_to_set(x[pl], x[pp]).min()) < 2)
    rows = []
    for stage, traj in stages:
        if traj.n_frames != 32 or traj.n_atoms != len(pred['xyz']):
            raise ValueError(f'{name}/{stage}: trajectory shape mismatch')
        for f in range(32):
            x = np.asarray(traj.xyz[f]) * 10
            rot, trans = fit(x[pca], ref['xyz'][rca])
            aligned = x @ rot + trans
            contacts = contact_set(pred, x, pp, pred_ligand)
            center = aligned[pred_ligand].mean(0)
            min_d = float(atom_distance_to_set(x[pl], x[pp]).min())
            row = {
                'target': name, 'type': kind, 'stage': stage, 'frame': f,
                'ref_contact_count': len(ref_contacts), 'contact_count': len(contacts),
                'ref_contact_recall': len(ref_contacts & contacts) / len(ref_contacts),
                'ref_contact_jaccard': jaccard(ref_contacts, contacts),
                'start_contact_retention': len(start_contacts[f] & contacts) / len(start_contacts[f]) if start_contacts[f] else None,
                'start_contact_jaccard': jaccard(start_contacts[f], contacts),
                'centroid_distance_to_ref_A': float(np.linalg.norm(center - ref_center)),
                'centroid_shift_from_start_A': float(np.linalg.norm(center - start_centers[f])),
                'protein_ligand_min_A': min_d,
                'clash_lt2_A': min_d < 2,
                'start_clash_lt2_A': start_clashes[f],
                'pocket_ca_count': len(shared),
            }
            if map_pred:
                row['mapped_ligand_rmsd_A'] = float(np.sqrt(np.mean(np.sum((aligned[map_pred] - ref['xyz'][map_ref]) ** 2, axis=1))))
            rows.append(row)
    return rows


def main():
    rows = []
    for name in CONFIG:
        rows.extend(evaluate(name))
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / 'negative_pose_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for name in CONFIG:
        for stage in ('generated', 'preplaced', '10ns', '100ns'):
            group = [r for r in rows if r['target'] == name and r['stage'] == stage]
            if not group:
                continue
            summary[f'{name}_{stage}'] = {
                'n': len(group),
                'ref_contact_jaccard_median': round(float(np.median([r['ref_contact_jaccard'] for r in group])), 3),
                'ref_contact_recall_median': round(float(np.median([r['ref_contact_recall'] for r in group])), 3),
                'start_contact_retention_median': round(float(np.median([r['start_contact_retention'] for r in group if r['start_contact_retention'] is not None])), 3),
                'centroid_distance_to_ref_median_A': round(float(np.median([r['centroid_distance_to_ref_A'] for r in group])), 2),
                'centroid_shift_from_start_median_A': round(float(np.median([r['centroid_shift_from_start_A'] for r in group])), 2),
                'centroid_shift_ge5_A': sum(r['centroid_shift_from_start_A'] >= 5 for r in group),
                'pocket_location_count': sum(r['ref_contact_recall'] >= .5 and r['centroid_distance_to_ref_A'] <= 5 for r in group),
                'clash_lt2_A_count': sum(r['clash_lt2_A'] for r in group),
            }
            if 'mapped_ligand_rmsd_A' in group[0]:
                summary[f'{name}_{stage}']['mapped_ligand_rmsd_median_A'] = round(float(np.median([r['mapped_ligand_rmsd_A'] for r in group])), 2)
    (OUT / 'negative_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
