#!/usr/bin/env python3
"""Write an x0 topology whose atom identities exactly match the BioEmu2 system."""
import argparse
from pathlib import Path

import mdtraj as md
from bioemu2.data_interface.system import System


def signature(top):
    return [(a.name, a.element.symbol, a.residue.name, a.residue.chain.index)
            for a in top.atoms]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('target')
    args = parser.parse_args()
    root = Path('/root/bioemu2')
    source = root / 'outputs/negative_controls_20261128' / f'{args.target}_generated'
    system = System.from_yaml(root / 'negative_controls_20261128/systems' / f'{args.target}.yaml')
    traj = md.load(str(source / 'topology.cif'))
    actual, expected = list(traj.topology.atoms), list(system.topology.atoms)
    if len(actual) != len(expected):
        raise ValueError('Atom count differs')
    for a, e in zip(actual, expected):
        if a.element.symbol != e.element.symbol or a.residue.chain.index != e.residue.chain.index:
            raise ValueError(f'Atom order differs: {a} vs {e}')
        a.name = e.name
        a.residue.name = e.residue.name
    output = source / 'topology_for_propagate.pdb'
    traj[0].save_pdb(str(output))
    reloaded = md.load(str(output))
    if signature(reloaded.topology) != signature(system.topology):
        discrepancies = [(i, a, e) for i, (a, e) in enumerate(zip(signature(reloaded.topology), signature(system.topology))) if a != e]
        raise ValueError(f'PDB roundtrip differs: {discrepancies[:5]}')
    print(args.target, len(actual), 'atoms normalized')


if __name__ == '__main__':
    main()
