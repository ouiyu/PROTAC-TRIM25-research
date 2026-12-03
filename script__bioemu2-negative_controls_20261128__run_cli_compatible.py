#!/usr/bin/env python3
"""Run BioEmu2 CLI with safe x0 validation for SMILES ligand CIF name aliases.

BioEmu2 writes the generated ligand residue as LIG, whereas System.topology
uses UNK. MDTraj can also read O1/O2 in UNK as O/OXT. Atom count/order and
elements remain identical; the original CLI replaces the loaded topology with
System.topology immediately after validation. This wrapper makes that check
explicit without editing the installed package or input coordinates.
"""
import bioemu2.cli as cli


def validate_x0(trajectory, system):
    actual = list(trajectory.topology.atoms)
    expected = list(system.topology.atoms)
    if len(actual) != len(expected):
        raise ValueError(f'x0 has {len(actual)} atoms; system has {len(expected)}')
    aliases = []
    for i, (a, e) in enumerate(zip(actual, expected)):
        if a.element.symbol != e.element.symbol or a.residue.chain.index != e.residue.chain.index:
            raise ValueError(f'x0 atom {i} differs in element or chain: {a} vs {e}')
        if a.residue.chain.index == 0:
            if a.name != e.name or a.residue.name != e.residue.name:
                raise ValueError(f'x0 protein atom {i} differs: {a} vs {e}')
        elif a.name != e.name or a.residue.name != e.residue.name:
            aliases.append((i, a.name, e.name, a.residue.name, e.residue.name))
    if aliases:
        print(f'Accepted {len(aliases)} ligand naming aliases; first: {aliases[:3]}', flush=True)
    trajectory.topology = system.topology
    return trajectory


cli.validate_x0 = validate_x0
cli.main()
