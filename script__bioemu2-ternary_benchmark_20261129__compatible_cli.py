"""Permit CIF reader aliases for nonpolymer atoms while preserving atom order."""
import bioemu2.cli as cli


def validate_x0(trajectory, system):
    actual = list(trajectory.topology.atoms)
    expected = list(system.topology.atoms)
    polymer_ids = {chain for entity in system.entities if entity.entity_type == "protein"
                   for chain in entity.asym_ids}
    if len(actual) != len(expected):
        raise ValueError(f"x0 has {len(actual)} atoms, expected {len(expected)}")
    for i, (a, e) in enumerate(zip(actual, expected)):
        if a.element.symbol != e.element.symbol or a.residue.chain.index != e.residue.chain.index:
            raise ValueError(f"x0 atom {i} differs in element or chain: {a}, {e}")
        if e.residue.chain.chain_id in polymer_ids:
            if (a.name, a.residue.name) != (e.name, e.residue.name):
                raise ValueError(f"x0 protein atom {i} does not match: {a}, {e}")
    trajectory.topology = system.topology
    return trajectory


if __name__ == "__main__":
    cli.validate_x0 = validate_x0
    cli.main()
