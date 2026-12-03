
from pathlib import Path
from bioemu2 import System, map_cif_atom_order
import traceback

files = sorted(
    Path("D:\Users\ouiyu\Downloads\T1_preparation\references").glob("*_clean_reference.cif")
)

print(f"Found {len(files)} structures")

for cif in files:
    print("\n" + "=" * 60)
    print("Checking:", cif.name)

    try:
        system = System.from_cif(str(cif))
        print("[PASS] System construction")

        x0 = map_cif_atom_order(system, str(cif))
        print("[PASS] Atom mapping")
        print("Coordinate shape:", x0.shape)

    except Exception:
        print("[FAIL]")
        traceback.print_exc()
