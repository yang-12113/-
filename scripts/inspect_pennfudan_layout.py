from pathlib import Path

root = Path(r"D:\orchard_farmer_group1\downloads\penn_fudan\extract\PennFudanPed")

print("ROOT:", root)
print("exists:", root.exists())
print()

for p in sorted(root.iterdir()):
    print(p.name, "DIR" if p.is_dir() else "FILE")

print("\n--- quick counts ---")
for sub in ["PNGImages", "PedMasks", "Annotation"]:
    d = root / sub
    if d.exists():
        files = list(d.glob("*"))
        print(f"{sub}: {len(files)} files")
    else:
        print(f"{sub}: not found")
