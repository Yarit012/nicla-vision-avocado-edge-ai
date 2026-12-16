from pathlib import Path
import shutil

# Point this to the unzipped YOLO dataset downloaded from Roboflow.
SOURCE = Path(r"C:\path\to\avocados-detection-yolo")
DEST = SOURCE.parent / "Dataset_FOMO_Aguacate"

if DEST.exists():
    shutil.rmtree(DEST)
shutil.copytree(SOURCE, DEST)

for split in ["train", "valid", "test"]:
    labels_dir = DEST / split / "labels"
    if not labels_dir.exists():
        continue

    for txt in labels_dir.glob("*.txt"):
        output = []
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                # Merge ripe / over-ripe / unripe -> class 0 = aguacate.
                parts[0] = "0"
                output.append(" ".join(parts))
        txt.write_text("\n".join(output), encoding="utf-8")

(DEST / "data.yaml").write_text(
    """train: train/images
val: valid/images
test: test/images

nc: 1
names:
  0: aguacate
""",
    encoding="utf-8",
)
(DEST / "classes.txt").write_text("aguacate\n", encoding="utf-8")
print("Prepared:", DEST)
