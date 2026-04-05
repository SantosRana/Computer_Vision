from pathlib import Path
import shutil
import random

def split_affectnet_dataset(base_dir, train_dir, test_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    random.seed(42)

    base_dir = Path(base_dir)
    output_dir = base_dir/ "affectnet_split"


    for split in ["train", "val", "test"]:
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    all_classes = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

    for cls in all_classes:
        if cls == "contempt":
            continue

        print(f"Processing class: {cls}")

        images = []

        for folder in [train_dir, test_dir]:
            class_path = folder / cls
            if class_path.exists():
                images.extend(list(class_path.glob("*")))

        random.shuffle(images)

        total = len(images)
        train_size = int(total * train_ratio)
        val_size = int(total * val_ratio)

        train_imgs = images[:train_size]
        val_imgs = images[train_size:train_size + val_size]
        test_imgs = images[train_size + val_size:]

        for split, split_imgs in zip(
            ["train", "val", "test"],
            [train_imgs, val_imgs, test_imgs]
        ):
            split_class_dir = output_dir / split / cls
            split_class_dir.mkdir(parents=True, exist_ok=True)

            for img in split_imgs:
                shutil.copy(img, split_class_dir)

        print(f"{cls}: {len(train_imgs)} train, {len(val_imgs)} val, {len(test_imgs)} test")

    print("Dataset re-splitting complete!")
