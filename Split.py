    
import os
import random
import shutil

def split_dataset(source_dir, train_dir, val_dir, split_ratio=0.8):
    classes = os.listdir(source_dir)

    for cls in classes:
        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(val_dir, cls), exist_ok=True)

        images = [
    f for f in os.listdir(os.path.join(source_dir, cls))
    if not f.startswith(".") and f.lower().endswith((".jpg", ".jpeg", ".png"))
]
        random.shuffle(images)

        split_index = int(len(images) * split_ratio)

        train_images = images[:split_index]
        val_images = images[split_index:]

        for img in train_images:
            shutil.copy(
                os.path.join(source_dir, cls, img),
                os.path.join(train_dir, cls, img)
            )

        for img in val_images:
            shutil.copy(
                os.path.join(source_dir, cls, img),
                os.path.join(val_dir, cls, img)
            )


# Example usage
split_dataset(
    source_dir="Aitex",
    train_dir="Split_Aitex/Train",
    val_dir="Split_Aitex/Val"
)