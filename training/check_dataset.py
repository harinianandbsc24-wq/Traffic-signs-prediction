
import os

base_path = r"C:\Users\Harini A\Desktop\AI-Traffic-Sign-Recognition\dataset\Indian-Traffic-Sign-Classification\Dataset"

for split in ["train", "test"]:

    folder_path = os.path.join(base_path, split)

    total = 0
    classes = 0

    print("\n", split.upper(), "DATASET")

    for class_name in os.listdir(folder_path):

        class_path = os.path.join(folder_path, class_name)

        if os.path.isdir(class_path):

            images = [
                f for f in os.listdir(class_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            total += len(images)
            classes += 1

    print("Total classes:", classes)
    print("Total images:", total)
