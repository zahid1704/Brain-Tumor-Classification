
import torch
import os
from os.path import split
from PIL import Image
import kagglehub
from torchvision import transforms



class BrainTumorImageMRI(Dataset):
  def __init__(self, root_dir, split="all", transform=None):
    super().__init__()
    self.root_dir = root_dir
    self.transform = transform
    self.samples = []

    # Tumor types and it's corresponding value
    self.folder_to_label_idx = {
        "meningioma_tumor": 0,
        "glioma_tumor": 1,
        "pituitary_tumor": 2,
        "no_tumor": 3,
    }

    splits_to_load = ["Training", "Testing"] if split == "all" else [split]
  # loading data
    for s_name in splits_to_load:
      split_path = os.path.join(self.root_dir, s_name)
      if not os.path.exists(split_path):
        raise FileNotFoundError(f"Directory not found: {split_path}")

      for folder_name,label_idx in self.folder_to_label_idx.items():
        class_dir = os.path.join(split_path, folder_name)
        if not os.path.exists(class_dir):
          continue

        for image_name in os.listdir(class_dir):
          if image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(class_dir, image_name)
            self.samples.append((image_path, label_idx))

  def __len__(self):
    return len(self.samples)


  def __getitem__(self, idx):
    image_path, label_idx = self.samples[idx]

    with Image.open(image_path) as img:
      image = img.convert("RGB")

      if self.transform is not None:
        image = self.transform(image)

    return image, torch.tensor(label_idx, dtype = torch.long)



downloaded_dataset_path = kagglehub.dataset_download("sartajbhuvaji/brain-tumor-classification-mri")
print("Downloaded root: ", downloaded_dataset_path)