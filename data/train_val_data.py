import torch
from torch.utils.data import Dataset, DataLoader, Subset, random_split



# Final Dataset for model

# Dataset object creation for both training and validation
train_dataset_instance = BrainTumorImageMRI(root_dir = downloaded_dataset_path, split = "Training", transform = train_transform)
val_dataset_instance = BrainTumorImageMRI(root_dir = downloaded_dataset_path, split = "Training", transform = test_transform)

# Spliting train and validation dataset.
total_dataset_len = len(train_dataset_instance)
train_dataset_len = int(total_dataset_len * 0.8)
val_dataset_len = total_dataset_len - train_dataset_len

generator = torch.Generator().manual_seed(1704)
train_dataset_subset, val_dataset_subset = random_split(train_dataset_instance, [train_dataset_len, val_dataset_len], generator=generator)


train_dataset = Subset(train_dataset_instance, train_dataset_subset.indices)
val_dataset = Subset(val_dataset_instance, val_dataset_subset.indices)

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)