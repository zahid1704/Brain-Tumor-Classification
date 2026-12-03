
from torch.utils.data import Dataset, DataLoader, Subset, random_split


# Testing Data
test_dataset = BrainTumorImageMRI(root_dir = downloaded_dataset_path, split = "Testing", transform = test_transform)
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)
print(len(test_dataloader))