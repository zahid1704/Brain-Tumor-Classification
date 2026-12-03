import torch
from torch.utils.data import Dataset, DataLoader, Subset, random_split

# Computation of Mean and Standard Deviation of the dataset

def calculate_mean_std(dataset, batch_size=32, num_workers=2):
  loader = DataLoader(
      dataset = dataset,
      batch_size = batch_size,
      shuffle = False,
      num_workers = num_workers
      )

  channels_sum = None
  channels_squared_sum = None
  total_pixels_per_channel = 0

  for image, _ in loader:
    image = image.to(device)
    batch_len, channel_numbers, height, width = image.shape # Image Shape

    if channels_sum is None:
      channels_sum = torch.zeros(channel_numbers, dtype=torch.float64, device=device)
      channels_squared_sum = torch.zeros(channel_numbers, dtype=torch.float64, device=device)

    image_f64 = image.to(dtype=torch.float64, device=device)

    channels_sum += image_f64.sum(dim=(0, 2, 3))
    channels_squared_sum += (image_f64 ** 2).sum(dim=(0, 2, 3))
    total_pixels_per_channel += batch_len * height * width

  mean = channels_sum / total_pixels_per_channel
  variance = (channels_squared_sum / total_pixels_per_channel) - (mean ** 2)
  std = torch.sqrt(torch.clamp(variance, min=1e-12))


  return mean.to(torch.float32).tolist(), std.to(torch.float32).tolist()



# Defining Transform Pipeline for mean, std
stat_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop((224,224)),
    transforms.ToTensor()
])




mean_std_calculation_Dataset = BrainTumorImageMRI(root_dir = downloaded_dataset_path, split = "Training", transform = stat_transform)
#mean_std_calculation_Dataset = mean_std_calculation_Dataset.to(device)
mean, std = calculate_mean_std(mean_std_calculation_Dataset)
#print(mean, std)



# Defining Transform for normalization

train_transform = transforms.Compose([

    transforms.Resize(224),
    transforms.CenterCrop((224,224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),

    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

test_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])