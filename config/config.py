import torch

# Device configaration

def get_device():
  if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"Using Nvidia GPU: {torch.cuda.get_device_name(0)}")
  elif torch.backends.mps.is_available():
    device = torch.device('mps')
    print("Using Apple Silicon GPU")
  else:
    device = torch.device('cpu')
    print("Using CPU. (Warning: Execution might be slow..)")
  return device

device = get_device()


# Hyperparameters

dropout = 0.5
learning_rate = 0.0001
num_epochs = 100
