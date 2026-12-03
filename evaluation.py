

import torch


# define validation loss estimate helper function

def validation_loss_estimate(model, val_dataloader, loss_function, device):
  model.eval()
  val_current_epoch_accumulated_loss = 0
  val_total_sample = 0

  with torch.no_grad():
    for val_images, val_labels in val_dataloader:
      val_images = val_images.to(device)
      val_labels = val_labels.to(device)
      val_current_batch_size = val_images.size(0)

      val_outputs = model(val_images)
      val_loss = loss_function(val_outputs, val_labels)

      val_current_epoch_accumulated_loss += (val_loss.item() * val_current_batch_size)
      val_total_sample += val_current_batch_size

    val_epoc_avg_loss = val_current_epoch_accumulated_loss/val_total_sample

    return val_epoc_avg_loss