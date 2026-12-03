

# Running test mode
model.eval()
test_accumulated_loss = 0.0
correct = 0
test_total_sample = 0
test_loss_per_batch = []
counter = 0
with torch.no_grad():
  for test_images, test_labels in test_dataloader:
    test_images = test_images.to(device)
    test_labels = test_labels.to(device)
    test_current_batch_size = test_images.size(0)

    test_outputs = model(test_images)
    test_loss = loss_function(test_outputs, test_labels)


    test_accumulated_loss += (test_loss.item() * test_current_batch_size)
    test_total_sample += test_current_batch_size

    test_loss_per_batch.append(test_loss.item())
    counter += 1
    print(f"Test loss of batch {counter} is {test_loss_per_batch[counter-1]}")

    preds = test_outputs.argmax(dim=1)
    correct += (preds == test_labels).sum().item()

print("total correct: ", correct)
print("total sample: ", test_total_sample)
print("accuracy: ", correct / test_total_sample)
print("average loss of full test dataset: ", test_accumulated_loss/test_total_sample)