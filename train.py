
loss_per_epoch_train = []
loss_per_epoch_val = []
for epoch in range(num_epochs):
  model.train()
  current_epoch_accumulated_loss = 0
  total_sample =0


  for images, labels in train_dataloader:

    images = images.to(device)
    labels = labels.to(device)
    current_batch_size = images.size(0)

    outputs = model(images)
    loss = loss_function(outputs, labels)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    current_epoch_accumulated_loss += (loss.item() * current_batch_size)
    total_sample += current_batch_size

  # training loss of the epoch
  temp_loss_train = current_epoch_accumulated_loss/total_sample
  loss_per_epoch_train.append(temp_loss_train)

  # validation loss of the epoch
  temp_loss_val = validation_loss_estimate(model, val_dataloader, loss_function, device)
  loss_per_epoch_val.append(temp_loss_val)

  # Update learning rate based on validation loss
  scheduler.step(temp_loss_val)

  # Display current learning rate
  current_lr = optimizer.param_groups[0]['lr']

  print(f"In epoch {epoch}: TrainingLoss is {loss_per_epoch_train[epoch]} --- ValidationLoss is: {loss_per_epoch_val[epoch]} and learning rate: {current_lr}")