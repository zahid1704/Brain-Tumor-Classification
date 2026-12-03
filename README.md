In this project, I used a modified VGG16 model to classify brain tumors from MRI scans. While preserving the five convolutional blocks and 13 convolutional layers of vanilla VGG16, I reduced the fully connected layers to two and added batch normalization after each convolutional operation. These modifications cut the total parameter count to roughly 21.2 million. I ran the model across three experimental phases with different hyperparameter settings and presented the final conclusions at the end.


# RUN: 1
Dropout: 0.5 \
Learning rate: 0.0001 \
Epochs: 50 \
Adam Optimizer \
Test accuracy: 74.11% \
![train_validation_loss_1.png](assets/train_validation_loss_1.png)
![test_loss_by_batches_1.png](assets/test_loss_by_batches_1.png)
Over 50 epochs, the training loss decreases substantially. The validation loss generally improves, though it fluctuates considerably. Meanwhile, the test loss is unusually high compared with both the training and validation losses. For these reasons, I reduced the learning rate for the next phase of the run.
# RUN: 2
Dropout: 0.5 \
Learning rate: 0.0004 \
Epochs: 50 \
Adam Optimizer \
Test accuracy: 74.11% \
![train_validation_loss_2.png](assets/train_validation_loss_2.png)
![test_loss_by_batches_2.png](assets/test_loss_by_batches_2.png)
The final validation loss decreased, while the final training loss increased. The average test loss decreased, though accuracy remained the same. Because of this, I decided to add a ReduceLROnPlateau scheduler and increase the number of epochs to 100 for the next phase of the run.
# RUN: 3
Dropout: 0.5 \
Learning rate: 0.0004 \
Epochs: 100 \
Adam Optimizer with ReduceLROnPlateau scheduler\
Test accuracy: 72.84% \
![train_validation_loss_3.png](assets/train_validation_loss_3.png)
![test_loss_by_batches_3.png](assets/test_loss_by_batches_3.png)

This phase reduced the training loss to an almost optimal level, and the validation loss also decreased. However, the gap between the validation loss and training loss still remained large. Moreover, accuracy decreased compared with the first two phases, even though the average test loss decreased.
# Final Verdict
Across all three training phases, I observed a consistent, significant gap between the training and validation losses, which indicates overfitting. Combined with the test results—where batches 4, 5, 6, and 7 show a sharp increase in loss that spikes the average test loss and causes accuracy to plummet—this pointed to an underlying data issue. Manual inspection of the dataset revealed flawed glioma tumor scans that affect both training and testing. Therefore, for the next training phase, I will remove the glioma tumor class from this dataset and replace it with scans from a different dataset.
