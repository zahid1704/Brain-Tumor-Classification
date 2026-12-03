In this project, I used a modified VGG16 model to classify brain tumors from MRI scans. While preserving the five convolutional blocks and 13 convolutional layers of vanilla VGG16, I reduced the fully connected layers to two and added batch normalization after each convolutional operation. These modifications cut the total parameter count to roughly 21.2 million. I ran the model across three experimental phases with different hyperparameter settings and presented the final conclusions at the end.


# RUN: 1
Dropout: 0.5 \
Learning rate: 0.0001 \
Epochs: 50 \
Adam Optimizer \
Test accuracy: 74.11% \
![train_validation_loss_1.png](assets/train_validation_loss_1.png)
![test_loss_by_batches_1.png](assets/test_loss_by_batches_1.png)
# RUN: 2
Dropout: 0.5 \
Learning rate: 0.0004 \
Epochs: 50 \
Adam Optimizer \
Test accuracy: 74.11% \
![train_validation_loss_2.png](assets/train_validation_loss_2.png)
![test_loss_by_batches_2.png](assets/test_loss_by_batches_2.png)
# RUN: 3
Dropout: 0.5 \
Learning rate: 0.0004 \
Epochs: 100 \
Adam Optimizer with ReduceLROnPlateau scheduler\
Test accuracy: 72.84% \
![train_validation_loss_3.png](assets/train_validation_loss_3.png)
![test_loss_by_batches_3.png](assets/test_loss_by_batches_3.png)
