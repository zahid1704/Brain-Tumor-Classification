In this project, I used a modified VGG16 model to classify brain tumors from MRI scans. While preserving the five convolutional blocks and 13 convolutional layers of vanilla VGG16, I reduced the fully connected layers to two and added batch normalization after each convolutional operation. These modifications cut the total parameter count to roughly 21.2 million. I ran the model across three experimental phases with different hyperparameter settings and presented the final conclusions at the end.


# RUN: 1
# RUN: 2
# RUN: 3
