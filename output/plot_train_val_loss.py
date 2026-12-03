
import matplotlib.pyplot as plt

# Drawing avg training loss curve
plt.plot(loss_per_epoch_train, label="Training Loss")
plt.plot(loss_per_epoch_val, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Average Loss")
plt.title("Average Training Loss Curve")
plt.show()