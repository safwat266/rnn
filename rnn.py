import torch
import torch.nn as nn
import torch.nn.functional as F


image = torch.tensor([
    [1, 1, 1, 0, 0],
    [1, 1, 1, 0, 0],
    [1, 1, 1, 0, 0],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 1, 1]
], dtype=torch.float32)

image_4d = image.unsqueeze(0).unsqueeze(0)    


print("=== Image Input Tensor ===")
print(image_4d)
print("\n---------------------------------------\n")




class SimpleRNN(nn.Module):
    def __init__(self):
        super(SimpleRNN, self).__init__()

        self.rnn = nn.RNN(
            input_size=5,
            hidden_size=16,     #
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = x.squeeze(1)

        out, h = self.rnn(x)

        last_output = out[:, -1, :]     

        # fully connected
        out = self.fc(last_output)

        return out



#  Test the RNN

model = SimpleRNN()

out = model(image_4d)

print("=== Output of RNN Model (10 classes) ===")
print(out)
