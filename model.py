import torch.nn as nn
import torch
from torchvision.models import resnet18, ResNet18_Weights

class CNN_LSTM(nn.Module):
    def __init__(self, num_classes):
        super(CNN_LSTM, self).__init__()

        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])

        self.lstm = nn.LSTM(input_size=512, hidden_size=256, batch_first=True)

        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        batch_size, seq_len, C, H, W = x.size()

        cnn_out = []

        for t in range(seq_len):
            out = self.cnn(x[:, t])
            out = out.view(batch_size, -1)
            cnn_out.append(out)

        cnn_out = torch.stack(cnn_out, dim=1)

        lstm_out, _ = self.lstm(cnn_out)

        final_out = lstm_out[:, -1, :]

        out = self.fc(final_out)

        return out