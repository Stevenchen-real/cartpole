import torch
import torch.nn as nn
import torch.optim as optim
import pickle
from model.qmodel import QiT

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
net = QiT()
#net.load_state_dict(torch.load('./pred.pth', weights_only=True))
net.to(device)

L2 = nn.MSELoss()
optimizer = optim.AdamW(net.parameters(), lr = 0.001)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = 200)


with open('data.pkl', 'rb') as f :
    data = pickle.load(f)

N = data.shape[0]
batch_size = 32
epochs = 200

trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f"Trainable parameters: {trainable_params}")


for epoch in range(epochs) :
    sum_loss = 0
    for i in range(0, N, batch_size) :
        if i + batch_size > N : break
        inputs = data[i:i+batch_size].float().to(device)
        output = net(inputs)
        #print(output.shape)
        loss = L2(output[:, :-1, :4], inputs[:, 1:, :4]) + (output[:, :-1, 4] * output[:, :-1, 4]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        sum_loss += loss.item()
        if (i // batch_size) % 20 == 19 :
            print(sum_loss * batch_size / i)
    scheduler.step()
    PATH = './pred.pth'
    torch.save(net.state_dict(), PATH)
