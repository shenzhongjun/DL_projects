"""线性回归的简洁实现"""

import numpy as np
import torch
from torch.utils import data
from d2l import torch as d2l

true_w = torch.tensor([2, -3.4])
true_b = 4.2
features, labels = d2l.synthetic_data(true_w, true_b, 1000)

# def load_array(data_arrays, batch_size, is_train=True):
#     """构造一个PyTorch数据迭代器"""
#     dataset = data.TensorDataset(*data_arrays)
#     return data.DataLoader(dataset, batch_size, shuffle=is_train)
#

batch_size = 10
dataset = data.TensorDataset(features, labels)
data_iter = data.DataLoader(dataset, batch_size, shuffle=True)
print(dataset, data_iter)
# print(next(iter(data_iter)))

# nn是神经网络的缩写
from torch import nn

net = nn.Sequential(nn.Linear(2, 1))

# 手动设置初始值，只是演示，实际使用层很多，不用手动设
net[0].weight.data.normal_(0, 0.01)
net[0].bias.data.fill_(0)

loss = nn.MSELoss()     # 用默认mean就行。根据sgd公式，如果用reduction='sum'，lr除以batch_size，理论一样，但实际效果比mean差一点

trainer = torch.optim.SGD(net.parameters(), lr=0.03)        # 指定需要优化的参数 还有学习率

num_epochs = 10
for epoch in range(num_epochs):
    for X, y in data_iter:
        l = loss(net(X), y)     # net返回输入x经过定义的网络所计算出的值
        # trainer.zero_grad()   # 清除上一次的梯度值 避免叠加上下面的数据所带来的梯度
        l.backward()            # 损失函数进行反向传播 求参数的梯度
        # print(net[0].weight.grad)     # 查看当前梯度
        trainer.step()          # trainer步进 根据指定的优化算法进行参数的寻优
        trainer.zero_grad()     # 清除上一轮的梯度，放在step()前后都行
    l = loss(net(features), labels)     # 根据上面的参数优化结果计算参数对整个数据集的拟合状态 以loss进行反映
    print(f'epoch {epoch + 1}, loss {l:f}')

w = net[0].weight.data
print(f'当前w：{w}。w的估计误差：', true_w - w.reshape(true_w.shape))
b = net[0].bias.data
print(f'当前b：{b}。b的估计误差：', true_b - b)



