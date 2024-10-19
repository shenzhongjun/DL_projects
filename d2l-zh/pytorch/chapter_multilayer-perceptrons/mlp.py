"""
激活函数使得模型能够学习非线性关系，这对于处理复杂数据（如图像或语音）至关重要。没有激活函数，隐藏层只是增加了参数，但没有增加模型的能力。

激活函数（activation function）通过计算加权和并加上偏置来确定神经元是否应该被激活，它们将输入信号转换为输出的可微运算。
大多数激活函数都是非线性的。

多层感知机在输出层和输入层之间增加一个或多个全连接隐藏层，并通过激活函数转换隐藏层的输出。
常用的激活函数包括ReLU函数、sigmoid函数和tanh函数。

在深度学习中，最常用的激活函数包括：
1.ReLU (Rectified Linear Unit)：f(x)=max(0,x)。特点：简单、计算高效，能够有效缓解梯度消失问题，常用于隐藏层。
它求导表现得特别好：要么让参数消失，要么让参数通过。 这使得优化表现得更好，并且ReLU减轻了困扰以往神经网络的梯度消失问题
2.Sigmoid：特点：输出范围在 (0, 1)，适合二分类任务的输出层，但在隐藏层中容易导致梯度消失。在二分类问题上可以视为softmax的特例。
3.Tanh (Hyperbolic Tangent)：特点：输出范围在 (-1, 1)，通常在隐藏层中优于Sigmoid，能更好地处理负输入。
4.Softmax：特点：将输出值转换为概率分布，常用于多分类问题的输出层。
5.Leaky ReLU：f(x)=max(0.01x,x)。特点：在输入为负时仍有小的斜率，以防止神经元“死亡”。
6.GELU (Gaussian Error Linear Unit)：定义：结合高斯分布的性质，具体形式较复杂。特点：在某些任务中表现出更好的性能。
7.Swish：f(x)=x⋅sigmoid(x)。特点：近年来被提出，通常在某些任务中表现优于ReLU。
"""

import torch
from torch import nn
from d2l import torch as d2l
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 防止libiomp5md.dll库文件重复报错


# ReLU函数
x = torch.arange(-8.0, 8.0, 0.1, requires_grad=True)
# print(x)
y = torch.relu(x)
# print(y)
d2l.plot(x.detach(), y.detach(), 'x', 'relu(x)', figsize=(5, 2.5))
d2l.plt.show()

# y.sum().(retain_graph=True)也可以
y.backward(torch.ones_like(x), retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of relu', figsize=(5, 2.5))
d2l.plt.show()

# sigmoid函数
y = torch.sigmoid(x)
d2l.plot(x.detach(), y.detach(), 'x', 'sigmoid(x)', figsize=(5, 2.5))
d2l.plt.show()
# 清除以前的梯度
x.grad.data.zero_()
y.backward(torch.ones_like(x), retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of sigmoid', figsize=(5, 2.5))
d2l.plt.show()

# tanh函数
y = torch.tanh(x)
d2l.plot(x.detach(), y.detach(), 'x', 'tanh(x)', figsize=(5, 2.5))
d2l.plt.show()
# 清除以前的梯度
x.grad.data.zero_()
y.backward(torch.ones_like(x),retain_graph=True)
d2l.plot(x.detach(), x.grad, 'x', 'grad of tanh', figsize=(5, 2.5))
d2l.plt.show()

