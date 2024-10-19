import torch
from torch import nn
from d2l import torch as d2l
from data import load_data_fashion_mnist, train_ch3, predict_ch3

batch_size = 64
train_iter, test_iter = load_data_fashion_mnist(batch_size)

# 实现一个具有单隐藏层的多层感知机，它包含256个隐藏单元。注意，我们可以将这两个变量都视为超参数。
# 通常选择2的若干次幂作为层的宽度。因为内存在硬件中的分配和寻址方式，这么做往往可以在计算上更高效。
num_inputs, num_outputs, num_hiddens1, num_hiddens2 = 784, 10, 256, 128

W1 = nn.Parameter(torch.randn(num_inputs, num_hiddens1, requires_grad=True) * 0.01)
b1 = nn.Parameter(torch.zeros(num_hiddens1, requires_grad=True))
W2 = nn.Parameter(torch.randn(num_hiddens1, num_hiddens2, requires_grad=True) * 0.01)
b2 = nn.Parameter(torch.zeros(num_hiddens2, requires_grad=True))
W3 = nn.Parameter(torch.randn(num_hiddens2, num_outputs, requires_grad=True) * 0.01)
b3 = nn.Parameter(torch.zeros(num_outputs, requires_grad=True))

params = [W1, b1, W2, b2, W3, b3]


# 手动实现relu激活函数：大于0则不变，小于0则变为0
def relu(X):
    a = torch.zeros_like(X)
    return torch.max(X, a)

# 模型实现
def net(X):
    X = X.reshape((-1, num_inputs))
    H = relu(X @ W1 + b1)  # 这里“@”代表矩阵乘法，与torch.matmul是等价的
    H2 = relu(H @ W2 + b2)
    return H2 @ W3 + b3


# 使用内置的损失函数
loss = nn.CrossEntropyLoss(reduction='none')

# 训练
# 1.加了一个relu隐藏层，预测准确率从82%上升到了84%，只调整epoch和lr没有明显进步。应该加上dropout、自动lr等会改善
# 2.测试又多加了一个128单元的隐藏层，也没有进步，训练速度没有变慢。改成56的隐藏层，变成82%了。
# 3.测试多加一个512个单元的隐藏层，学习率降到0.01，训练30个循环，好家伙直接降到80%了，矫枉过正了属于是
# 4.batch_size忘了改了，改成64，配合0.02的学习率，30个循环，每个epoch多了0.3秒左右，收敛速度加快了（相比于2，batchsize改小的作用），最终准确率84%
num_epochs, lr = 30, 0.02
updater = torch.optim.SGD(params, lr=lr)
train_ch3(net, train_iter, test_iter, loss, num_epochs, updater)
predict_ch3(net, test_iter)
