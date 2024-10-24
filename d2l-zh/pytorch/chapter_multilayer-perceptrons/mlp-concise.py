import torch
from torch import nn
from data import load_data_fashion_mnist, train_ch3, predict_ch3

"""
与手动实现相比，区别是我们添加了2个全连接层（之前我们只添加了1个全连接层）。
第一层是隐藏层，它包含256个隐藏单元，并使用了ReLU激活函数。 第二层是输出层。
"""
# net = nn.Sequential(nn.Flatten(),
#                     nn.Linear(784, 256),
#                     # nn.ReLU(),
#                     nn.LeakyReLU(negative_slope=0.01),
#                     nn.Linear(256, 128),
#                     # nn.ReLU(),
#                     nn.LeakyReLU(negative_slope=0.01),
#                     nn.Linear(128, 10))


# 使用类来自定义，适用于复杂模型，方便添加条件逻辑、不同的分支和层之间的非线性连接、打印中间结果
class MyNetwork(nn.Module):
    def __init__(self):
        super(MyNetwork, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 256)
        self.leaky_relu1 = nn.LeakyReLU(negative_slope=0.01)
        self.fc2 = nn.Linear(256, 128)
        self.leaky_relu2 = nn.LeakyReLU(negative_slope=0.01)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)  # 展平输入
        x = self.fc1(x)  # 第一个全连接层
        x = self.leaky_relu1(x)  # 第一个Leaky ReLU
        x = self.fc2(x)  # 第二个全连接层
        x = self.leaky_relu2(x)  # 第二个Leaky ReLU
        x = self.fc3(x)  # 输出层
        return x


# 创建网络实例
net = MyNetwork()


def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)
        # nn.init.xavier_uniform_(m.weight)


net.apply(init_weights)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = 'cpu'
net.to(device)  # 如果有gpu，放到gpu上运行。注意：训练和测试数据也要放上去！

batch_size, lr, num_epochs = 64, 0.02, 30
loss = nn.CrossEntropyLoss(reduction='none')
trainer = torch.optim.SGD(net.parameters(), lr=lr)

train_iter, test_iter = load_data_fashion_mnist(batch_size)
train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer, device)
predict_ch3(net, test_iter, device)

# 训练记录
# 用服务器，CPU上3.5s左右，GPU上3s左右
# CPU上xavier_uniform_效果貌似比normal_好，但GPU上不明显
# normal_不加std=0.01效果差很多，只有77%准确率
# normal_初始化，256+128两个隐藏层，64batch大小，0.01学习率，效果不太行，才80%
# normal_初始化，256+128两个隐藏层，64batch大小，0.02学习率，83%，可见合适的学习率很重要
# normal_初始化，256+128两个隐藏层，64batch大小，0.02学习率，30循环，87%
# 激活函数换成LeakyReLU，87%，收敛的更稳定一点
# 应用权重衰减，
