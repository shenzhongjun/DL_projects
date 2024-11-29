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
        super(MyNetwork, self).__init__()   # 调用父类nn.Module的__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 256)
        self.leaky_relu1 = nn.LeakyReLU(negative_slope=0.01)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 128)
        self.leaky_relu2 = nn.LeakyReLU(negative_slope=0.01)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(128, 64)
        self.leaky_relu3 = nn.LeakyReLU(negative_slope=0.01)
        self.dropout3 = nn.Dropout(0.5)
        self.fc4 = nn.Linear(64, 10)
        # 初始化权重
        self._initialize_weights()

    def forward(self, x):
        x = self.flatten(x)  # 展平输入
        x = self.fc1(x)  # 第一个全连接层
        x = self.leaky_relu1(x)  # 第一个激活函数Leaky ReLU
        x = self.dropout1(x)    # 应用dropout
        x = self.fc2(x)  # 第二个全连接层
        x = self.leaky_relu2(x)  # 第二个激活函数Leaky ReLU
        x = self.dropout2(x)    # 应用dropout
        x = self.fc3(x)  # 第二个全连接层
        x = self.leaky_relu3(x)  # 第二个激活函数Leaky ReLU
        x = self.dropout3(x)    # 应用dropout
        x = self.fc4(x)  # 输出层
        return x

    def _initialize_weights(self):
        # 使用 Xavier 初始化方法
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.xavier_uniform_(self.fc3.weight)
        # 偏置初始化为 0
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)


# 创建网络实例
net = MyNetwork()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = 'cpu'
net.to(device)  # 如果有gpu，放到gpu上运行。注意：训练和测试数据也要放上去！
print(f'使用{device}进行计算。')

batch_size, lr, num_epochs = 128, 0.02, 50
loss = nn.CrossEntropyLoss(reduction='none')
trainer = torch.optim.SGD(net.parameters(), lr=lr)      # , weight_decay=0.01

train_iter, test_iter = load_data_fashion_mnist(batch_size)
train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer, device)
predict_ch3(net, test_iter, device)

"""
训练记录:
用服务器，CPU上3.5s左右，GPU上3s左右
CPU上xavier_uniform_效果貌似比normal_好，但GPU上不明显
normal_不加std=0.01效果差很多，只有77%准确率
normal_初始化，256+128两个隐藏层，64batch大小，0.01学习率，效果不太行，才80%
normal_初始化，256+128两个隐藏层，64batch大小，0.02学习率，83%，可见合适的学习率很重要
normal_初始化，256+128两个隐藏层，64batch大小，0.02学习率，30循环，87%
激活函数换成LeakyReLU，87%，收敛的更稳定一点。沐神经验：激活函数在超参数里重要性不高，尽量用ReLU就行
应用权重衰减，只有83%，可见本数据集和模型无需使用权重衰减。衰减参数越大，正则效果越强。
应用2个Dropout，收敛确实变慢了，50次迭代到了88%。
改成3隐藏层带Dropout，60次迭代到87%收敛。中间层丢弃率改成0.9直接欠拟合了。
不用K折交叉验证，进行特征选择，见notebook
调参心得
train_test_split比例0.3和0.4区别不大，训练集别太小就行，但验证集也不能太小，还是0.3-0.4
神经元数量到2048以后再增加就没用了。
加了一个128节点的线性层，负收益！
感觉初始化影响确实比较大,xavier_uniform_和normal_确实有区别。对偏置更换初始化方式没啥影响。
relu换成leaky_relu负收益。
优化算法Adam换成SGD，直接爆炸。
weight_decay影响不大但确实有点小影响。
batch_size不能太大，512就太大了，毕竟数据就没多大。但太小也不行，64就太小。
"""