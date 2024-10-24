"""softmax回归的简洁实现"""
import torch
from torch import nn
from d2l import torch as d2l
from d2l_softmax_scratch import load_data_fashion_mnist, train_ch3


# 设置批次大小，为什么是256？mnist_train中包含60000个数据，batch_size太小了读取慢，太大了占内存收敛慢。画出读取速度和batch_size线性图，256是个拐点
# GPT：选择batch size主要依据以下几个因素：内存限制、训练速度、模型收敛性和稳定性。
# 较小的batch size通常会提供更好的泛化能力，但训练速度较慢；较大的batch size则加速训练，但可能导致模型过拟合。可以通过实验和监测模型性能来最终决定。
batch_size = 256
# 读取数据
train_iter, test_iter = load_data_fashion_mnist(batch_size)

# softmax回归的输出层是一个全连接层，在Sequential中添加一个带有10个输出的全连接层。这里Sequential并不是必要的，但它是实现深度模型的基础
# PyTorch不会隐式地调整输入的形状。因此，我们在线性层前定义了展平层（flatten），来调整网络输入的形状
net = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))

# 参数初始化
# 原书给的，以均值0和标准差0.01随机初始化权重。沐神：方差是一个重要超参数，很有讲究的
# def init_weights(m):
#     if type(m) == nn.Linear:
#         nn.init.normal_(m.weight, std=0.01)

# chatGPT给的。常见的权重初始化方法包括：
# 零初始化：所有权重为零，但通常不推荐，因为它会导致对称性问题。
# 均匀分布初始化：权重在一个小范围内均匀随机生成。
# 正态分布初始化：权重从正态分布中随机生成，通常设置为均值为0，标准差为1。
# Xavier（Glorot）初始化：针对 sigmoid 和 tanh 激活函数，基于输入和输出的数量进行缩放。
# Kaiming（He）初始化：针对 ReLU 激活函数，使用输入的数量来缩放。
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)  # 使用Xavier均匀初始化。有很多种舒适化方法，本例测试Xavier和normal_区别不大
        nn.init.constant_(m.bias, 0)  # 将偏置初始化为0。nn.Linear偏置默认是随机数
        # print(f"Weights:{m.weight}")


net.apply(init_weights)

# 定义交叉熵损失函数，里面包含了softmax计算。李沐：降低数值不稳定性，对极大值和极小值也能处理。
# GPT：CrossEntropyLoss是一个常用的损失函数，适用于多类别分类任务。它结合了softmax和negative log likelihood，可以有效地衡量预测类别与真实标签之间的差异。
loss = nn.CrossEntropyLoss(reduction='none')    # 这里设置为none应该是为了train_epoch_ch3函数中方便计算

# 定义优化算法
trainer = torch.optim.SGD(net.parameters(), lr=0.1)

# 训练
num_epochs = 10
train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)

# 预测。模型简单，而且只有一层，很快就收敛到80%多的准确率了。
def predict_ch3(net, test_iter, n=20):
    """预测标签（定义见第3章）"""
    for X, y in test_iter:
        break
    trues = d2l.get_fashion_mnist_labels(y)
    preds = d2l.get_fashion_mnist_labels(net(X).argmax(axis=1))
    titles = [true + '--' + pred + f"--{'正确' if true == pred else '错误'}" for true, pred in zip(trues, preds)]
    print('\n'.join(titles[:n]))


predict_ch3(net, test_iter)
