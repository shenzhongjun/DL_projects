"""线性回归从零实现"""

import random
import torch
from d2l import torch as d2l


# -----生成数据-----
def synthetic_data(w, b, num_examples):
    """生成y=Xw+b+噪声"""
    # 生成均值为0，标准差为1的正态（高斯）分布的二维张量，形状为num_examples行，len(w)列
    X = torch.normal(0, 1, (num_examples, len(w)))
    # 线性回归公式：矩阵X与w相乘，加上b。w可以是向量也可以是张量，y的值相同，形状不同。
    y = torch.matmul(X, w) + b
    # 按照y的形状增加噪声
    y += torch.normal(0, 0.01, y.shape)
    # print(y.shape)
    # print(y)
    return X, y  # .reshape((-1, 1)) 如果y是一维，改成2维，num_examples行，1列的二维张量，方便后续运算


# true_w = torch.tensor([2, -3.4])  # 真实w参数，此处是一维向量，y = torch.matmul(X, w) + b也是一维向量
true_w = torch.tensor([[2], [-3.4]])  # 此处是二维矩阵，2行一列，y = torch.matmul(X, w) + b是二维矩阵，行看X，列跟w一样是1列
true_b = 4.2  # 真实b截距
# X是特征矩阵，有1000行2列，代表1000个样本，2个特征，命名为features。
# Y是特征进行线性回归的计算结果，即真实值，是一个矩阵，有1000行，1列。在深度学习中当做labels。
features, labels = synthetic_data(true_w, true_b, 1000)
print(true_w, true_b, features[:10], labels[:10], sep='\n')

# 通过生成特征features和labels的散点图， 可以直观观察到两者之间的线性关系。
# d2l.set_figsize()
# d2l.plt.scatter(features[:, 1].detach().numpy(), labels.detach().numpy(), 1)
# d2l.plt.show()
# d2l.plt.scatter(features[:, 0].detach().numpy(), labels.detach().numpy(), 1)
# d2l.plt.show()

# -----读取数据集-----
# 当我们运行迭代时，我们会连续地获得不同的小批量，直至遍历完整个数据集。
# 使用多个小批次的好处：利用GPU加速、节省内存，还能引入随机性、加快收敛、提高泛化能力等？
def data_iter(batch_size, features, labels):
    # 获得总样本数
    num_examples = len(features)
    indices = list(range(num_examples))
    # 使用random.shuffle打乱样本顺序，每个epoch获得的样本顺序都是打乱的
    random.shuffle(indices)
    # 从0到num_examples开始遍历，步长为batch_size，即每次获取batch_size个样本。
    # num_examples为1000时，遍历100次，获取顺序打乱的全部样本。每个epoch都会把全部样本都计算一遍
    for i in range(0, num_examples, batch_size):
        # 获得截取范围：i到i+batch_size，如果num_examples不能整除batch_size，最后一个循环会获取剩余样本
        batch_indices = torch.tensor(
            indices[i: min(i + batch_size, num_examples)])
        # 返回特征矩阵和标签矩阵的截取结果
        yield features[batch_indices], labels[batch_indices]


batch_size = 10
# for X, y in data_iter(batch_size, features, labels):
#     print(X, '\n', y)
#     break

# -----初始化模型参数-----
# 在初始化参数之后，我们的任务是更新这些参数，直到这些参数足够拟合我们的数据。
# 每次更新都需要计算[损失函数关于模型参数的梯度]。有了这个梯度，我们就可以向[减小损失]的方向更新每个参数。
# 给w初始化成均值为0，标准差为0.01的正态分布矩阵，矩阵形状为两行，一列，带自动求导，确保权重可以被优化器（如梯度下降）更新
w = torch.normal(0, 0.01, size=(2, 1), requires_grad=True)
print(w)
# 也可以初始化为0，在这个模拟数据中差别不大
# w = torch.zeros(2, 1, requires_grad=True)
# print(w)
# 给b初始化成标量0，也带自动求导
b = torch.zeros(1, requires_grad=True)
print(b)


# -----定义模型-----
# 定义一个最基础的线性回归模型，因为模拟数据就是用线性回归生成的。实际生产研究肯定用更高级的模型
def linreg(X, w, b):
    """线性回归模型"""
    return torch.matmul(X, w) + b


# -----定义损失函数-----
# 均方损失（Mean Squared Error, MSE），是深度学习中常用的损失函数之一，主要用于回归问题，计算预测值与真实值之间的平方差。
# 均方根误差（RMSE），也是用于回归问题，更容易与原始数据的单位相对应。
# 绝对误差（MAE），同样用于回归问题，计算预测值与真实值之间的绝对差。
# 交叉熵损失，分类问题，尤其是多类分类。
def squared_loss(y_hat, y):
    """均方损失"""
    return (y_hat - y.reshape(y_hat.shape)) ** 2 / 2


# -----定义优化算法-----
# 小批量随机梯度下降，该函数接受模型参数集合、学习速率和批量大小作为输入。每一步更新的大小由学习速率lr决定。
# 1. SGD (Stochastic Gradient Descent)
# 特点：每次只使用一个小批量数据更新参数，计算简单。
# 优点：易于实现，适用于各种任务。
# 缺点：可能收敛速度慢，易于震荡。
# 应用场景：基础的回归和分类任务，适合简单的模型和数据集。
# 2. Adam (Adaptive Moment Estimation)
# 特点：结合了动量和自适应学习率，使用一阶和二阶矩估计。
# 优点：收敛速度快，适应性强，对超参数不太敏感。
# 缺点：在某些情况下可能导致过拟合。
# 应用场景：深度学习中的大多数任务，包括图像处理和自然语言处理。
# 3. RMSprop
# 特点：自适应学习率，特别适用于处理非平稳目标。
# 优点：解决了学习率衰减的问题，能有效处理稀疏梯度。
# 缺点：需要调节超参数。
# 应用场景：循环神经网络（RNN）和其他动态数据的训练。
# 4. Adagrad
# 特点：自适应调整学习率，适合处理稀疏特征。
# 优点：对每个参数使用不同的学习率，适合高维数据。
# 缺点：学习率随着训练进展迅速减小，可能导致提前停止。
# 应用场景：稀疏数据（如文本数据）和某些特定任务。
# 5. Transformer 大模型的优化算法
# 在训练 Transformer 等大模型时，通常使用 Adam 或 AdamW（一种改进版本，包含权重衰减）。这些算法能够有效处理大规模数据和模型，适应性强，收敛快，非常适合复杂的自然语言处理任务。
def sgd(params, lr, batch_size):
    """小批量随机梯度下降"""
    with torch.no_grad():  # 此过程不需要计算和储存梯度，加速速度，减少内存消耗
        # 遍历所有参数，每个参数都乘以lr，除以batch_size是为了进行平均，确保更新与批量大小无关
        for param in params:
            param -= lr * param.grad / batch_size
            # 将每个参数的梯度清零，以便为下一次迭代准备。每次反向传播后，PyTorch 会将梯度累加，因此在更新后需要手动清零，以避免在后续迭代中使用之前的梯度。
            param.grad.zero_()


# -----训练-----
# 在每次迭代中，我们读取一小批量训练样本，并通过我们的模型来获得一组预测。
# 计算完损失后，我们开始反向传播，存储每个参数的梯度。最后，我们调用优化算法sgd来更新模型参数
# 在每个迭代周期（epoch）中，我们使用data_iter函数遍历整个数据集，并将训练数据集中所有样本都使用一次（假设样本数能够被批量大小整除）
lr = 0.03           # 学习率，控制每次参数更新的幅度。太小收敛慢，太大没法算
num_epochs = 10     # 训练的轮数
net = linreg
loss = squared_loss
for epoch in range(num_epochs):
    # 获取小批量的特征X和目标y
    for X, y in data_iter(batch_size, features, labels):
        l = loss(net(X, w, b), y)  # X和y的小批量损失
        # 因为l形状是(batch_size,1)，l中的所有元素被加到一起，变成一个标量，代表总损失。以此计算关于[w,b]的梯度
        # backward()：进行反向传播，计算损失相对于参数w和b的梯度。
        l.sum().backward()
        # 使用SGD更新权重w和偏置b，通过传入学习率和批量大小。
        sgd([w, b], lr, batch_size)
    # 循环完成后计算这个epoch的损失，无须计算梯度
    with torch.no_grad():
        # 计算整个训练集features上的损失train_l
        train_l = loss(net(features, w, b), labels)
        # 打印平均损失
        print(f'epoch {epoch + 1}, loss {float(train_l.mean()):f}, loss sum {float(train_l.sum()):f}')
print(w, b)
print(true_w, true_b)
print(f'w的估计误差: {true_w - w.reshape(true_w.shape)}')
print(f'b的估计误差: {true_b - b}')


