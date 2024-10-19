import torch
import torchvision
from torch.utils import data
from torchvision import transforms
from d2l import torch as d2l


class Accumulator:
    """在n个变量上累加"""

    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def get_dataloader_workers():
    """使用10个进程来读取数据"""
    # Windows下面改成0要不然报错！！！
    return 0


def load_data_fashion_mnist(batch_size, resize=None):
    """下载Fashion-MNIST数据集，然后将其加载到内存中"""
    # 通过ToTensor实例将图像数据从PIL类型变换成32位浮点数格式，并除以255使得所有像素的数值均在0～1之间
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)
    mnist_train = torchvision.datasets.FashionMNIST(
        root="../../../data", train=True, transform=trans, download=False)
    mnist_test = torchvision.datasets.FashionMNIST(
        root="../../../data", train=False, transform=trans, download=False)
    return (data.DataLoader(mnist_train, batch_size, shuffle=True,
                            num_workers=get_dataloader_workers()),  # 默认值是0，不开启多线程！Windows开多线程报错！
            data.DataLoader(mnist_test, batch_size, shuffle=False,
                            num_workers=get_dataloader_workers()))


batch_size = 256
train_iter, test_iter = load_data_fashion_mnist(batch_size)

# 原始数据集中的每个样本都是 28×28的图像。展平每个图像，把它们看作长度为784的向量。（后续高级模型可以考虑到空间结构）
num_inputs = 784
# 数据集有10个类别，所以网络输出维度为10
num_outputs = 10

# 权重将构成一个 784×10的矩阵， 偏置将构成一个 1×10的行向量
W = torch.normal(0, 0.01, size=(num_inputs, num_outputs), requires_grad=True)
b = torch.zeros(num_outputs, requires_grad=True)


def softmax(X):
    """对于任何随机输入，我们将每个元素变成一个非负数。此外，依据概率原理，每行总和为1"""
    X_exp = torch.exp(X)
    partition = X_exp.sum(1, keepdim=True)
    return X_exp / partition  # 这里应用了广播机制


def net(X):
    # 使用reshape函数将每张原始图像展平为向量
    return softmax(torch.matmul(X.reshape((-1, W.shape[0])), W) + b)


# 测试softmax效果，初始化一个2行5列，均值为0标准差为1的矩阵，通过softmax后每行都是大于0且和为1的小数
X = torch.normal(0, 1, (2, 5))
X_prob = softmax(X)
# print(X_prob, X_prob.sum(1))

# 从预测结果y_hat中根据给定的类别索引y提取对应的值，通常用于提取每个样本的真实类别的预测得分或概率
# [[0, 1], y] 表示从y_hat中选择行和列：第一部分[0, 1]表示选择第一行和第二行。第二部分y是[0, 2]，表示要选择的列索引。
y = torch.tensor([0, 2])
y_hat = torch.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
# print(y_hat[[0, 1], y])     # 输出tensor([0.1000, 0.5000])


def cross_entropy(y_hat, y):
    """损失函数：交叉熵损失，真实类别的预测得分的log值取负数。预测越准，损失函数值越小"""
    return - torch.log(y_hat[range(len(y_hat)), y])


# print(cross_entropy(y_hat, y))


# 分类精度不可导，因此不能用作损失函数，但是模型性能评价的重要指标
def accuracy(y_hat, y):
    """计算预测正确的数量"""
    # y_hat是(256,10)的张量，代表一个批次对每个样本每个类别的预测值，y_hat.argmax(axis=1)后与y格式相同
    # y是256个值的张量，代表每个批次中256个预测值和256个真实值
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)  # 使用argmax获得每行中最大元素的索引来获得预测类别
    cmp = y_hat.type(y.dtype) == y  # 结果是一个包含0（错）和1（对）的张量
    return float(cmp.type(y.dtype).sum())  # 求和得到正确预测的数量


def evaluate_accuracy(net, data_iter):
    """计算在指定数据集上模型的精度"""
    if isinstance(net, torch.nn.Module):
        # 在PyTorch中，模型有两种模式：训练模式train()和评估模式eval()。
        # 在评估模式下，模型会禁用某些特定的行为，如Dropout和BatchNorm的训练行为，以确保评估时的结果是稳定的
        net.eval()
    metric = Accumulator(2)  # 正确预测数、预测总数
    with torch.no_grad():
        for X, y in data_iter:
            # y.numel()计算当前批次中标签y的元素数量，通常是批次的大小（即该批次中有多少个样本）。
            metric.add(accuracy(net(X), y), y.numel())
    return metric[0] / metric[1]


# print(evaluate_accuracy(net, test_iter))

def train_epoch_ch3(net, train_iter, loss, updater):
    """训练模型一个迭代周期（定义见第3章）"""
    # 将模型设置为训练模式
    if isinstance(net, torch.nn.Module):
        net.train()
    # 训练损失总和、训练准确度总和、样本数
    metric = Accumulator(3)
    # 每个epoch里，X是[256,1,28,28]的四维张量，代表256张图片，每张1通道，28*28像素
    # y是[256,]的一维张量，代表256张图片每张图片的真实标签
    for X, y in train_iter:
        # 计算梯度和损失，并更新参数
        # y_hat是(256,10)的张量，256张图片每张图片对应10个类别的预测值
        y_hat = net(X)
        # l是(256,)的张量，对每张图片进行预测的交叉熵损失值。l.sum()是总损失，l.mean()是平均损失，用此值进行梯度计算
        l = loss(y_hat, y)
        if isinstance(updater, torch.optim.Optimizer):
            # 使用PyTorch内置的优化器和损失函数
            updater.zero_grad()     # 清除上一次的梯度值 避免叠加上下面的数据所带来的梯度
            # 损失函数进行反向传播，求参数的梯度。
            # 应该是为了下面统一进行l.sum()，所以这里用l.mean()，否则nn.CrossEntropyLoss(reduction='none')时用默认的mean就可以了
            l.mean().backward()
            updater.step()          # 优化器步进，根据指定的优化算法进行参数的寻优
        else:
            # 使用定制的优化器和损失函数
            l.sum().backward()      # 自定义的sgd优化器，需要sum
            updater(X.shape[0])     # 这里的updater包装了之前的自定义sgd
        # 累加损失、准确率、样本总数
        metric.add(float(l.sum()), accuracy(y_hat, y), y.numel())
    # 总损失除以样本总数，得到平均损失。总准确率除以样本总数，得到平均准确率。
    return metric[0] / metric[2], metric[1] / metric[2]


def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater):
    """训练模型（定义见第3章）"""
    for epoch in range(num_epochs):
        train_metrics = train_epoch_ch3(net, train_iter, loss, updater)
        test_acc = evaluate_accuracy(net, test_iter)
        print(train_metrics, test_acc)
    train_loss, train_acc = train_metrics
    assert train_loss < 0.5, train_loss
    assert 1 >= train_acc > 0.7, train_acc
    assert 1 >= test_acc > 0.7, test_acc


lr = 0.1
def updater(batch_size):
    """使用自定义sgd作为优化器，传入参数batch_size，利用Python闭包特性使用外部变量W、b、lr，运行后直接更新W、b"""
    return d2l.sgd([W, b], lr, batch_size)


# 预测。模型简单，而且只有一层，很快就收敛到80%多的准确率了。
def predict_ch3(net, test_iter, n=20):
    """预测标签（定义见第3章）"""
    for X, y in test_iter:
        break
    trues = d2l.get_fashion_mnist_labels(y)
    preds = d2l.get_fashion_mnist_labels(net(X).argmax(axis=1))
    titles = [true + '--' + pred + f"--{'正确' if true == pred else '错误'}" for true, pred in zip(trues, preds)]
    print('\n'.join(titles[:n]))


# 必须有if __name__ == '__main__'，要不然从这个脚本里导入任何东西都会导致下列代码自动运行！
if __name__ == '__main__':
    # 训练10个迭代周期
    num_epochs = 10
    # 传入参数：模型（softmax）、训练数据、测试数据、交叉熵损失函数、迭代周期、优化器
    train_ch3(net, train_iter, test_iter, cross_entropy, num_epochs, updater)
    predict_ch3(net, test_iter)
