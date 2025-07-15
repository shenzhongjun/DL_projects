"""
第七章 现代卷积神经网络
"""

"""
-AlexNet
AlexNet的改进：
1. 丢弃法：控制模型，正则化
2. 激活函数用ReLU：支持更大的梯度，在零点处一阶导更好，数值稳定
3. 使用MaxPooling：输出值更大，梯度更大，训练更容易
AlexNet的影响：量变引起质变，改变观念，改变CV方法论（人工特征提取）。
QA经验分享：
1. 数据增强做多了效果反而变差很正常。
"""

# VGG无d2l版
import time
import torch
from torch import nn
import torchvision
from torchvision import transforms
from torch.utils import data


device = torch.device('cuda:0') if torch.cuda.device_count() >= 1 else torch.device('cpu')


def load_data_fashion_mnist(batch_size, resize=None):
    trans = [transforms.ToTensor()]
    if resize:
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)
    mnist_train = torchvision.datasets.FashionMNIST(
        root="../input/fashionmnist", train=True, transform=trans, download=False)
    mnist_test = torchvision.datasets.FashionMNIST(
        root="../input/fashionmnist", train=False, transform=trans, download=False)
    return (data.DataLoader(mnist_train, batch_size, shuffle=True,
                            num_workers=4),
            data.DataLoader(mnist_test, batch_size, shuffle=False,
                            num_workers=4))


def train(net, train_iter, test_iter, num_epochs, lr, device):
    def init_weights(m):
        if type(m) == nn.Linear:
            nn.init.xavier_uniform_(m.weight)
        elif type(m) == nn.Conv2d:
            nn.init.kaiming_normal_(m.weight)

    net.apply(init_weights)
    print('Training on:', device)
    net.to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    total_time = 0.0  # 记录总训练时间

    for epoch in range(num_epochs):
        start_time = time.time()
        net.train()
        train_loss, train_acc, train_total = 0.0, 0.0, 0

        for X, y in train_iter:
            optimizer.zero_grad()
            X, y = X.to(device), y.to(device)
            y_hat = net(X)
            loss = criterion(y_hat, y)
            loss.backward()
            optimizer.step()

            """
            训练数据统计:
            with torch.no_grad()：关闭梯度计算，减少显存占用。在 PyTorch 中，默认情况下所有操作都会记录梯度（用于反向传播）。
            但在统计训练结果时，我们不需要计算梯度，因此使用torch.no_grad()来禁用梯度计算。
            loss.item()：将损失值从张量转换为 Python 浮点数。y.size(0)：当前批次中样本的数量.
            loss.item() 是当前批次的平均损失，乘以 y.size(0) 得到当前批次的总损失。
            累加到 train_loss 中，以便后续计算整个 epoch 的平均损失。
            y_hat.argmax(1)：对模型的输出y_hat在维度1上取最大值对应的索引（即预测的类别）。
            y_hat.argmax(1) == y：将预测的类别与真实标签y进行比较，得到一个布尔张量
            .sum().item()：统计布尔张量中True的数量（即当前批次中预测正确的样本数），并将其转换为Python整数。
            """
            with torch.no_grad():
                train_loss += loss.item() * y.size(0)
                train_acc += (y_hat.argmax(1) == y).sum().item()
                train_total += y.size(0)

        """
        测试数据统计：
        net.eval()将模型设置为评估模式。在PyTorch中，某些层（如Dropout和BatchNorm）在训练和测试时的行为不同。
        eval()会确保这些层在测试时使用固定的行为（例如，Dropout不丢弃神经元，BatchNorm使用训练时统计的均值和方差）。
        test_acc += (y_hat.argmax(1) == y).sum().item()：统计当前批次中预测正确的样本数，并累加到 test_acc 中。
        test_total += y.size(0)：累加当前批次的样本数到 test_total 中
        """
        test_acc, test_total = 0.0, 0
        net.eval()
        with torch.no_grad():
            for X, y in test_iter:
                X, y = X.to(device), y.to(device)
                y_hat = net(X)
                test_acc += (y_hat.argmax(1) == y).sum().item()
                test_total += y.size(0)

        # 统计时间
        epoch_time = time.time() - start_time
        total_time += epoch_time

        # 输出结果
        print(f"Epoch {epoch + 1:<2} | Time: {epoch_time:.2f}s | "
              f"Train Loss: {train_loss / train_total:.4f} | Train Acc: {train_acc / train_total:.4f} | "
              f"Test Acc: {test_acc / test_total:.4f}")

    print(f"Total training time: {total_time:.2f}s")


def vgg_block(num_convs, in_channels, out_channels):
    layers = []
    for _ in range(num_convs):
        layers.append(nn.Conv2d(in_channels, out_channels,
                                kernel_size=3, padding=1))
        layers.append(nn.ReLU())
        in_channels = out_channels
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


def vgg(conv_arch):
    conv_blks = []
    in_channels = 1
    # 卷积层部分
    for (num_convs, out_channels) in conv_arch:
        conv_blks.append(vgg_block(num_convs, in_channels, out_channels))
        in_channels = out_channels

    return nn.Sequential(
        *conv_blks, nn.Flatten(),
        # 全连接层部分
        nn.Linear(out_channels * 7 * 7, 4096), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(4096, 4096), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(4096, 10))


conv_arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))
net = vgg(conv_arch)

ratio = 4
small_conv_arch = [(pair[0], pair[1] // ratio) for pair in conv_arch]
net = vgg(small_conv_arch)
X = torch.randn(size=(1, 1, 224, 224))
for blk in net:
    X = blk(X)
    print(blk.__class__.__name__, 'output shape:\t', X.shape)

lr, num_epochs, batch_size = 0.05, 10, 128
train_iter, test_iter = load_data_fashion_mnist(batch_size, resize=224)
train(net, train_iter, test_iter, num_epochs, lr, device)

# =========NiN==========
def nin_block(in_channels, out_channels, kernel_size, strides, padding):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, strides, padding),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=1), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=1), nn.ReLU())


net = nn.Sequential(
    nin_block(1, 96, kernel_size=11, strides=4, padding=0),
    nn.MaxPool2d(3, stride=2),
    nin_block(96, 256, kernel_size=5, strides=1, padding=2),
    nn.MaxPool2d(3, stride=2),
    nin_block(256, 384, kernel_size=3, strides=1, padding=1),
    nn.MaxPool2d(3, stride=2),
    nn.Dropout(0.5),
    # 标签类别数是10
    nin_block(384, 10, kernel_size=3, strides=1, padding=1),
    nn.AdaptiveAvgPool2d((1, 1)),
    # 将四维的输出转成二维的输出，其形状为(批量大小,10)
    nn.Flatten())

lr, num_epochs, batch_size = 0.1, 10, 128
train_iter, test_iter = load_data_fashion_mnist(batch_size, resize=224)
train(net, train_iter, test_iter, num_epochs, lr, device)