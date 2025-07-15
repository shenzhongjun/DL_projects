import torch
import torchvision
import time
import hashlib
import os
import tarfile
import zipfile
import requests
from torch.utils import data
from torchvision import transforms
from d2l import torch as d2l

DATA_HUB = dict()
DATA_URL = 'http://d2l-data.s3-accelerate.amazonaws.com/'
DATA_HUB['kaggle_house_train'] = (DATA_URL + 'kaggle_house_pred_train.csv',
                                  '585e9cc93e70b39160e7921475f9bcd7d31219ce')
DATA_HUB['kaggle_house_test'] = (DATA_URL + 'kaggle_house_pred_test.csv',
                                 'fa19780a7b011d9b009e8bff8e99922a8ee2eb90')

def download(name, cache_dir=os.path.join('/mnt/ssd1_2/work/deeplearning', 'data')):
    """下载一个DATA_HUB中的文件，返回本地文件名"""
    assert name in DATA_HUB, f"{name} 不存在于 {DATA_HUB}"
    url, sha1_hash = DATA_HUB[name]
    os.makedirs(cache_dir, exist_ok=True)
    fname = os.path.join(cache_dir, url.split('/')[-1])
    if os.path.exists(fname):
        sha1 = hashlib.sha1()   # 使用hashlib.sha1()创建一个SHA-1哈希对象
        with open(fname, 'rb') as f:
            while True:
                data = f.read(1048576)  # 以二进制方式打开文件，每次读取 1 MB 的数据并更新哈希值。
                if not data:
                    break
                sha1.update(data)
        if sha1.hexdigest() == sha1_hash:   # 如果文件的SHA-1值与sha1_hash一致，表示文件未被篡改
            return fname  # 命中缓存
    print(f'正在从{url}下载{fname}...')
    # stream=True 表示以流式方式下载以节省内存，verify=True 确保 HTTPS 连接的安全性。
    r = requests.get(url, stream=True, verify=True)
    with open(fname, 'wb') as f:
        f.write(r.content)
    return fname

def download_extract(name, folder=None):
    """下载并解压zip/tar文件"""
    fname = download(name)
    base_dir = os.path.dirname(fname)
    data_dir, ext = os.path.splitext(fname)
    if ext == '.zip':
        fp = zipfile.ZipFile(fname, 'r')
    elif ext in ('.tar', '.gz'):
        fp = tarfile.open(fname, 'r')
    else:
        assert False, '只有zip/tar文件可以被解压缩'
    fp.extractall(base_dir)
    return os.path.join(base_dir, folder) if folder else data_dir

def download_all():
    """下载DATA_HUB中的所有文件"""
    for name in DATA_HUB:
        download(name)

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


def load_data_fashion_mnist(batch_size, resize=None, trans=None):
    """下载Fashion-MNIST数据集，然后将其加载到内存中"""
    if not trans:
        # 通过ToTensor实例将图像数据从PIL类型变换成32位浮点数格式，并除以255使得所有像素的数值均在0～1之间
        trans = [transforms.ToTensor()]
        if resize:
            trans.insert(0, transforms.Resize(resize))
        trans = transforms.Compose(trans)
    else:
        trans = trans
    mnist_train = torchvision.datasets.FashionMNIST(
        root="../../../data", train=True, transform=trans, download=False)
    mnist_test = torchvision.datasets.FashionMNIST(
        root="../../../data", train=False, transform=trans, download=False)
    return (data.DataLoader(mnist_train, batch_size, shuffle=True,
                            num_workers=get_dataloader_workers()),  # 默认值是0，不开启多线程！Windows开多线程报错！
            data.DataLoader(mnist_test, batch_size, shuffle=False,
                            num_workers=get_dataloader_workers()))

def accuracy(y_hat, y):
    """计算预测正确的数量"""
    # y_hat是(256,10)的张量，代表一个批次对每个样本每个类别的预测值，y_hat.argmax(axis=1)后与y格式相同
    # y是256个值的张量，代表每个批次中256个预测值和256个真实值
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)  # 使用argmax获得每行中最大元素的索引来获得预测类别
    cmp = y_hat.type(y.dtype) == y  # 结果是一个包含0（错）和1（对）的张量
    return float(cmp.type(y.dtype).sum())  # 求和得到正确预测的数量


def evaluate_accuracy(net, data_iter, device):
    """计算在指定数据集上模型的精度"""
    if isinstance(net, torch.nn.Module):
        # 在PyTorch中，模型有两种模式：训练模式train()和评估模式eval()。
        # 在评估模式下，模型会禁用某些特定的行为，如Dropout和BatchNorm的训练行为，以确保评估时的结果是稳定的
        net.eval()
    metric = Accumulator(2)  # 正确预测数、预测总数
    with torch.no_grad():
        for X, y in data_iter:
            X, y = X.to(device), y.to(device)
            # y.numel()计算当前批次中标签y的元素数量，通常是批次的大小（即该批次中有多少个样本）。
            metric.add(accuracy(net(X), y), y.numel())
    return metric[0] / metric[1]


# print(evaluate_accuracy(net, test_iter))

def train_epoch_ch3(net, train_iter, loss, updater, device):
    """训练模型一个迭代周期（定义见第3章）"""
    # 将模型设置为训练模式
    if isinstance(net, torch.nn.Module):
        net.train()
    # 训练损失总和、训练准确度总和、样本数
    metric = Accumulator(3)
    # 每个epoch里，X是[256,1,28,28]的四维张量，代表256张图片，每张1通道，28*28像素
    # y是[256,]的一维张量，代表256张图片每张图片的真实标签
    for X, y in train_iter:
        X, y = X.to(device), y.to(device)
        # 计算梯度和损失，并更新参数
        # y_hat是(256,10)的张量，256张图片每张图片对应10个类别的预测值
        y_hat = net(X).to(device)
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
    return round(metric[0] / metric[2], 4), round(metric[1] / metric[2], 4)


def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater, device='cpu'):
    """训练模型（定义见第3章）"""
    for epoch in range(num_epochs):
        start_time = time.time()
        train_metrics = train_epoch_ch3(net, train_iter, loss, updater, device)
        test_acc = evaluate_accuracy(net, test_iter, device)
        end_time = time.time()  # 记录结束时间
        epoch_time = end_time - start_time  # 计算训练时间
        print(f"Epoch {epoch + 1}/{num_epochs}, "
              f"Train Metrics: {train_metrics}, "
              f"Test Accuracy: {test_acc}, "
              f"Epoch Time: {epoch_time:.2f} seconds")

    train_loss, train_acc = train_metrics
    assert train_loss < 0.6, train_loss     # 损失率应降低到0.6以下
    assert 1 >= train_acc > 0.7, train_acc  # 准确率应高于0.7
    assert 1 >= test_acc > 0.7, test_acc

def predict_ch3(net, test_iter, device, n=20):
    """预测标签（定义见第3章）"""
    # 将模型设置为测试模式
    if isinstance(net, torch.nn.Module):
        net.eval()
    for X, y in test_iter:
        X, y = X.to(device), y.to(device)
        break
    trues = d2l.get_fashion_mnist_labels(y)
    preds = d2l.get_fashion_mnist_labels(net(X).argmax(axis=1))
    titles = [true + '--' + pred + f"--{'正确' if true == pred else '错误'}" for true, pred in zip(trues, preds)]
    print('\n'.join(titles[:n]))
