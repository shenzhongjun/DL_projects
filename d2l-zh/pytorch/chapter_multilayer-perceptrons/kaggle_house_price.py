import numpy as np
import pandas as pd
import torch
from torch import nn
from d2l import torch as d2l
from data import download
import matplotlib.pyplot as plt

train_data = pd.read_csv(download('kaggle_house_train'))
test_data = pd.read_csv(download('kaggle_house_test'))

print(train_data.shape, test_data.shape)

# 训练集和验证集放到一起处理
all_features = pd.concat((train_data.iloc[:, 1:-1], test_data.iloc[:, 1:]))

# 若无法获得测试数据，则可根据训练数据计算均值和标准差
numeric_features = all_features.dtypes[all_features.dtypes != 'object'].index
all_features[numeric_features] = all_features[numeric_features].apply(
    lambda x: (x - x.mean()) / (x.std()))
# 在标准化数据之后，所有均值消失，因此我们可以将缺失值设置为0
all_features[numeric_features] = all_features[numeric_features].fillna(0)
# “Dummy_na=True”将“na”（缺失值）视为有效的特征值，并为其创建指示符特征
all_features = pd.get_dummies(all_features, dummy_na=True)

n_train = train_data.shape[0]
train_features = torch.tensor(all_features[:n_train].values, dtype=torch.float32)
test_features = torch.tensor(all_features[n_train:].values, dtype=torch.float32)
train_labels = torch.tensor(train_data.SalePrice.values.reshape(-1, 1), dtype=torch.float32)

in_features = train_features.shape[1]


class MyNetwork(nn.Module):
    def __init__(self, in_features, dropout_prob=0):
        super(MyNetwork, self).__init__()
        self.fc1 = nn.Linear(in_features, 512)
        self.dropout = nn.Dropout(dropout_prob)
        self.fc2 = nn.Linear(512, 1)
        # 初始化权重
        self._initialize_weights()

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def _initialize_weights(self):
        # 使用 Xavier 初始化方法
        nn.init.normal_(self.fc1.weight)        # xavier_uniform_
        nn.init.normal_(self.fc2.weight)        # normal_好一丢丢？
        # 偏置初始化为 0
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)


# 创建网络实例
net = MyNetwork(in_features)
# net = nn.Sequential(nn.Linear(in_features, 1))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = 'cpu'
net.to(device)  # 如果有gpu，放到gpu上运行。注意：训练和测试数据也要放上去！
train_features, test_features, train_labels = train_features.to(device), test_features.to(device), train_labels.to(device)
print(f'使用{device}进行计算。')

loss = nn.MSELoss()
def log_rmse(net, features, labels):
    # 为了在取对数时进一步稳定该值，将小于1的值设置为1
    features, labels = features.to(device), labels.to(device)
    preds = net(features)
    clipped_preds = torch.clamp(preds, 1, float('inf'))
    rmse = torch.sqrt(loss(torch.log(clipped_preds),
                           torch.log(labels)))
    return rmse


def train(net, train_features, train_labels, test_features, test_labels,
          num_epochs, learning_rate, weight_decay, batch_size):
    train_ls, test_ls = [], []
    train_iter = d2l.load_array((train_features, train_labels), batch_size)
    # 这里使用的是Adam优化算法，对初始学习率没那么敏感，但实测还是影响很大！
    optimizer = torch.optim.Adam(net.parameters(),
                                 lr=learning_rate,
                                 weight_decay=weight_decay)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    for epoch in range(num_epochs):
        for X, y in train_iter:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            l = loss(net(X), y)
            l.backward()
            optimizer.step()
            # scheduler.step()
        train_ls.append(log_rmse(net, train_features, train_labels).item())
        if test_labels is not None:
            test_ls.append(log_rmse(net, test_features, test_labels).item())
    return train_ls, test_ls


def get_k_fold_data(k, i, X, y):
    assert k > 1
    fold_size = X.shape[0] // k
    X_train, y_train = None, None
    for j in range(k):
        idx = slice(j * fold_size, (j + 1) * fold_size)
        X_part, y_part = X[idx, :], y[idx]
        if j == i:
            X_valid, y_valid = X_part, y_part
        elif X_train is None:
            X_train, y_train = X_part, y_part
        else:
            X_train = torch.cat([X_train, X_part], 0)
            y_train = torch.cat([y_train, y_part], 0)
    return X_train.to(device), y_train.to(device), X_valid.to(device), y_valid.to(device)


def k_fold(k, X_train, y_train, num_epochs, learning_rate, weight_decay,
           batch_size):
    train_l_sum, valid_l_sum = 0, 0
    for i in range(k):
        data = get_k_fold_data(k, i, X_train, y_train)
        net = MyNetwork(in_features)
        net.to(device)
        train_ls, valid_ls = train(net, *data, num_epochs, learning_rate,
                                   weight_decay, batch_size)
        train_l_sum += train_ls[-1]
        valid_l_sum += valid_ls[-1]
        if i == 0:
            d2l.plot(list(range(1, num_epochs + 1)), [train_ls, valid_ls],
                     xlabel='epoch', ylabel='rmse', xlim=[1, num_epochs],
                     legend=['train', 'valid'], yscale='log')
            plt.show()
        print(f'折{i + 1}，训练log rmse{float(train_ls[-1]):f}, '
              f'验证log rmse{float(valid_ls[-1]):f}')
    return train_l_sum / k, valid_l_sum / k


k, num_epochs, lr, weight_decay, batch_size = 5, 100, 0.1, 1, 128
train_l, valid_l = k_fold(k, train_features, train_labels, num_epochs, lr,
                          weight_decay, batch_size)
print(f'{k}-折验证: 平均训练log rmse: {float(train_l):f}, '
      f'平均验证log rmse: {float(valid_l):f}')


def train_and_pred(train_features, test_features, train_labels, test_data,
                   num_epochs, lr, weight_decay, batch_size):
    if torch.isnan(test_features).any() or torch.isinf(test_features).any():
        print("Input contains NaN or Inf!")
    net = MyNetwork(in_features)
    net.to(device)
    train_ls, _ = train(net, train_features, train_labels, None, None,
                        num_epochs, lr, weight_decay, batch_size)
    d2l.plot(np.arange(1, num_epochs + 1), [train_ls], xlabel='epoch',
             ylabel='log rmse', xlim=[1, num_epochs], yscale='log')
    plt.show()
    print(f'训练log rmse：{float(train_ls[-1]):f}')
    # 将网络应用于测试集。
    preds = net(test_features).detach().cpu().numpy()   # 注意先转移到CPU！
    # 将其重新格式化以导出到Kaggle
    test_data['SalePrice'] = pd.Series(preds.reshape(1, -1)[0])
    submission = pd.concat([test_data['Id'], test_data['SalePrice']], axis=1)
    print(submission.head())
    submission.to_csv('submission.csv', index=False)


train_and_pred(train_features, test_features, train_labels, test_data,
               num_epochs, lr, weight_decay, batch_size)


"""
提交历程：
1、2、3次提交无意中均未初始化模型，是为热启动
第一次提交4200多名，得分0.16730。参数：一个64单元线性层+relu激活+dropout 0.05+输出层，激活函数log_rmse，
正态分布标准化，4折, 120epoch, 0.09lr, 64batch。平均验证log rmse: 0.115567。上沐神论坛发现用log_rmse
激活会让模型偷懒，觉得价格高的房子预测偏差大点也没事。换成mse以后验证loss0.1476，接近官网得分，说明确实应该用mse
第二次提交1900多名，得分0.13688。参数：一个1024单元线性层+relu激活+dropout 0.1+输出层，激活函数mse，
正态分布标准化，5折, 100epoch, 0.01lr, 16batch。平均验证log rmse: 0.077401。
第二次提交1300多名，得分0.12946。参数：一个1024单元线性层+relu激活+dropout 0.1+输出层，激活函数mse，
正态分布标准化，5折, 100epoch, 0.01lr, 0.98weight_decay, 16batch。平均验证log rmse: 0.078179。
"""



