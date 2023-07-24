# coding: utf-8
import sys, os
sys.path.append(os.pardir)  # 为了导入父目录的文件而进行的设定
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from two_layer_net import TwoLayerNet

# 读入数据
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)



# 超参数
train_size = x_train.shape[0]
batch_size = 100    # 设定mini batch大小，设定500比100效果更差，只有0.94，且更慢！
hidden_size = 200   # 书中是50，200明显好于50。准确率上升更快，最终达0.99、0.98
iters_num = 10000  # 适当设定循环的次数，设定5w比1w效果更好，能达0.98、0.97，但明显慢
# 学习率，0.01时准确性比0.1更慢升高，且最终只达0.86，需配合其它参数。0.2时可达0.96，比0.1略好。
# 1时更快达到0.9以上，且最终训练集达0.98，测试集0.97。
# 过大或过小的学习率都可能导致训练不稳定或性能下降。一种常见的策略是从一个较大的学习率开始训练，然后逐渐降低学习率，
# 以便在训练的早期阶段快速接近最优解，然后在接近最优解时减小学习率以更细致地调整参数。
learning_rate = 1


# 初始化神经网络
# 网络结构决定了模型的表达能力和学习能力。复杂的网络结构可能更容易拟合复杂的数据，但也更容易过拟合。
network = TwoLayerNet(input_size=784, hidden_size=200, output_size=10)

train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = max(train_size / batch_size, 1)

for i in range(iters_num):
    # 获取mini-batch
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]
    
    # 计算梯度
    # grad = network.numerical_gradient(x_batch, t_batch)       # 数值微分法，仅作演示，实际使用反向传播
    # 每个迭代中神经网络中的所有节点的权重和偏置都会更新一次。
    # 在神经网络的训练过程中，通过反向传播算法计算损失函数对于每个参数（权重和偏置）的梯度，并使用梯度下降等优化算法来更新参数的值。
    # 具体来说，每个迭代周期（epoch）中，以下步骤被重复执行：
    #     前向传播：使用当前的参数值进行一次前向传播，计算模型的输出。
    #     计算损失：将模型的输出与实际标签进行比较，计算损失函数的值，衡量模型的预测误差。
    #     反向传播：根据损失函数对于每个参数的梯度，通过反向传播算法计算出梯度值。
    #     更新参数：使用梯度下降等优化算法，根据梯度值和学习率，更新每个参数的值。
    # 这个过程将重复多次，直到达到预设的迭代次数或满足停止准则（例如达到一定的精度或损失收敛）。
    # 通过每次迭代更新所有节点的权重和偏置，神经网络可以逐步优化参数，使模型的预测结果逼近实际标签，从而提高模型的性能。
    grad = network.gradient(x_batch, t_batch)
    
    # 更新参数
    for key in ('W1', 'b1', 'W2', 'b2'):
        # 学习率可以理解为控制每次参数更新的步长或者调整的大小。较大的学习率会使参数在每次更新时移动更远的距离，
        # 可能导致模型在参数空间中跳过最优解或震荡不收敛。而较小的学习率会使参数更新步长较小，可能导致收敛速度过慢。
        network.params[key] -= learning_rate * grad[key]
    
    loss = network.loss(x_batch, t_batch)       # 计算损失
    train_loss_list.append(loss)
    
    if i % iter_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        print("train acc, test acc | " + str(train_acc) + ", " + str(test_acc))

# 绘制图形
markers = {'train': 'o', 'test': 's'}
x = np.arange(len(train_acc_list))
plt.plot(x, train_acc_list, label='train acc')
plt.plot(x, test_acc_list, label='test acc', linestyle='--')
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.ylim(0, 1.0)
plt.legend(loc='lower right')
plt.show()