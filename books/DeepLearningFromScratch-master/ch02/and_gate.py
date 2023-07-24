# coding: utf-8
import numpy as np


def AND(x1, x2):
    x = np.array([x1, x2])      # 输入，只有0和1两种取值
    w = np.array([0.5, 0.5])    # 权重（控制输入信号的重要性）
    b = -0.7                    # 偏置（即阈值，控制神经元被激活的难易）   注：也有w1、w2、b统称为权重
    tmp = np.sum(w * x) + b     # 运算w1*x1+w2*x2+b
    if tmp <= 0:                # 值小于0，未激活
        return 0
    else:                       # 值大于0，激活
        return 1


if __name__ == '__main__':
    for xs in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        y = AND(xs[0], xs[1])
        print(str(xs) + " -> " + str(y))
