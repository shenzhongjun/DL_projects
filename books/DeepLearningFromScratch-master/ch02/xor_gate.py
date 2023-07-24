# coding: utf-8
from and_gate import AND
from or_gate import OR
from nand_gate import NAND

# 多层感知机，s1第一层，s2第二层，共同实现异或门（仅一方为1时成立）
# 单层感知机无法实现异或门，加一层就能实现了
# 理论上2层感知机（使用非线性函数）可以表示任意函数
# 理论上感知机通过叠加层能进行非线性表示（异或门是非线性的、与门和或门是线性的），甚至可进行计算机处理
# 【感知机的权重是人工设定的，神经网络可以从数据中学习权重】
def XOR(x1, x2):
    s1 = NAND(x1, x2)
    s2 = OR(x1, x2)
    y = AND(s1, s2)
    return y


if __name__ == '__main__':
    for xs in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        y = XOR(xs[0], xs[1])
        print(str(xs) + " -> " + str(y))