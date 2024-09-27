# --------------------微积分---------------------
# %matplotlib inline
# import numpy as np
# from matplotlib_inline import backend_inline
# from d2l import torch as d2l
#
#
# def f(x):
#     return 3 * x ** 2 - 4 * x
#
# def numerical_lim(f, x, h):
#     return (f(x + h) - f(x)) / h
#
# h = 0.1
# for i in range(5):
#     print(f'h={h:.5f}, numerical limit={numerical_lim(f, 1, h):.5f}')
#     h *= 0.1
#
# def use_svg_display():  #@save
#     """使用svg格式在Jupyter中显示绘图"""
#     backend_inline.set_matplotlib_formats('svg')
#
# def set_figsize(figsize=(3.5, 2.5)):  #@save
#     """设置matplotlib的图表大小"""
#     use_svg_display()
#     d2l.plt.rcParams['figure.figsize'] = figsize
#
# #@save
# def set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend):
#     """设置matplotlib的轴"""
#     axes.set_xlabel(xlabel)
#     axes.set_ylabel(ylabel)
#     axes.set_xscale(xscale)
#     axes.set_yscale(yscale)
#     axes.set_xlim(xlim)
#     axes.set_ylim(ylim)
#     if legend:
#         axes.legend(legend)
#     axes.grid()
#
# #@save
# def plot(X, Y=None, xlabel=None, ylabel=None, legend=None, xlim=None,
#          ylim=None, xscale='linear', yscale='linear',
#          fmts=('-', 'm--', 'g-.', 'r:'), figsize=(3.5, 2.5), axes=None):
#     """绘制数据点"""
#     if legend is None:
#         legend = []
#
#     set_figsize(figsize)
#     axes = axes if axes else d2l.plt.gca()
#
#     # 如果X有一个轴，输出True
#     def has_one_axis(X):
#         return (hasattr(X, "ndim") and X.ndim == 1 or isinstance(X, list)
#                 and not hasattr(X[0], "__len__"))
#
#     if has_one_axis(X):
#         X = [X]
#     if Y is None:
#         X, Y = [[]] * len(X), X
#     elif has_one_axis(Y):
#         Y = [Y]
#     if len(X) != len(Y):
#         X = X * len(Y)
#     axes.cla()
#     for x, y, fmt in zip(X, Y, fmts):
#         if len(x):
#             axes.plot(x, y, fmt)
#         else:
#             axes.plot(y, fmt)
#     set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
#
# x = np.arange(0, 3, 0.1)
# plot(x, [f(x), 2 * x - 3], 'x', 'f(x)', legend=['f(x)', 'Tangent line (x=1)'])
# d2l.plt.savefig("plot1.png", dpi=300, bbox_inches='tight')

# ------------------------------自动求导--------------------------------
# import torch
#
# x = torch.arange(4.0)
# print(x)
# x.requires_grad_(True)  # 等价于x=torch.arange(4.0,requires_grad=True)
# print(x.grad)  # 默认值是None
# y = 2 * torch.dot(x, x)
# print(y)
# y.backward()
# print(x.grad)
# x.grad == 4 * x
# # 在默认情况下，PyTorch会累积梯度，我们需要清除之前的值
# x.grad.zero_()
# y = x.sum()
# y.backward()
# print(x.grad)
#
# # 对非标量调用backward需要传入一个gradient参数，该参数指定微分函数关于self的梯度。
# # 本例只想求偏导数的和，所以传递一个1的梯度是合适的
# x.grad.zero_()
# y = x * x
# # 等价于y.backward(torch.ones(len(x)))
# y.sum().backward()
# print(x.grad)
#
# # 分离计算
# x.grad.zero_()
# y = x * x
# u = y.detach()
# z = u * x
#
# z.sum().backward()
# print(x.grad, x.grad == u)
#
# x.grad.zero_()
# y.sum().backward()
# x.grad == 2 * x
# print(x.grad)
#
# # 控制流的梯度计算
# def f(a):
#     b = a * 2
#     while b.norm() < 1000:
#         b = b * 2
#     if b.sum() > 0:
#         c = b
#     else:
#         c = 100 * b
#     return c
#
# a = torch.randn(size=(), requires_grad=True)
# d = f(a)
# d.backward()
# d.backward()
# print(a.grad, d/a)

# ----------------------基本概率论--------------------

