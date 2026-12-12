"""《地下水动力学》实验指导书 —— 公共函数模块。
由 实验指导书-2026.qmd 「求参辅助函数」节自动提取，与文档版本保持一致。
在各实验笔记本中使用：from common import *
"""

import numpy as np
import math
import scipy.special as sps
def initial_parameters(t, s, Q, r):
    """
    根据 Jacob 近似公式估算导水系数 T 和储水系数 S。
    参数:
        t : array, 时间数组 (单位需与抽水量 Q 一致，如 min)
        s : array, 降深数组 (m)
        Q : float, 抽水量 (m^3/min)
        r : float, 观测孔距离 (m)
    返回:
        T : float, 导水系数 (m^2/min)
        S : float, 储水系数 (无量纲)
        t0: float, 降深为零时的截距时间 (min)
        slope: float, s-lg(t) 直线段的斜率
    """
    # 按序列长度取中间相邻的两点
    idx = len(t) // 2 - 1
    # 也可按时间取中部相邻的两点
    # idx = np.argmin(np.abs(t / t[-1] - 0.5)) - 1
    slope = (s[idx+1] - s[idx]) / np.log10(t[idx+1] / t[idx])
    T = 0.183 * Q / slope
    t0 = t[idx] * 10**(-s[idx] / slope)
    S = 2.25 * T * t0 / r**2
    return T, S, t0, slope

def setup_matplotlib(tick_in=False):
    """配置 Matplotlib 全局字体与数学公式显示，
    避免中文乱码与负号显示错误。"""
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Times New Roman']
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.unicode_minus'] = False
    if tick_in:
        plt.rcParams['xtick.direction'] = 'in'
        plt.rcParams['ytick.direction'] = 'in'

def hantush_jacob(u, beta):
    """计算 Hantush-Jacob 井函数 W(u, beta)；
    beta=0 时退化为 Theis 井函数 W(u)=exp1(u)。"""
    def wellfunc(u_val, beta_val):
        if u_val < 0:
            return np.nan
        if u_val == 0:
            return 2.0 * sps.k0(beta_val)
        if beta_val <= 2 * np.sqrt(u_val):
            W = 0.0
            n = 0
            term = sps.expn(1, u_val)
            while np.abs(term) > 1e-10:
                W += term
                n += 1
                if n == 1:
                    r = -beta_val**2 / (4 * u_val)
                else:
                    r *= -beta_val**2 / (4 * u_val) / n
                term = r * sps.expn(n + 1, u_val)
            return W
        else:
            W = 2.0 * sps.k0(beta_val)
            n = 0
            term = sps.expn(1, beta_val**2 / (4 * u_val))
            while np.abs(term) > 1e-10:
                W -= term
                n += 1
                if n == 1:
                    r = -u_val
                else:
                    r *= -u_val / n
                term = r * sps.expn(n + 1, beta_val**2 / (4 * u_val))
            return W
    return np.vectorize(wellfunc)(u, beta)

def plot_type_curves(ax, betas, labels, linestyles):
    """在双对数坐标系中绘制 Theis/Hantush-Jacob 标准曲线族
    （beta=0 即 Theis 曲线）。"""
    ax.set(xscale="log", yscale="log",
           xlim=(1e-1, 1e4), ylim=(1e-2, 10.0),
           xlabel=r"$\lg\,(1/u)$", ylabel=r"$\lg\,W$")
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="#505050")
    ax.grid(True, which="minor", linestyle="-", linewidth=0.4, color="#808080")
    ax.set_aspect('equal')
    x_curve = 10**np.linspace(-1, 4, 51)
    for b, lab, ls in zip(betas, labels, linestyles):
        ax.plot(x_curve, hantush_jacob(1 / x_curve, b), label=lab, linestyle=ls)

def setup_semilog_axes(ax, t, ymax, ymin=0.0,
                       xlabel=r'$\lg\,t\,(min)$', ylabel=r'$s\,(m)$',
                       label_family=None):
    """配置单对数坐标轴（x 对数），自动取整 x 范围并绘制主次网格。"""
    imin = math.floor(math.log10(min(t)))
    imax = math.ceil(math.log10(max(t)))
    ax.set(xscale="log", xlim=(10**imin, 10**imax), ylim=(ymin, ymax))
    if label_family:
        ax.set_xlabel(xlabel, fontfamily=label_family)
        ax.set_ylabel(ylabel, fontfamily=label_family)
    else:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="#505050")
    ax.grid(True, which="minor", linestyle="-", linewidth=0.4, color="#808080")
