# 附  录

附录汇集了《地下水动力学》学习中必需的数学工具、推导细节和数值方法，旨在帮助读者深入理解正文中所涉及的复杂解析方法。内容包括：勘误表、半无限边界的定解问题、Bessel函数、Theis模型的三种解法及Laplace变换与数值反演。附录不仅提供严谨的数学推导，还着重于揭示各数学工具与地下水实际问题之间的物理联系。

## A. 勘误表

《地下水动力学》（第三版）勘误表

薛禹群, 吴吉春. 地下水动力学[M]. 3版. 北京: 地质出版社, 2010.




| 页码 | 行 | 列 | 错误 | 更正 |
|:---:|:---:|:---:|:---|:---|
| 4 | 5 | 1 | $\rho_{0}e^{-\beta(p-p_{0})}$ | $\rho_{0}e^{\beta(p-p_{0})}$ |
| 20 | 12 | 20 | $\theta_{2}=90^{\circ}$ | $\theta_{1}=90^{\circ}$ |
| 24 | 20 | 21 | 异性 | 同性 |
| 27 | 4 | 6 | 单位宽度的流量 | 总流量 |
| 31 | 9 | -6 | $\frac{\partial\rho}{\partial t}$ | $\frac{\partial p}{\partial t}$ |
| 45 | -1 | -1 | $q=K_{1}\frac{H_{1}-H}{m_{1}}$ | $q=-K_{1}\frac{H_{1}-H}{m_{1}}$ |
| 63 | 4 | 1 | 2.1.1 | 2.2.1 |
| 101 | 1 | -1 | $\int_{0}^{\infty}{\frac{\partial s}{\partial r}rJ_{0}(\beta r)dr}$ | $\int_{0}^{\infty}{\frac{\partial s}{\partial t}rJ_{0}(\beta r)dr}$ |
| 101 | 3 | 1 | $\int_{0}^{\infty}{\frac{\partial s}{\partial r}rJ_{0}(\beta r)dr}$ | $\int_{0}^{\infty}{\frac{\partial s}{\partial t}rJ_{0}(\beta r)dr}$ |
| 107 | 1 | 1 | $\frac{\partial s}{\partial t}$ | $\frac{\partial s}{\partial r}$ |
| 107 | 2 | 1 | $r\frac{\partial s}{\partial t}$ | $r\frac{\partial s}{\partial r}$ |
| 111 | 1 | 1 | 图4.6标注数据有误 | — |
| 112 | -10 | 1 | $-\frac{2.3Q}{4\pi T}$ | $-\frac{2.3Q}{2\pi T}$ |
| 127 | 6 | 1 | $T=\frac{2.3Q}{2\pi i_{p}}e^{-\frac{r}{B}}$ | $T=\frac{2.3Q}{4\pi i_{p}}e^{-\frac{r}{B}}$ |
| 137 | 1 | 1 | $r/D=0.08$ | $r/D=0.8$ |
| 137 | -14 | 1 | $r/D=0.08$ | $r/D=0.8$ |
| 137 | 5 | -7 | 0.144 | 0.114 |
| 137 | 6 | -7 | 0.114 | 0.144 |
: 表 A-1　勘误表 {tbl-colwidths="[10,10,10,30,40]"}

64 页第 14 行（2.37）式更正为下式：
$$
\begin{aligned}
u(x,t) &= \frac{\Delta(h_{0,t}^2)}{2}\cdot\frac{2}{\pi}\sum\nolimits_{n=1}^{\infty}\left\lbrack\frac{1}{n}\sin\left(\frac{n\pi x}{l}\right)\left(1-e^{-\left(\frac{n\pi}{l}\right)^2at}\right)\right\rbrack \\
&\quad + \frac{\Delta(h_{l,t}^2)}{2}\cdot\frac{2}{\pi}\sum\nolimits_{n=1}^{\infty}\left\lbrack\frac{(-1)^{n+1}}{n}\sin\left(\frac{n\pi x}{l}\right)\left(1-e^{-\left(\frac{n\pi}{l}\right)^2at}\right)\right\rbrack
\end{aligned}
\tag{A-1}
$$

163 页倒数第 5 行（5.39）式更正为：
$$
s = \tfrac{Q}{4\pi T}\left\lbrace\tfrac{4\pi}{l}\sqrt{\tfrac{Tt}{S}}f(\lambda) + \ln\left(\tfrac{e^{\frac{2\pi y}{l}}}{4\left\lbrack\cosh\frac{\pi y}{l}-\cos\frac{\pi(x+a)}{l}\right\rbrack\left\lbrack\cosh\frac{\pi y}{l}-\cos\frac{\pi(x-a)}{l}\right\rbrack}\right)\right\rbrace
\tag{A-2}
$$

170 页第 10 行公式更正为：
$$
\begin{aligned}
D &= \frac{m_{2}}{\tfrac{1}{2a_{2}}\left(2\lg\frac{4m_{2}}{r_{w}}-A_{2}\right)-\lg\frac{4m_{2}}{R}} \\
s(r,t) &= \tfrac{Q}{4\pi T}\left[W(u)+\xi_{b}\left(u,\tfrac{l}{M},\tfrac{r}{M}\right)\right]
\end{aligned}
\tag{A-3}
$$

## B. 半无限边界的定解问题
$$
\begin{cases}
\frac{\partial u}{\partial t}=a\frac{\partial^2 u}{\partial x^2} & 0\le x<\infty,\ t>0 \\
\mathrm{IC}:\ u(x,0)=0 & 0\le x<\infty \\
\mathrm{BC}:\ u(0,t)=u_1,\ u(\infty,t)=0 & t>0
\end{cases}
\tag{B-1}
$$

令下游水位保持不变（即 $u_2=0$），仅上游保持定水头 $u_1$，并取河间地块长度 $l\to\infty$：
$$
u(x,t)=u_1\left[1-\frac{x}{l}-\frac{2}{\pi}\sum_{n=1}^\infty \frac{1}{n}\sin\left(\frac{n\pi}{l}x\right)\mathrm{e}^{-\left(\frac{n\pi}{l}\right)^2 at}\right]
\tag{B-2}
$$

记离散变量 $\xi_n=\frac{n\pi}{l}$，步长 $\Delta\xi_n=\xi_{n+1}-\xi_n=\frac{\pi}{l}$，改写得：
$$
\frac{u}{u_1}=1-\frac{x}{l}-\frac{2}{\pi}\sum_{n=1}^\infty \frac{\sin(\xi_n x)}{\xi_n}\mathrm{e}^{-\xi_n^2 at}\Delta\xi_n
\tag{B-3}
$$

令 $l\to\infty$，则 $\Delta\xi_n\to0$，级数转化为积分：
$$
\frac{u}{u_1}=1-\frac{2}{\pi}\int_0^\infty \frac{\sin(\xi x)}{\xi}\mathrm{e}^{-\xi^2 at}\mathrm{d}\xi
\tag{B-4}
$$

$$
\mathrm{erf}(x)=\frac{2}{\sqrt{\pi}}\int_0^x \mathrm{e}^{-u^2}\mathrm{d}u
\tag{B-5}
$$

$$
\mathrm{erfc}(x)=\frac{2}{\sqrt{\pi}}\int_x^\infty \mathrm{e}^{-u^2}\mathrm{d}u=1-\mathrm{erf}(x)
\tag{B-6}
$$

$$
\int_0^\infty \mathrm{e}^{-x^2}\mathrm{d}x=\frac{\sqrt{\pi}}{2}
\tag{B-7}
$$

$$
\int_0^\infty \mathrm{e}^{-a^2x^2}\cos(bx)\mathrm{d}x=\frac{\sqrt{\pi}}{2a}\mathrm{e}^{-\frac{b^2}{4a^2}},\ a>0
\tag{B-8}
$$

$$
\int_0^\infty \frac{\sin(bx)}{x}\mathrm{e}^{-a^2x^2}\mathrm{d}x=\frac{\pi}{2}\mathrm{erf}\left(\frac{b}{2a}\right)
\tag{B-9}
$$

**式（B-8）的证明：**

设含参数积分
$$
\varphi(x)=\int_0^\infty \mathrm{e}^{-t^2}\cos(2tx)\mathrm{d}t
\tag{B-10}
$$

对参数求导并分部积分：
$$
\begin{aligned}
\frac{\mathrm{d}\varphi}{\mathrm{d}x} &= -2\int_0^\infty t\mathrm{e}^{-t^2}\sin(2tx)\mathrm{d}t \\
&= \left.\mathrm{e}^{-t^2}\sin(2tx)\right|_0^\infty -2x\int_0^\infty \mathrm{e}^{-t^2}\cos(2tx)\mathrm{d}t \\
&= -2x\varphi(x)
\end{aligned}
\tag{B-11}
$$

得到一阶常微分方程
$$
\frac{\mathrm{d}\varphi}{\mathrm{d}x}+2x\varphi=0
\tag{B-12}
$$

通解 $\varphi(x)=C\mathrm{e}^{-x^2}$，代入初值 $\varphi(0)=\displaystyle\int_0^\infty \mathrm{e}^{-t^2}\mathrm{d}t=\frac{\sqrt{\pi}}{2}$，得
$$
\int_0^\infty \mathrm{e}^{-t^2}\cos(2tx)\mathrm{d}t=\frac{\sqrt{\pi}}{2}\mathrm{e}^{-x^2}
\tag{B-13}
$$

作变量替换 $t=au\ (a>0),\ x=\frac{b}{2a}$，化简即证式（B-8）。

**式（B-9）的证明：**

将式（B-8）两侧对 $b$ 在区间 $[0,\beta]$ 积分：
$$
\begin{aligned}
\int_0^\infty \mathrm{e}^{-a^2x^2}\frac{\sin\beta x}{x}\mathrm{d}x &= \frac{\sqrt{\pi}}{2a}\int_0^\beta \mathrm{e}^{-\frac{b^2}{4a^2}}\mathrm{d}b \\
&= \frac{\pi}{2}\mathrm{erf}\left(\frac{\beta}{2a}\right)
\end{aligned}
\tag{B-14}
$$

替换符号 $\beta\to b$ 即得式（B-9）。

**模型（A-1）解析解：**

将式（B-9）代入积分式（B-4）化简：
$$
\begin{aligned}
\frac{u}{u_1} &= 1-\frac{2}{\pi}\int_0^\infty \frac{\sin(\xi x)}{\xi}\mathrm{e}^{-\xi^2 at}\mathrm{d}\xi \\
&= 1-\mathrm{erf}\left(\frac{x}{2\sqrt{at}}\right) = \mathrm{erfc}\left(\frac{x}{2\sqrt{at}}\right)
\end{aligned}
\tag{B-15}
$$

最终解析解：
$$
u(x,t)=u_1\,\mathrm{erfc}\left(\frac{x}{2\sqrt{at}}\right)
\tag{B-16}
$$

## C. 贝塞尔方程与贝塞尔函数

**标准 $n$ 阶贝塞尔方程：**
$$
x^2\frac{\mathrm{d}^2y}{\mathrm{d}x^2}+x\frac{\mathrm{d}y}{\mathrm{d}x}+(x^2-n^2)y=0
\tag{C-1}
$$

通解为两类贝塞尔函数线性组合：
$$
y(x)=C_1J_n(x)+C_2Y_n(x)
\tag{C-2}
$$

$J_n(x)$ 为第一类贝塞尔函数，$Y_n(x)$ 为第二类贝塞尔函数。

**修正 $n$ 阶贝塞尔方程（虚宗量）：**
$$
x^2\frac{\mathrm{d}^2y}{\mathrm{d}x^2}+x\frac{\mathrm{d}y}{\mathrm{d}x}-(x^2+n^2)y=0
\tag{C-3}
$$

对应通解
$$
y(x)=C_1I_n(x)+C_2K_n(x)
\tag{C-4}
$$

$I_n(x)$ 为第一类修正贝塞尔函数，$K_n(x)$ 为第二类修正贝塞尔函数。

贝塞尔函数是一类典型特殊函数。18世纪中叶瑞士的丹尼尔·伯努利在悬链振动问题中得到整数阶特例；雅各布·伯努利（丹尼尔的叔叔）、欧拉、拉格朗日完善相关基础性质；1817年德国的贝塞尔在三体引力运动研究中建立完整系统理论，该函数由此得名。第一类贝塞尔函数 $J_n(x)$ 的幅值以 $\frac{1}{\sqrt{x}}$ 速率衰减，形态近似正、余弦振荡；零点无严格周期，随自变量增大，零点间距逐步趋近周期分布。第二类贝塞尔函数 $Y_n(x)$ 又称诺伊曼函数，$x=0$ 处存在无穷奇点。第一类修正贝塞尔函数 $I_n(x)$ 整体呈指数增长形态。第二类修正贝塞尔函数 $K_n(x)$ 整体呈指数衰减形态。

```{python}
#| fig-align: center
#| fig-cap: "图 C-1　贝塞尔函数的图形"
#| echo: false
import numpy as np
from scipy.special import jv, yn, iv, kv
import matplotlib.pyplot as plt
plt.rcParams['mathtext.fontset'] = 'stix'  
plt.rcParams['axes.unicode_minus'] = False
# 通用绘图参数统一定义，减少重复代码
line_width = 1
grid_alpha = 0.3
hline_alpha = 0.6
# J_n(x) 
x_j = np.linspace(0.01, 20, 2000)
n_list = [0, 1, 2, 3]
labels = [r'$J_0(x)$', r'$J_1(x)$', r'$J_2(x)$', r'$J_3(x)$']
fig1, ax1 = plt.subplots(figsize=(5,3))
for n, lab in zip(n_list, labels):
    ax1.plot(x_j, jv(n, x_j), label=lab, lw=line_width)
ax1.axhline(y=0, c='k', lw=0.8, alpha=hline_alpha)
ax1.set(xlim=(0, 20), xlabel=r'$x$', ylabel=r'$J_n(x)$')
ax1.set_title(r'第一类贝塞尔函数 $J_n(x)$', fontfamily="SimHei")
ax1.legend(loc="best", framealpha=0.9, title="图例",title_fontproperties={'family': 'SimHei'})
ax1.grid(alpha=grid_alpha, ls="-")
fig1.tight_layout()

# Y_n(x) 第二类贝塞尔 
x_y = np.linspace(0.01, 20, 3000)
labels = [r'$Y_0(x)$', r'$Y_1(x)$', r'$Y_2(x)$', r'$Y_3(x)$']
fig2, ax2 = plt.subplots(figsize=(5,3))
for n, lab in zip(n_list, labels):
    ax2.plot(x_y, yn(n, x_y), label=lab, lw=line_width)
ax2.axhline(y=0, c='k', lw=0.8, alpha=hline_alpha)
ax2.set(xlim=(0, 20), ylim=(-2, 2), xlabel=r'$x$', ylabel=r'$Y_n(x)$')
ax2.set_title(r'第二类贝塞尔函数 $Y_n(x)$', fontfamily="SimHei")
ax2.legend(loc="best", framealpha=0.9, title="图例",title_fontproperties={'family': 'SimHei'})
ax2.grid(alpha=grid_alpha, ls="-")
fig2.tight_layout()

# I_n(x) 第一类修正贝塞尔 
x_i = np.linspace(0, 5, 2000)
labels = [r'$I_0(x)$', r'$I_1(x)$', r'$I_2(x)$', r'$I_3(x)$']
fig3, ax3 = plt.subplots(figsize=(5,3))
for n, lab in zip(n_list, labels):
    ax3.plot(x_i, iv(n, x_i), label=lab, lw=line_width)
ax3.axhline(0, c='k', lw=0.8, alpha=hline_alpha)
ax3.set(xlim=(0, 4), ylim=(0, 4), xlabel=r"$x$", ylabel=r"$I_n(x)$")
ax3.set_title(r'第一类修正贝塞尔函数 $I_n(x)$', fontfamily="SimHei")
ax3.legend(loc="best", framealpha=0.9, title="图例",title_fontproperties={'family': 'SimHei'})
ax3.grid(alpha=grid_alpha, ls="-")
fig3.tight_layout()

# K_n(x) 第二类修正贝塞尔 
x_k = np.linspace(0.01, 5, 3000)
labels = [r'$K_0(x)$', r'$K_1(x)$', r'$K_2(x)$', r'$K_3(x)$']
fig4, ax4 = plt.subplots(figsize=(5,3))
for n, lab in zip(n_list, labels):
    ax4.plot(x_k, kv(n, x_k), label=lab, lw=line_width)
ax4.axhline(y=0, c='k', lw=0.8, alpha=hline_alpha)
ax4.set(xlim=(0, 4), ylim=(0, 4), xlabel=r"$x$", ylabel=r"$K_n(x)$")
ax4.set_title(r'第二类修正贝塞尔函数 $K_n(x)$', fontfamily="SimHei")
ax4.legend(loc="best", framealpha=0.9, title="图例",title_fontproperties={'family': 'SimHei'})
ax4.grid(alpha=grid_alpha, ls="-")
fig4.tight_layout() 

plt.show()
```

| $J_{n}(x)$ | $Y_{n}(x)$ |
|:----------|:-----------|
| $J_{-n}(x)=(-1)^nJ_n(x),\ n\text{为整数}$ | $Y_{-n}(x)=(-1)^nY_n(x),\ n\text{为整数}$ |
| $J_{n-1}(x)+J_{n+1}(x)=\frac{2n}{x}J_{n}(x)$ | $Y_{n-1}(x)+Y_{n+1}(x)=\frac{2n}{x}Y_{n}(x)$ |
| $J_{n-1}(x)-J_{n+1}(x)=2J'_n(x)$ | $Y_{n-1}(x)-Y_{n+1}(x)=2Y'_n(x)$ |
| $\frac{\mathrm{d}}{\mathrm{d}x}\big[x^{-n}J_n(x)\big]=-x^{-n}J_{n+1}(x)$ | $\frac{\mathrm{d}}{\mathrm{d}x}\big[x^{-n}Y_n(x)\big]=-x^{-n}Y_{n+1}(x)$ |
| $\frac{\mathrm{d}}{\mathrm{d}x}\big[x^nJ_n(x)\big]=x^nJ_{n-1}(x)$ | $\frac{\mathrm{d}}{\mathrm{d}x}\big[x^nY_n(x)\big]=x^nY_{n-1}(x)$ |
| $\frac{\mathrm{d}}{\mathrm{d}x}\big[J_0(x)\big]=-J_1(x)$ | $\frac{\mathrm{d}}{\mathrm{d}x}\big[Y_0(x)\big]=-Y_1(x)$ |
: 表 C-1　贝塞尔函数性质 {tbl-colwidths="[50,50]"}

| $I_{n}(x)$ | $K_{n}(x)$ |
|:----------|:-----------|
| $I_{-n}(x)=I_n(x),\ n\text{为整数}$ | $K_{-n}(x)=K_n(x),\ n\text{为整数}$ |
| $I_{n-1}(x)-I_{n+1}(x)=\frac{2n}{x}I_{n}(x)$ | $K_{n-1}(x)-K_{n+1}(x)=-\frac{2n}{x}K_{n}(x)$ |
| $I_{n-1}(x)+I_{n+1}(x)=2I'_n(x)$ | $K_{n-1}(x)+K_{n+1}(x)=-2K'_n(x)$ |
| $\frac{\mathrm{d}}{\mathrm{d}x}\big[x^{-n}I_n(x)\big]=x^{-n}I_{n+1}(x)$ | $\frac{\mathrm{d}}{\mathrm{d}x}\big[x^{-n}K_n(x)\big]=-x^{-n}K_{n+1}(x)$ |
| $\frac{\mathrm{d}}{\mathrm{d}x}\big[x^nI_n(x)\big]=x^nI_{n-1}(x)$ | $\frac{\mathrm{d}}{\mathrm{d}x}\big[x^nK_n(x)\big]=-x^nK_{n-1}(x)$ |
| $\frac{\mathrm{d}}{\mathrm{d}x}\big[I_0(x)\big]=I_1(x)$ | $\frac{\mathrm{d}}{\mathrm{d}x}\big[K_0(x)\big]=-K_1(x)$ |
: 表 C-2　修正贝塞尔函数性质 {tbl-colwidths="[50,50]"}

| $x\to0$ | $x\to\infty$ |
|:-------|:-------------|
| $J_n(x)\approx\frac{1}{\Gamma(1+n)}\left(\frac{x}{2}\right)^n,\ n\ge0$ | $J_n(x)\approx\sqrt{\frac{2}{\pi x}}\cos\left(x-\frac{n\pi}{2}-\frac{\pi}{4}\right)$ |
| $Y_0(x)\approx\frac{2}{\pi}\left(\ln\frac{x}{2}+\gamma\right)$ | $Y_n(x)\approx\sqrt{\frac{2}{\pi x}}\sin\left(x-\frac{n\pi}{2}-\frac{\pi}{4}\right)$ |
| $Y_n(x)\approx-\frac{\Gamma(n)}{\pi}\left(\frac{2}{x}\right)^n,\ n>0$ | $I_n(x)\approx\frac{1}{\sqrt{2\pi x}}e^x$ |
| $I_n(x)\approx\frac{1}{\Gamma(1+n)}\left(\frac{x}{2}\right)^n$ | $K_n(x)\approx\sqrt{\frac{\pi}{2x}}e^{-x}$ |
| $K_0(x)\approx-\ln\frac{x}{2}-\gamma$ |  |
| $K_n(x)\approx\frac{\Gamma(n)}{2}\left(\frac{2}{x}\right)^n,\ n>0$ |  |
: 表 C-3　贝塞尔函数与修正贝塞尔函数的渐近性质 {tbl-colwidths="[50,50]"}

## D. Theis 模型的不同解法

记 $s=H_0-H$，数学模型：
$$
\left\{
\begin{array}{ll}
  a\left(\frac{\partial^2{s}}{\partial{r^2}}+\frac{1}{r}\frac{\partial{s}}{\partial{r}}\right)=
  \frac{\partial{s}}{\partial{t}}&t>0,0<r<\infty\\
  \mathrm{IC:}s(r,0)=0&0<r<\infty\\
  \mathrm{BC:}\lim\limits_{r\to\infty}s(r,t)=0&t>0\\
  \mathrm{BC:}\lim\limits_{r\to\infty }  \frac{\partial{s}}{\partial{r}}=0&t>0\\
  \mathrm{BC:}\lim\limits_{r\to 0} r\frac{\partial{s}}{\partial{r}}=-\frac{Q}{2\pi T}&t>0
\end{array}
\right.
\tag{D-1}
$$
式中，$a=\frac{T}{S}$。

### D1. Boltzmann变换法

引入变换变量 $u=\frac{r^2}{4at}$，对自变量求偏导可得
$$
\frac{\partial u}{\partial r}=\frac{r}{2at},\quad \frac{\partial u}{\partial t}=-\frac{u}{t}
\tag{D-2}
$$

依据复合函数链式求导法则，各阶偏导数转换关系为
$$
\begin{aligned}
\frac{\partial s}{\partial r} &= \frac{\mathrm{d}s}{\mathrm{d}u}\frac{\partial u}{\partial r} = \frac{r}{2at}\frac{\mathrm{d}s}{\mathrm{d}u} \\
\frac{\partial^2 s}{\partial r^2} &= \frac{1}{2at}\frac{\mathrm{d}s}{\mathrm{d}u}+\left(\frac{r}{2at}\right)^2\frac{\mathrm{d}^2 s}{\mathrm{d}u^2} \\
\frac{\partial s}{\partial t} &= \frac{\mathrm{d}s}{\mathrm{d}u}\frac{\partial u}{\partial t} = -\frac{u}{t}\frac{\mathrm{d}s}{\mathrm{d}u}
\end{aligned}
\tag{D-3}
$$

将上述导数代入原偏微分控制方程：
$$
a\left[\frac{1}{2at}\frac{\mathrm{d}s}{\mathrm{d}u}+\left(\frac{r}{2at}\right)^2\frac{\mathrm{d}^2s}{\mathrm{d}u^2}+\frac{1}{2at}\frac{\mathrm{d}s}{\mathrm{d}u}\right]=-\frac{u}{t}\frac{\mathrm{d}s}{\mathrm{d}u}
\tag{D-4}
$$

合并同类项并化简，得到仅含变量 $u$ 的二阶常微分方程：
$$
u\frac{\mathrm{d}^2s}{\mathrm{d}u^2}+(1+u)\frac{\mathrm{d}s}{\mathrm{d}u}=0
\tag{D-5}
$$

经变量替换后完整定解体系可写为
$$
\begin{cases}
u\frac{\mathrm{d}^2s}{\mathrm{d}u^2}+(1+u)\frac{\mathrm{d}s}{\mathrm{d}u}=0 \\
\lim\limits_{u\to\infty} s=0 \\
\lim\limits_{u\to0} \left(2u\frac{\mathrm{d}s}{\mathrm{d}u}\right) = -\frac{Q}{2\pi T}
\end{cases}
\tag{D-6}
$$

记一阶导数 $s'=\frac{\mathrm{d}s}{\mathrm{d}u}$，实现方程降阶，原二阶方程转化为一阶常微分方程：
$$
u\frac{\mathrm{d}s'}{\mathrm{d}u}+(1+u)s'=0
\tag{D-7}
$$

对该方程实施变量分离，整理得
$$
\frac{\mathrm{d}s'}{s'}=-\left(1+\frac{1}{u}\right)\mathrm{d}u
\tag{D-8}
$$

等式两侧分别积分：
$$
\ln s' = -\ln u - u + C
\tag{D-9}
$$

指数化消去对数，得到一阶导数通式
$$
\frac{\mathrm{d}s}{\mathrm{d}u}=s' = e^{-\ln u - u - C} = C_1\frac{e^{-u}}{u}
\tag{D-10}
$$

代入 $u\to0$ 处的极限边界条件确定积分常数：
$$
-\frac{Q}{2\pi T} = 2u\left.\frac{\mathrm{d}s}{\mathrm{d}u}\right|_{u=0} = 2C_1
\tag{D-11}
$$

求解可得
$$
C_1 = -\frac{Q}{4\pi T}
\tag{D-12}
$$

将常数代回导数表达式：
$$
\frac{\mathrm{d}s}{\mathrm{d}u} = -\frac{Q}{4\pi T}\cdot\frac{e^{-u}}{u}
\tag{D-13}
$$

结合两端极限约束确定积分上下限并完成积分运算：
$$
\int_{s}^{0}\mathrm{d}s = -\frac{Q}{4\pi T}\int_{u}^{\infty}\frac{e^{-u}}{u}\mathrm{d}u \implies s=\frac{Q}{4\pi T}\int_{u}^{\infty}\frac{e^{-u}}{u}\mathrm{d}u
\tag{D-14}
$$
式中变换变量满足 $u=\frac{r^2}{4at}$。

### D2. Hankel 变换法

记
$$
\bar{s}(\beta,t)=\int_0^\infty srJ_0(\beta r)\mathrm{d}r
\tag{D-15}
$$

为函数 $s(r,t)$ 的零阶Hankel变换，其中 $J_0(\beta r)$ 为零阶第一类Bessel函数。将控制方程两侧同乘 $rJ_0(\beta r)$，并对径向变量 $r$ 在区间 $[0,+\infty)$ 积分：
$$
a\int_0^\infty\frac{1}{r}\frac{\partial}{\partial r}\left(r\frac{\partial s}{\partial r}\right)rJ_0(\beta r)\mathrm{d}r=\int_0^\infty\frac{\partial s}{\partial t}rJ_0(\beta r)\mathrm{d}r
\tag{D-16}
$$

**等式右端化简**

交换微分与积分运算次序，由Hankel变换定义可得
$$
\int_0^\infty\frac{\partial s}{\partial t}rJ_0(\beta r)\mathrm{d}r=\frac{\partial}{\partial t}\int_0^\infty srJ_0(\beta r)\mathrm{d}r=\frac{\mathrm{d}\bar{s}}{\mathrm{d}t}
\tag{D-17}
$$

**等式左端分步积分化简**
$$
\begin{aligned}
a\int_0^\infty \frac{1}{r}\frac{\partial}{\partial r}\left(r\frac{\partial s}{\partial r}\right)rJ_0(\beta r)\mathrm{d}r
&=a\left.\left(r\frac{\partial s}{\partial r}\right)J_0(\beta r)\right|_0^\infty -a\int_0^\infty r \frac{\partial s}{\partial r}\mathrm{d}\big[J_0(\beta r)\big] 
\end{aligned}
\tag{D-18}
$$

将井边界 $\lim\limits_{r\to0} r\frac{\partial s}{\partial r}=-Q/(2\pi T)$，无穷远边界 $\lim\limits_{r\to\infty}s=0$，$\lim\limits_{r\to\infty}\frac{\partial s}{\partial r}=0$ 代入，并应用贝塞尔函数的渐近性质，得
$$
\begin{aligned}
a\int_0^\infty \frac{1}{r}\frac{\partial}{\partial r}\left(r\frac{\partial s}{\partial r}\right)rJ_0(\beta r)\mathrm{d}r
&=\frac{aQ}{2\pi T}+a\beta\int_0^\infty r\frac{\partial s}{\partial r}J_1(\beta r)\mathrm{d}r \\
&=\frac{aQ}{2\pi T}+\left.a\beta rJ_1(\beta r)s\right|_0^\infty-a\beta\int_0^\infty s\,\mathrm{d}\big[rJ_1(\beta r)\big] \\
&=\frac{aQ}{2\pi T}-a\beta^2\int_0^\infty srJ_0(\beta r)\mathrm{d}r \\
&=\frac{aQ}{2\pi T}-a\beta^2\bar{s}
\end{aligned}
\tag{D-19}
$$

推导过程采用Bessel函数基本性质：
$$
J_0(0)=1,\quad J_0'(x)=-J_1(x),\quad \frac{\mathrm{d}}{\mathrm{d}x}\big[x^nJ_n(x)\big]=x^nJ_{n-1}(x)
\tag{D-20}
$$

Hankel 变换将原偏微分定解问题化为常微分方程的初值问题：
$$
\begin{cases}
\frac{\mathrm{d}\bar{s}}{\mathrm{d}t}+a\beta^2\bar{s}=\frac{aQ}{2\pi T} \\
\bar{s}\big|_{t=0}=0
\end{cases}
\tag{D-21}
$$

求解该一阶线性常微分方程，得变换域解析解：
$$
\bar{s}=\frac{aQ}{2\pi T}\int_0^t e^{-a\beta^2(t-\tau)}\mathrm{d}\tau
\tag{D-22}
$$

对 $\bar{s}$ 实施Hankel逆变换，还原原空间变量下的函数 $s$：
$$
\begin{aligned}
s &=\int_0^\infty \bar{s}\beta J_0(\beta r)\mathrm{d}\beta \\
&=\frac{aQ}{2\pi T}\int_0^t\left[\int_0^\infty e^{-a\beta^2(t-\tau)}\beta J_0(\beta r)\mathrm{d}\beta\right]\mathrm{d}\tau
\end{aligned}
\tag{D-23}
$$

引入积分辅助函数

$$
F(r)=\int_0^\infty e^{-a\beta^2(t-\tau)}\beta J_0(\beta r)\mathrm{d}\beta
\tag{D-24}
$$

对径向变量 $r$ 求导并分部积分：
$$
\begin{aligned}
F'(r) &=\int_0^\infty e^{-a\beta^2(t-\tau)}\beta\cdot\big[-\beta J_1(\beta r)\big]\mathrm{d}\beta \\
&=\frac{1}{2a(t-\tau)}\int_0^\infty \beta J_1(\beta r)\,\mathrm{d}\big[e^{-a\beta^2(t-\tau)}\big] \\
&=\left.\frac{\beta J_1(\beta r)}{2a(t-\tau)}e^{-a\beta^2(t-\tau)}\right|_0^\infty-\frac{1}{2ar(t-\tau)}\int_0^\infty e^{-a\beta^2(t-\tau)}\mathrm{d}\big[\beta rJ_1(\beta r)\big] \\
&=-\frac{r}{2a(t-\tau)}\int_0^\infty e^{-a\beta^2(t-\tau)}\cdot\beta J_0(\beta r)\mathrm{d}\beta \\
&=-\frac{r}{2a(t-\tau)}F(r)
\end{aligned}
\tag{D-25}
$$

推导沿用Bessel函数恒等式：
$$
J_0(0)=1,\quad J_0'(x)=-J_1(x),\quad \frac{\mathrm{d}}{\mathrm{d}x}\big[x^nJ_n(x)\big]=x^nJ_{n-1}(x)
\tag{D-26}
$$

由此可得 $F(r)$ 满足一阶常微分方程：
$$
F'(r)=-\frac{r}{2a(t-\tau)}F(r)
\tag{D-27}
$$

对该方程分离变量并积分：
$$
\begin{aligned}
\frac{\mathrm{d}F(r)}{F(r)} &= -\frac{r}{2a(t-\tau)}\mathrm{d}r \\
\ln F(r) &= -\frac{r^2}{4a(t-\tau)} + C \implies F(r) = C_1\mathrm{e}^{-\frac{r^2}{4a(t-\tau)}}
\end{aligned}
\tag{D-28}
$$

代入边界 $r=0$ 确定积分常数：
$$
F(0)=\int_0^\infty e^{-a\beta^2(t-\tau)}\beta J_0(0)\mathrm{d}\beta=\frac{1}{2a(t-\tau)} \implies C_1=\frac{1}{2a(t-\tau)}
\tag{D-29}
$$

辅助函数最终表达式为
$$
F(r)=\frac{1}{2a(t-\tau)}e^{-\frac{r^2}{4a(t-\tau)}}
\tag{D-30}
$$

将 $F(r)$ 代回逆变换积分式，得到原问题解：
$$
s=\frac{aQ}{2\pi T}\int_0^t\frac{1}{2a(t-\tau)}e^{-\frac{r^2}{4a(t-\tau)}}\mathrm{d}\tau
\tag{D-31}
$$

作变量替换 $y=\frac{r^2}{4a(t-\tau)}$，微分关系满足 $\mathrm{d}\tau=\frac{r^2}{4ay^2}\mathrm{d}y$。
积分上下限变换：$\tau=0$ 对应 $y=\frac{r^2}{4at}$；$\tau=t$ 对应 $y\to+\infty$。代入化简得
$$
s=\frac{aQ}{2\pi T}\int_{\frac{r^2}{4at}}^\infty \frac{2y}{r^2}e^{-y}\cdot\frac{r^2}{4ay^2}\mathrm{d}y=\frac{Q}{4\pi T}\int_u^\infty \frac{e^{-y}}{y}\mathrm{d}y
\tag{D-32}
$$
式中 $u=\frac{r^2}{4at}$。

### D3. Laplace变换法

方程
$$
a\left(\frac{\partial^2s}{\partial r^2}+\frac{1}{r}\frac{\partial s}{\partial r}\right)=\frac{\partial s}{\partial t}
\tag{D-33}
$$

定义函数 $s(r,t)$ 关于时间 $t$ 的Laplace变换
$$
\bar{s}(r,p)=\mathscr{L}\{s\}=\int_0^\infty s(r,t)\mathrm{e}^{-pt}\mathrm{d}t
\tag{D-34}
$$

对控制方程两侧实施Laplace变换，可得
$$
\text{左端}=a\left(\frac{\mathrm{d}^2\bar{s}}{\mathrm{d}r^2}+\frac{1}{r}\frac{\mathrm{d}\bar{s}}{\mathrm{d}r}\right),\quad \text{右端}=p\bar{s}-s(r,0)
\tag{D-35}
$$

代入初始条件 $s(r,0)=0$，整理化为标准变系数常微分方程
$$
r^2\frac{\mathrm{d}^2\bar{s}}{\mathrm{d}r^2}+r\frac{\mathrm{d}\bar{s}}{\mathrm{d}r}-\frac{p}{a}r^2\bar{s}=0
\tag{D-36}
$$

该式为零阶修正Bessel方程，其通解形式为
$$
\bar{s}=C_1I_0\left(\sqrt{\frac{p}{a}}\,r\right)+C_2K_0\left(\sqrt{\frac{p}{a}}\,r\right)
\tag{D-37}
$$

由无穷远边界约束：$r\to\infty$ 时 $s\to0$，故变换域解满足 $\bar{s}\to0$。结合渐近性质 $r\to\infty,\ I_0\left(\sqrt{\frac{p}{a}}r\right)\to+\infty$，可判定系数 $C_1=0$，因此
$$
\bar{s}=C_2K_0\left(\sqrt{\frac{p}{a}}\,r\right)
\tag{D-38}
$$

对径向变量 $r$ 求一阶导数
$$
\frac{\mathrm{d}\bar{s}}{\mathrm{d}r}=-C_2\sqrt{\frac{p}{a}}\,K_1\left(\sqrt{\frac{p}{a}}\,r\right)
\tag{D-39}
$$

代入抽水井内边界流量条件
$$
\left.r\frac{\mathrm{d}\bar{s}}{\mathrm{d}r}\right|_{r=r_w}=-\frac{Q}{2\pi T}\cdot\frac{1}{p}
\tag{D-40}
$$

求解积分常数 $C_2$
$$
C_2=\frac{Q}{2\pi T p}\cdot\frac{1}{\sqrt{\frac{p}{a}}\,r_w\,K_1\left(\sqrt{\frac{p}{a}}\,r_w\right)}
\tag{D-41}
$$

令井半径 $r_w\to0$，依据修正Bessel极限性质 $\lim\limits_{x\to0}xK_1(x)=1$，化简得变换域的解
$$
\bar{s}=\frac{Q}{4\pi T}\cdot\frac{2}{p}K_0\left(\sqrt{\frac{p}{a}}\,r\right)=\frac{Q}{4\pi T}\cdot\frac{r^2}{4a}\cdot\frac{2}{\frac{r^2}{4a}p}K_0\left(2\sqrt{\frac{r^2}{4a}\,p}\right)
\tag{D-42}
$$

上述极限过程等价于将抽水井视为半径为无限小的线汇，忽略了井筒储存效应。当 $r_w$ 远小于关心的距离 $r$ 且观测时间足够长时，此近似引起的误差可忽略。实际应用中 Theis 公式即基于此线汇假设。

采用Laplace逆变换还原原空间–时间域函数，已知标准逆变换
$$
\mathscr{L}^{-1}\left\{\frac{2}{p}K_0(2\sqrt{p})\right\}=E_1\left(\frac{1}{t}\right)
\tag{D-43}
$$

结合Laplace尺度变换性质
$$
\mathscr{L}^{-1}\left\{F(bp)\right\}=\frac{1}{b}f\left(\frac{t}{b}\right)
\tag{D-44}
$$

取尺度系数 $b=\frac{r^2}{4a}$，得到水位降深解析解
$$
s=\frac{Q}{4\pi T}E_1\left(\frac{r^2}{4at}\right)=\frac{Q}{4\pi T}\int_{\frac{r^2S}{4Tt}}^\infty \frac{\mathrm{e}^{-y}}{y}\mathrm{d}y
\tag{D-45}
$$

### D4. 总结

| Boltzmann变换法 | Hankel变换法 | Laplace变换法 |
|:---------------|:-------------|:--------------|
| 变换变量 $u=\frac{r^2}{4at}$ | 零阶Hankel变换 $\bar{s}(\beta,t)=\int_0^\infty srJ_0(\beta r)\mathrm{d}r$ | Laplace变换 $\bar{s}(r,p)=\int_0^\infty s(r,t)\mathrm{e}^{-pt}\mathrm{d}t$ |
| 转化为常微分边值问题 | 转化为常微分初值问题 | 转化为常微分边值问题 |
| $\begin{cases}u\frac{\mathrm{d}^2s}{\mathrm{d}u^2}+(1+u)\frac{\mathrm{d}s}{\mathrm{d}u}=0 \\ \lim_{u\to\infty}s=0 \\ \lim_{u\to0}\left(2u\frac{\mathrm{d}s}{\mathrm{d}u}\right)=-\frac{Q}{2\pi T} \end{cases}$ | $\begin{cases}\frac{\mathrm{d}\bar{s}}{\mathrm{d}t}+a\beta^2\bar{s}=\frac{aQ}{2\pi T} \\ \left.\bar{s}\right|_{t=0}=0 \end{cases}$ | $\begin{cases} r^2\frac{\mathrm{d}^2\bar{s}}{\mathrm{d}r^2}+r\frac{\mathrm{d}\bar{s}}{\mathrm{d}r}-\frac{p}{a}r^2\bar{s}=0 \\ \lim_{r\to\infty}\bar{s}=0 \\ \left.r\frac{\mathrm{d}\bar{s}}{\mathrm{d}r}\right|_{r\to0}=-\frac{Q}{2\pi T p} \end{cases}$ |
| — | Hankel逆变换： | Laplace逆变换： |
| — | $s(r,t)=\int_0^\infty \bar{s}\beta J_0(\beta r)\mathrm{d}\beta$ | $s(r,t)=\mathscr{L}^{-1}\{\bar{s}(r,p)\}$ |
: 表 D-1　三类函数变换求解径向渗流问题对比 {tbl-colwidths="[33,33,34]"}


## E. Laplace 变换及应用

### E1. Laplace 变换简介

**Laplace 变换定义**

设函数 $f(t)$ 是定义在 $(0,+\infty)$ 上的实值函数，若对复参数 $p=\beta+j\omega$，积分 $F(p)=\displaystyle\int_0^{+\infty}f(t)\mathrm{e}^{-pt}\mathrm{d}t$ 在复平面 $p$ 的某一区域内收敛，则称 $F(p)$ 为 $f(t)$ 的Laplace变换，记作
$$
F(p)=\mathscr{L}\{f(t)\}=\int_0^{+\infty}f(t)\mathrm{e}^{-pt}\mathrm{d}t
\tag{E-1}
$$

相应地，称 $f(t)$ 为 $F(p)$ 的Laplace逆变换，记作
$$
f(t)=\mathscr{L}^{-1}\{F(p)\}
\tag{E-2}
$$

**简单函数的Laplace变换**
$$
\begin{array}{l l}
(1) &
\begin{aligned}
\mathscr{L}\{1\}
&= \int_0^{+\infty}\mathrm{e}^{-pt}\mathrm{d}t
= -\left.\frac{1}{p}\mathrm{e}^{-pt}\right|_0^{+\infty}
= \frac{1}{p}
\end{aligned} \\[12pt]
(2) &
\begin{aligned}
\mathscr{L}\{\mathrm{e}^{at}\}
= \int_0^{+\infty}\mathrm{e}^{(a-p)t}\mathrm{d}t
= \left.\frac{1}{a-p}\mathrm{e}^{(a-p)t}\right|_0^{+\infty}
= \frac{1}{p-a},\quad p>a
\end{aligned} \\[12pt]
(3) &
\begin{aligned}
\mathscr{L}\{\sin(at)\}
= \int_0^\infty\sin(at)\mathrm{e}^{-pt}\mathrm{d}t
= -\left.\frac{\mathrm{e}^{-pt}}{p^2+a^2}\big[p\sin(at)+a\cos(at)\big]\right|_0^\infty = \frac{a}{p^2+a^2},\quad p>0
\end{aligned} \\[12pt]
(4) &
\begin{aligned}
\mathscr{L}\{\cos(at)\}
&= \int_0^\infty\cos(at)\mathrm{e}^{-pt}\mathrm{d}t
= \left.\frac{\mathrm{e}^{-pt}}{p^2+a^2}\big[-p\cos(at)+a\sin(at)\big]\right|_0^\infty = \frac{p}{p^2+a^2},\quad p>0
\end{aligned} \\[12pt]
(5) &
\begin{aligned}
\mathscr{L}\{t^n\}
&= \int_0^\infty t^n \mathrm{e}^{-pt}\mathrm{d}t
= -\left.n!\mathrm{e}^{-pt}\sum_{m=0}^n \frac{t^{n-m}}{(n-m)!p^{m+1}}\right|_0^\infty = \frac{n!}{p^{n+1}},\quad p>0
\end{aligned}
\end{array}
\tag{E-3}
$$

**特殊函数的Laplace变换**

- Heaviside阶跃函数（Heaviside step function）：
$$
H(t)=
\begin{cases}
0 & t<0 \\
1 & t \ge 0
\end{cases}
\tag{E-4}
$$

Laplace变换：
$$
\mathscr{L}\{H(t-t_0)\}=\frac{1}{p}\exp(-pt_0),\quad p>0
\tag{E-5}
$$

- $\delta$ 函数（Dirac Delta function），也称脉冲函数（Impulse function）：
$$
\delta(t)=
\begin{cases}
0 & t\ne 0 \\
\infty & t=0
\end{cases},\quad \int_{-\varepsilon}^\varepsilon\delta(t)\mathrm{d}t=1
\tag{E-6}
$$

等效极限定义
$$
\delta(t)=
\begin{cases}
0 & |t|>\varepsilon \\
\frac{1}{2\varepsilon} & |t| \le\varepsilon
\end{cases},\quad \varepsilon\to 0
\tag{E-7}
$$

$\delta$ 函数筛选性质：
$$
\int_{-\infty}^\infty\delta(t) f(t)\mathrm{d}t=f(0)
\tag{E-8}
$$

Laplace变换：
$$
\begin{aligned}
\mathscr{L}\{\delta(t-t_0)\} &= \int_0^\infty \delta(t-t_0)\mathrm{e}^{-pt}\mathrm{d}t = \lim_{\varepsilon\to 0}\int_{t_0-\varepsilon}^{t_0+\varepsilon}
\frac{\mathrm{e}^{-pt}}{2\varepsilon}\mathrm{d}t \\
&=\lim_{\varepsilon\to 0} \frac{\mathrm{e}^{-p(t_0-\varepsilon)}-\mathrm{e}^{-p(t_0+\varepsilon)}}{2p\varepsilon} =\mathrm{e}^{-pt_0}
\end{aligned}
\tag{E-9}
$$

即
$$
\mathscr{L}\{\delta(t-t_0)\}= \exp(-pt_0)
\tag{E-10}
$$

**Laplace变换存在定理**

设函数 $f(t),\ t\geq0$ 满足如下两条条件：
1. 在任意有限区间上分段连续；
2. 存在常数 $c$ 与 $M>0$，满足 $|f(t)|\leq M\mathrm{e}^{ct}$。

则象函数 $F(p)$ 在半平面 $\mathrm{Re}\,p>c$ 内存在且解析。

**Laplace变换性质**

记
$$
F(p)=\mathscr{L}\{f(t)\},\quad G(p)=\mathscr{L}\{g(t)\}
\tag{E-11}
$$

**线性性质**

设 $a,b$ 为任意常数，则
$$
\mathscr{L}\{af(t)+bg(t)\}=aF(p)+bG(p)
\tag{E-12}
$$

$$
\mathscr{L}^{-1}\{aF(p)+bG(p)\}=af(t)+bg(t)
\tag{E-13}
$$

**相似性质**

设 $a>0$ 为实常数，则
$$
\begin{aligned}
\mathscr{L}\{f(at)\} &= \frac{1}{a}F\left(\frac{p}{a}\right) \\
\mathscr{L}^{-1}\{F(ap)\} &= \frac{1}{a}f\left(\frac{t}{a}\right)
\end{aligned}
\tag{E-14}
$$

**延迟性质**

若 $t<0$ 时 $f(t)=0$，对任意 $\tau\ge0$ 有
$$
\mathscr{L}\{H(t-\tau)f(t-\tau)\}=\mathrm{e}^{-p\tau}F(p)
\tag{E-15}
$$

**位移性质**

设 $a$ 为复常数，则
$$
\begin{aligned}
\mathscr{L}\{\mathrm{e}^{at}f(t)\} &= F(p-a) \\
\mathscr{L}\{\mathrm{e}^{-at}f(t)\} &= F(p+a)
\end{aligned}
\tag{E-16}
$$

**微分性质**
$$
\begin{aligned}
\mathscr{L}\{f'(t)\}&=pF(p)-f(0)\\
\mathscr{L}\{f^{(n)}(t)\}&=p^nF(p)-p^{n-1}f(0)-p^{n-2}f'(0)-\cdots-f^{(n-1)}(0)\\
F'(p)&=-\mathscr{L}\{tf(t)\}\\
F^{(n)}(p)&=(-1)^n\mathscr{L}\{t^nf(t)\}
\end{aligned}
\tag{E-17}
$$

**积分性质**
$$
\begin{aligned}
\mathscr{L}\left\{\int_0^tf(\tau)\mathrm{d}\tau\right\}&=\frac{1}{p}F(p)\\
\mathscr{L}\left\{\frac{1}{t}f(t)\right\}&=\int_p^\infty F(\zeta)\mathrm{d}\zeta
\end{aligned}
\tag{E-18}
$$

设 $t<0$ 时 $f_1(t)=f_2(t)=0$，卷积定义为
$$
\begin{aligned}
f_1(t)*f_2(t)& =\int_0^tf_1(\tau)f_2(t-\tau)\mathrm{d}\tau\\
&=\int_0^tf_1(t-\tau)f_2(\tau)\mathrm{d}\tau
\end{aligned}
\tag{E-19}
$$

卷积运算满足交换律、结合律、分配律。

**卷积定理**
$$
\mathscr{L}\{f_1(t)*f_2(t)\}=F_1(p)\cdot F_2(p)
\tag{E-20}
$$

| 序号 | $f(t)=\mathscr{L}^{-1}\{F(p)\}$ | $F(p)=\mathscr{L}\{f(t)\}$ |
|:---:|:---- |:---- |
| (1) | $1$ | $\frac{1}{p}\ (\mathrm{Re}\ p>0)$ |
| (2) | $H(t-t_0)$ | $\frac{1}{p}\exp(-pt_0)$ |
| (3) | $\delta(t-t_0)$ | $\exp(-pt_0)$ |
| (4) | $t$ | $\frac{1}{p^2}$ |
| (5) | $t^\alpha$ | $\frac{\Gamma(\alpha+1)}{p^{\alpha+1}}$ |
| (6) | $\exp(\alpha t)$ | $\frac{1}{p-\alpha}\ (\mathrm{Re} \ p > \mathrm{Re} \ \alpha)$ |
| (7) | $t^n\exp(\alpha t)$ | $\frac{n!}{(p-\alpha)^{n+1}}$ |
| (8) | $\frac{1}{\sqrt{\pi t}}$ | $\frac{1}{\sqrt{p}}$ |
| (9) | $2\sqrt{\frac{t}{\pi}}$ | $p^{-3/2}$ |
| (10) | $\frac{1}{2\sqrt{\pi t^3}}\exp\left(-\frac{1}{4t}\right)$ | $\exp(-\sqrt{p})$ |
| (11) | $\mathrm{erfc}\left(\frac{1}{2\sqrt{t}}\right)$ | $\frac{1}{p}\exp(-\sqrt{p})$ |
| (12) | $\frac{1}{\sqrt{\pi t}}\exp\left(-\frac{1}{4t}\right)$ | $\frac{1}{\sqrt{p}}\exp(-\sqrt{p})$ |
| (13) | $2\sqrt{\frac{t}{\pi}}\exp\left(-\frac{1}{4t}\right)-\mathrm{erfc}\left(\frac{1}{2\sqrt{t}}\right)$ | $p^{-\frac{3}{2}}\exp(-\sqrt{p})$ |
| (14) | $t\exp(-t)$ | $\frac{1}{(p+1)^2}$ |
| (15) | $\frac{1}{t}\exp\left(-\frac{1}{t}\right)$ | $2K_0(2\sqrt{p})$ |
| (16) | $E_1\left(\frac{1}{t}\right)$ | $\frac{2}{p}K_0(2\sqrt{p})$ |
| (17) | $\sqrt{\frac{t}{\pi}}\sin(2\sqrt{t})$ | $p^{-\frac{3}{2}}\exp\left(-\frac{1}{p}\right)$ |
| (18) | $\frac{1}{\sqrt{\pi t}}\cos(2\sqrt{t})$ | $p^{-\frac{1}{2}}\exp\left(-\frac{1}{p}\right)$ |
| (19) | $-\gamma -\ln t$ | $\frac{\ln p}{p}$ |
: 表 E-1　Laplace变换与逆变换简表 {tbl-colwidths="[10,45,45]"}

> 表内符号说明：
> $H(t)$ — 单位阶跃函数；$\delta(t)$ — 单位脉冲函数；
> $\mathrm{erf}(t)=\frac{2}{\sqrt{\pi}}\displaystyle\int_0^t\exp(-y^2)\mathrm{d}y$ — 误差函数；
> $\mathrm{erfc}(t)=1-\mathrm{erf}(t)=\frac{2}{\sqrt{\pi}}\displaystyle\int_t^\infty\exp(-y^2)\mathrm{d}y$ — 余误差函数；
> $K_0$ — 零阶第二类修正Bessel函数；
> $E_1(t)=\displaystyle\int_t^{\infty}\frac{1}{y}\exp(-y)\mathrm{d}y$ — 指数积分；
> $\gamma = 0.577\,215\,6649 \cdots$ — 欧拉常数。

### E2. Laplace变换法求解偏微分方程

利用微分性质 $\mathscr{L}\{f'(t)\}=pF(p)-f(0)$，消去时间变量 $t$ 的导数项。

![图 E-1　Laplace 变换法求解偏微分方程](lecture-figs/pde.png){width=86, fig-align="center"}

**一维问题（$\mathrm{I-1}$）**
$$
\begin{cases}
a \frac{\partial^2s}{\partial x^2} = \frac{\partial s}{\partial t} \\
\mathrm{IC}:\ s(x,0)=0 \\
\mathrm{BC}:\ s(0,t)=H \\
\mathrm{BC}:\ s(\infty,t)=0
\end{cases}
\tag{E-21}
$$

对方程做Laplace变换，记
$$
\bar{s}(x,p)=\mathscr{L}\{s(x,t)\}=\int_0^\infty s(x,t)\exp(-pt)\mathrm{d}t
\tag{E-22}
$$

代入零初始条件得
$$
a\frac{\mathrm{d}^2\bar{s}}{\mathrm{d}x^2}=p\bar{s}-s(x,0) = p\bar{s}
\tag{E-23}
$$

该二阶常微分方程通解为
$$
\bar{s}(x,p)=C_1\exp\left(\sqrt{\frac{p}{a}}x\right)+C_2\exp\left(-\sqrt{\frac{p}{a}}x\right)
\tag{E-24}
$$

边界条件做Laplace变换
$$
\begin{cases}
\bar{s}(\infty,p)=0 \\
\bar{s}(0,p)=\frac{H}{p}
\end{cases}
\tag{E-25}
$$

由无穷远边界约束得 $C_1=0$，代入内边界解得 $C_2=\frac{H}{p}$，因此
$$
\bar{s}(x,p)=\frac{H}{p}\exp\left(-\sqrt{\frac{p}{a}}x\right)
\tag{E-26}
$$

查表公式（11）（表 E-1）：
$$
\mathscr{L}^{-1}\left\{\frac{1}{p}\exp(-\alpha\sqrt{p})\right\}=\mathrm{erfc}\left(\frac{\alpha}{2\sqrt{t}}\right)
\tag{E-27}
$$

取 $\alpha=\frac{x}{\sqrt{a}}$，最终解析解
$$
s(x,t)=H\,\mathrm{erfc}\left(\frac{x}{2\sqrt{at}}\right)
\tag{E-28}
$$

**一维问题（$\mathrm{I-2}$）**
$$
\begin{cases}
a \frac{\partial^2s}{\partial x^2} = \frac{\partial s}{\partial t} \\
\mathrm{IC}:\ s(x,0)=0 \\
\mathrm{BC}:\ s(\infty,t)=0 \\
\mathrm{BC}:\ \left.\frac{\partial s}{\partial x}\right|_{x=0}=-\frac{q}{T}
\end{cases}
\tag{E-29}
$$

记Laplace变换
$$
\bar{s}(x,p)=\mathscr{L}\{s(x,t)\}=\int_0^\infty s(x,t)\exp(-pt)\mathrm{d}t
\tag{E-30}
$$

代入零初始条件化简
$$
a\frac{\mathrm{d}^2\bar{s}}{\mathrm{d}x^2}=p\bar{s}-s(x,0) = p\bar{s}
\tag{E-31}
$$

通解形式
$$
\bar{s}(x,p)=C_1\exp\left(\sqrt{\frac{p}{a}}x\right)+C_2\exp\left(-\sqrt{\frac{p}{a}}x\right)
\tag{E-32}
$$

边界条件Laplace变换
$$
\begin{cases}
\bar{s}(\infty,p)=0 \\
\left.\frac{\partial\bar{s}}{\partial x}\right|_{x=0}=-\frac{1}{p}\cdot\frac{q}{T}
\end{cases}
\tag{E-33}
$$

由无穷远条件 $C_1=0$，代入导数边界求得 $C_2=\frac{q}{T}\sqrt{a}\,p^{-3/2}$，于是
$$
\bar{s}(x,p)=\frac{q}{T}\sqrt{a}\,p^{-\frac{3}{2}}\exp\left(-\sqrt{\frac{p}{a}}x\right)
\tag{E-34}
$$

查表公式（13）（表 E-1）
$$
\mathscr{L}^{-1}\left\{p^{-\frac{3}{2}}\exp(-\alpha\sqrt{p})\right\} = 2\sqrt{\frac{t}{\pi}}\exp\left(-\frac{\alpha^2}{4t}\right)-\alpha\,\mathrm{erfc}\left(\frac{\alpha}{2\sqrt{t}}\right)
\tag{E-35}
$$

令 $\alpha=\frac{x}{\sqrt{a}}$，展开化简
$$
\begin{aligned}
s(x,t)&=\frac{q}{T}\sqrt{a}\left[2\sqrt{\frac{t}{\pi}}\exp\left(-\frac{x^2}{4at}\right)-\frac{x}{\sqrt{a}}\mathrm{erfc}\left(\frac{x}{2\sqrt{at}}\right)\right] \\
&= \frac{q}{T}\sqrt{\frac{4at}{\pi}}\exp\left(-\frac{x^2}{4at}\right)-\frac{qx}{T}\mathrm{erfc}\left(\frac{x}{2\sqrt{at}}\right) \\
&= \frac{2q\sqrt{at}}{T}\left[\frac{e^{-u^2}}{\sqrt{\pi}}-u\ \mathrm{erfc}(u)\right]
\end{aligned}
\tag{E-36}
$$
式中 $u^2=\frac{x^2}{4at}$。

**二维问题（$\mathrm{II-1}$）**

二维径向定解模型与附录 D3 中式（D-1）完全相同，Laplace 变换、Bessel 方程求解与井边界处理的推演过程亦逐式一致，此处只保留关键结果。记 $b=\frac{r^{2}}{4a}$，则 $\sqrt{\frac{p}{a}}r=2\sqrt{bp}$，井半径趋于零后变换域的解为
$$
\bar{s}\approx \frac{Q}{4\pi T}\cdot\frac{2}{p}K_0\left(2\sqrt{bp}\right)
\tag{E-37}
$$

依表 E-1 第（16）项与尺度变换性质实施逆变换，得 Theis 解析解
$$
s=\frac{Q}{4\pi T}E_1\left(\frac{r^2}{4at}\right)=\frac{Q}{4\pi T}\int_{\frac{r^2S}{4Tt}}^\infty \frac{\exp(-y)}{y}\mathrm{d}y
\tag{E-38}
$$

**二维问题（$\mathrm{II-2}$）：** Jacob-Lohman公式

引入无量纲变量 $\bar{r}=\frac{r}{r_w},\ \bar{t}=\frac{at}{r_w^2}$，无量纲定解模型
$$
\begin{cases}
\frac{\partial^2s}{\partial\bar{r}^2}+\frac{1}{\bar{r}}\frac{\partial s}{\partial\bar{r}}=\frac{\partial s}{\partial\bar{t}},\quad \bar{t}>0,\ 1<\bar{r}<\infty \\
s(\bar{r},0)=0,\quad 1<\bar{r}<\infty \\
s(\infty,\bar{t})=0,\quad \bar{t}>0 \\
s(1,\bar{t})=s_w,\quad \bar{t}>0
\end{cases}
\tag{E-39}
$$

做Laplace变换并代入零初始条件，得到零阶修正Bessel方程
$$
\frac{\mathrm{d}^2\bar{s}}{\mathrm{d}\bar{r}^2}+\frac{1}{\bar{r}}\frac{\mathrm{d}\bar{s}}{\mathrm{d}\bar{r}}-p\bar{s}=0
\tag{E-40}
$$

通解
$$
\bar{s}=C_1I_0\left(\sqrt{p}\,\bar{r}\right)+C_2K_0\left(\sqrt{p}\,\bar{r}\right)
\tag{E-41}
$$

对边界条件做Laplace变换
$$
\begin{cases}
\bar{s}(\infty,p)=0 \\
\bar{s}(1,p)=\frac{s_w}{p}
\end{cases}
\tag{E-42}
$$

由边界条件得 $C_1=0$，代入井壁条件得 $C_2=\frac{s_w}{p\,K_0(\sqrt{p})}$，因此
$$
\bar{s}=\frac{s_w}{p}\cdot\frac{K_0(\sqrt{p}\,\bar{r})}{K_0(\sqrt{p})}
\tag{E-43}
$$

记
$$
\begin{aligned}
\bar{A}(p,\bar{r})&=\frac{K_0(\sqrt{p}\,\bar{r})}{p\,K_0(\sqrt{p})},\quad \bar{s}=s_w\,\bar{A}(p,\bar{r}) \\
A(\bar{t},\bar{r})&=\mathscr{L}^{-1}\{\bar{A}(p,\bar{r})\}
\end{aligned}
\tag{E-44}
$$

原空间降深为
$$
s=s_w\,A(\bar{t},\bar{r})
\tag{E-45}
$$
式中 $A(\bar{t},\bar{r})$ 为无量纲降深函数。记定降深（自流井）流量 $Q_w$，其Laplace变换 $\bar{Q}_w$ 满足
$$
\bar{Q}_w =-2\pi \bar{r}T\left.\frac{\partial \bar{s}}{\partial \bar{r}}\right|_{\bar{r}=1}=2\pi T\,\frac{s_w}{p}\cdot\frac{\sqrt{p}\,K_1(\sqrt{p})}{K_0(\sqrt{p})}
\tag{E-46}
$$

记
$$
G(\bar{t})=\mathscr{L}^{-1}\left\{\frac{K_1(\sqrt{p})}{\sqrt{p}\,K_0(\sqrt{p})}\right\}
\tag{E-47}
$$

流量与降深关系
$$
Q_w=2\pi T s_w\,G(\bar{t})
\tag{E-48}
$$
式中 $G(\bar{t})$ 为无量纲流量函数，无量纲时间 $\bar{t}=\frac{at}{r_w^2}$。

**二维问题（$\mathrm{II-3}$）：** Hantush-Jacob公式（越流系统）

方程
$$
\begin{cases}
\frac{\partial^2 s}{\partial r^2}+\frac{1}{r}\frac{\partial s}{\partial r}-\frac{s}{B^2}=\frac{1}{a}\frac{\partial s}{\partial t},\quad t>0,\ r_w<r<\infty \\
s(r,0)=0,\quad r_w<r<\infty \\
s(\infty,t)=0,\quad t>0 \\
\lim\limits_{r\to 0} r\frac{\partial s}{\partial r}=-\frac{Q}{2\pi T},\quad t>0
\end{cases}
\tag{E-49}
$$
式中，水力扩散系数 $a=\frac{T}{S}$，$B$ 为越流因子。做Laplace变换后代入零初始条件
$$
\frac{\mathrm{d}^2\bar{s}}{\mathrm{d}r^2}+\frac{1}{r}\frac{\mathrm{d}\bar{s}}{\mathrm{d}r}-\left(\frac{p}{a}+\frac{1}{B^2}\right)\bar{s}=0
\tag{E-50}
$$

类比Theis模型求解，变换域的解
$$
\bar{s}=\frac{Q}{4\pi T}\cdot\frac{2}{p}\,K_0\left(\sqrt{\frac{p}{a}+\frac{1}{B^2}}\,r\right)=\frac{Q}{4\pi T}\cdot\frac{2}{p}\,K_0\left(2\sqrt{\frac{r^2}{4a}\left(p+\frac{a}{B^2}\right)}\right)
\tag{E-51}
$$

令 $\alpha=\frac{r^2}{4a},\ \beta=\frac{a}{B^2}$。查表公式（15）（表 E-1）
$$
\mathscr{L}^{-1}\{2K_0(2\sqrt{p})\} =\frac{1}{t}\exp\left(-\frac{1}{t}\right)\triangleq f(t)
\tag{E-52}
$$

结合相似性质
$$
\mathscr{L}^{-1}\{2K_0(2\sqrt{\alpha p })\} =\frac{1}{\alpha}f\left(\frac{t}{\alpha}\right)=\frac{1}{t}\exp\left(-\frac{\alpha}{t}\right)
\tag{E-53}
$$

由位移性质
$$
\mathscr{L}^{-1}\left\{2K_0\big(2\sqrt{\alpha (p+\beta)}\big)\right\}=\exp(-\beta t)\cdot\frac{1}{t}\exp\left(-\frac{\alpha}{t}\right)=\frac{1}{t}\exp\left(-\beta t-\frac{\alpha}{t}\right)
\tag{E-54}
$$

原变换含因子 $\frac{1}{p}$，由卷积定理
$$
\frac{4\pi T s}{Q}=\int_0^t \frac{1}{\tau}\exp\left(-\beta \tau-\frac{\alpha}{\tau}\right)\mathrm{d}\tau
\tag{E-55}
$$

变量替换 $y=\frac{\alpha}{\tau}$，交换积分上下限并化简
$$
\begin{aligned}
\frac{4\pi T s}{Q} &= \int_\infty^{\frac{\alpha}{t}} \frac{y}{\alpha}\exp\left(-\frac{\alpha\beta}{y}-y\right)\left(-\frac{\alpha}{y^2}\right)\mathrm{d}y \\
&= \int_{\frac{r^2}{4at}}^\infty\frac{1}{y}\exp\left(-y-\frac{r^2}{4B^2 y}\right)\mathrm{d}y
\end{aligned}
\tag{E-56}
$$

### E3. Laplace变换的数值反演

**Stehfest 算法**

设 $F(p)$ 为 $f(t)$ 的Laplace变换，Stehfest数值反演近似公式：
$$
f(t)\approx\frac{\ln 2}{t}\sum_{i=1}^{n}c_iF\left(\frac{i\ln 2}{t}\right)
\tag{E-57}
$$
式中 $c_i$ 为Stehfest系数，计算公式：
$$
c_i=(-1)^{i+\frac{n}{2}}\sum_{k=\left\lfloor\frac{i+1}{2}\right\rfloor}^{\min\left(i,\frac{n}{2}\right)}
\frac{k^{\frac{n}{2}}(2k)!}{\left(\frac{n}{2}-k\right)!k!(k-1)!(i-k)!(2k-i)!}
\tag{E-58}
$$

```{python}
"""
Stehfest 数值拉普拉斯逆变换
说明：
1. 建议 n 取 8～16，过大可能导致数值溢出或震荡；对于极小的 t 
   （如 $t<10^{-6}$），p 过大可能使 Bessel 函数下溢，建议结合
   实际参数范围调整。绝大多数工程应用取 n=10 精度足够
2. n必须为偶数，函数内部自动修正为偶数
3. 输入参数 t 代表时间，t > 0
Transform(p) 内置 Theis 井流问题的拉普拉斯像函数
"""
import math
from math import factorial 
import numpy as np
from scipy.special import kv

def stehcoef(i: int, n: int) -> float:
    """
    计算Stehfest逆变换系数 Stehcoef(i,n)
    参数：
        i: 当前项序号
        n: Stehfest总项数（偶数）
    返回：第i项Stehfest系数
    """
    M = round(n / 2)
    upperlimit = min(i, M)
    lowerlimit = (i + 1) // 2
    Stehcoef = 0.0
    for K in range(lowerlimit, upperlimit + 1):
        numerator = factorial(2 * K) * (K ** M)
        denominator = (factorial(M - K) * factorial(K) * factorial(K - 1) 
                       * factorial(i - K) * factorial(2 * K - i))
        Stehcoef = Stehcoef + numerator / denominator
    Stehcoef = Stehcoef * ((-1) ** (i + M))
    return Stehcoef

def make_lapinv(transform_func):
    """
    工厂函数：生成绑定特定像函数的 Stehfest 数值反演器。
    返回：lapinv(n, t)
        n : 截断项数（偶数，奇数自动 +1）
        t : 时间（标量或数组）
    """
    def _scalar(n: int, t: float) -> float:
        if n % 2 != 0:
            n += 1
        total = 0.0
        ln2_over_t = math.log(2) / t
        for i in range(1, n + 1):
            p = i * ln2_over_t
            total += stehcoef(i, n) * transform_func(p)
        return total * ln2_over_t

    # 向量化，n 固定不广播，t 支持标量/数组
    vec = np.vectorize(_scalar, excluded=['n'], otypes=[np.float64])
    return vec
```

**Theis 解的反演**
$$
s=\frac{Q}{4\pi T}W(u)=\frac{Q}{4\pi T}\mathscr{L}^{-1}\left\{\frac{2}{p}K_0\left(\sqrt{\frac{p}{a}}r\right)\right\}
\tag{E-59}
$$
式中 $u=\frac{r^2S}{4Tt}$。取 $b=\frac{r^2}{4a}$，则
$$
\frac{1}{b}W\left(\frac{1}{\frac{t}{b}}\right)=\mathscr{L}^{-1}\left\{\frac{2}{bp}K_0(2\sqrt{bp})\right\}
\tag{E-60}
$$

结合Laplace尺度变换性质
$$
\begin{aligned}
\mathscr{L}^{-1}\left\{F(bp)\right\} &= \frac{1}{b}f\left(\frac{t}{b}\right) \\
W\left(\frac{1}{t^*}\right) &= \mathscr{L}^{-1}\left\{\frac{2}{p^*}K_0(2\sqrt{p^*})\right\}=W(u)
\end{aligned}
\tag{E-61}
$$

**注意:** $t^*$ 与 $p$ 对应，为无量纲时间，当需要计算 $W(u)$ 时，程序中 $t^*$ 赋值 $1/u$ 即可。

```{python}
import math
import numpy as np
from scipy.special import kv

# ---------- Theis ----------
def trans_theis(p: float) -> float:
    """2 * K0(2*sqrt(p)) / p"""
    arg = 2.0 * math.sqrt(p)
    return 2.0 * kv(0, arg) / p

# ------------------- 测试 -------------------
# Theis: u = 1/t*
n_terms = 10
u_vals = np.array([1, 0.1, 0.01, 0.001, 0.0001])
t_vals = 1/u_vals
print("Theis W(u):")

# 创建反演器
lapinv_theis = make_lapinv(trans_theis)

res_vals = lapinv_theis(n_terms, t_vals)
for ui, fi in zip(u_vals, res_vals):
    print(f"u = {ui:.2e}, W = {fi:.4e}")    
```

**定降深井模型（Jacob-Lohman）反演**

降深函数：
$$
\begin{aligned}
\bar{A}(p,\bar{r})&=\frac{K_0\left(\sqrt{p}\,\bar{r}\right)}{pK_0\left(\sqrt{p}\right)},& \bar{s}=s_w \bar{A}(p,\bar{r}) \\
A(\bar{t},\bar{r})&=\mathscr{L}^{-1}\{\bar{A}(p,\bar{r})\},& s=s_w A(\bar{t},\bar{r})
\end{aligned}
\tag{E-62}
$$
式中 $A(\bar{t},\bar{r})$ 为降深函数。

**注意:** $\bar{t}$ 与 $p$ 对应，为无量纲时间。

```{python}
import math
import numpy as np
from scipy.special import kv

# ---------- Jacob-Lohman (降深) ----------
def make_trans_jl_s(r_val: float):
    """返回闭包：K0(r_val*sqrt(p)) / (K0(sqrt(p)) * p)"""
    def transform(p: float) -> float:
        s = math.sqrt(p)
        return kv(0, r_val * s) / (kv(0, s) * p)
    return transform

# 测试 
n_terms = 10
r = 5.0
t_vals = np.array([1, 2, 3, 4, 5])
print(f"Jacob-Lohman A(t, {r:.2f}):")

# 创建反演器
trans_jl_s = make_trans_jl_s(r)
lapinv_jl_s = make_lapinv(trans_jl_s)

res_vals = lapinv_jl_s(n_terms, t_vals)
for ti, fi in zip(t_vals, res_vals):
    print(f"t = {ti:4.2f} , A = {fi:.4e}")
```

记 $Q_w$ 为自流井流量，则
$$
\begin{aligned}
Q_w(\bar{t}) &= 2\pi T s_w G(\bar{t}) \\
&= 2\pi T s_w \mathscr{L}^{-1}\left\{\frac{K_1(\sqrt{p})}{\sqrt{p}\,K_0(\sqrt{p})}\right\}
\end{aligned}
\tag{E-63}
$$
式中 $G(\bar{t})$ 为流量函数，无量纲时间 $\bar{t}=\frac{at}{r_w^2}$。

**注意:** $\bar{t}$ 与 $p$ 对应。

```{python}
import math
import numpy as np
from scipy.special import kv

# ---------- Jacob-Lohman (流量) ----------
def trans_jl_q(p: float) -> float:
    """K1(sqrt(p)) / (K0(sqrt(p)) * sqrt(p))"""
    s = math.sqrt(p)
    return kv(1, s) / (kv(0, s) * s)

# 测试
n_terms = 10
t_vals = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
print("Jacob-Lohman G(t):")

# 创建反演器
lapinv_jl_q = make_lapinv(trans_jl_q)

res_vals = lapinv_jl_q(n_terms, t_vals)
for ti, fi in zip(t_vals, res_vals):
    print(f"t = {ti:.2e} , G = {fi:.4e}")
```

**越流含水层完整井模型（Hantush-Jacob）反演**
$$
s=\frac{Q}{4\pi T}W(u,\beta)=\frac{Q}{4\pi T}\mathscr{L}^{-1}\left\{\frac{2}{p}K_0\left(\sqrt{\frac{p}{a}+\frac{1}{B^2}}r\right)\right\}
\tag{E-64}
$$
式中 $u=\frac{r^2S}{4Tt},\ \beta=\frac{r}{B}$。取 $b=\frac{r^2}{4a}$，则
$$
W\left(\frac{b}{t},\beta\right)=\mathscr{L}^{-1}\left\{\frac{2}{p}K_0\left(\sqrt{4bp+\beta^2}\right)\right\}
\tag{E-65}
$$

结合Laplace相似变换性质
$$
\begin{aligned}
\mathscr{L}^{-1}\left\{F(bp)\right\} &= \frac{1}{b}f\left(\frac{t}{b}\right) \\
W\left(\frac{1}{t^*},\beta\right) &= \mathscr{L}^{-1}\left\{\frac{2}{p^*}K_0\left(\sqrt{4p^*+\beta^2}\right)\right\}
\end{aligned}
\tag{E-66}
$$

**注意:** $t^*$ 与 $p$ 对应，为无量纲时间，当需要计算 $W(u,\beta)$ 时，程序中 $t^*$ 赋值 $1/u$ 即可。

```{python}
import math
import numpy as np
from scipy.special import kv

# ---------- Hantush-Jacob ----------
def make_trans_hantush(beta_val: float):
    """返回闭包：2*K0(sqrt(4*p + beta**2)) / p"""
    def transform(p: float) -> float:
        arg = math.sqrt(4.0 * p + beta_val**2)
        return 2.0 * kv(0, arg) / p
    return transform

# 测试
n_test = 10
beta = 0.01
t_arr = np.array([1, 10, 100, 1000, 10000])
print(f"Hantush-Jacob W(u, {beta:.2f}):")

# 创建反演器`
trans_hantush = make_trans_hantush(beta)
lapinv_hantush = make_lapinv(trans_hantush)

res_arr = lapinv_hantush(n_test, t_arr)
for ti, fi in zip(t_arr, res_arr):
    print(f"u = {1/ti:.2e} , W = {fi:.4e}")
```