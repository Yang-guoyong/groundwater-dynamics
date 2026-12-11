import marimo

__generated_with = "0.25.2"
app = marimo.App()

@app.cell
def _():
    import marimo as mo
    return (mo,)

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 实验 4 交互式直线图解法求参

    以 $s$-$\lg t$ 关系为例，Jacob 近似公式可表示为：

    $$s\sim\frac{0.183Q}{T}\lg t +\frac{0.183Q}{T}\lg\frac{2.25T}{r^2S}$$

    将其改写为点斜式 $s=i\lg x-i\lg x_0$，式中 $i=\dfrac{0.183Q}{T}$ 为直线斜率，
    $x=t$ 为时间变量，$x_0=\dfrac{r^2S}{2.25T}$ 为时间轴上的截距（即降深为零时对应的时间 $t_0$）。

    调整截距 $x_0$ 与斜率 $i$ 使直线与观测数据最佳拟合，即可计算：

    $$T=\frac{0.183Q}{i},\quad S=\frac{2.25T x_0}{r^2}$$

    > 公共函数 `setup_matplotlib`、`setup_semilog_axes`、`initial_parameters` 来自 `common.py`。
    """)
    return

@app.cell
def _():
    import os
    import math
    import numpy as np
    import matplotlib.pyplot as plt
    from common import setup_matplotlib, setup_semilog_axes, initial_parameters

    setup_matplotlib()
    np.set_printoptions(precision=4)
    os.makedirs("fig_files/auto", exist_ok=True)

    def line_fit(x0, slope, t, s, Q, r):
        fig, ax = plt.subplots()
        ymin = 0.0
        ymax = math.ceil(max(s * 10 + 0.5)) / 10
        imin = math.floor(math.log10(min(t)))
        imax = math.ceil(math.log10(max(t)))
        xmin = 10**imin
        xmax = 10**imax
        setup_semilog_axes(ax, t, ymax, ymin=ymin)
        t_line = np.linspace(xmin, xmax, 50)
        s_line = slope * np.log10(t_line / x0)
        ax.plot(t_line, s_line, label="拟合直线")
        ax.plot(t, s, '*', label="观测值")
        plt.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                   title_fontproperties={'family': 'SimHei'})
        ax.set_title("Jacob 直线图解法", fontfamily='SimHei')
        plt.tight_layout()
        plt.savefig('fig_files/auto/jacob-line-match.png', dpi=300,
                    bbox_inches='tight')
        T = 0.183 * Q / slope
        S = 2.25 * T * x0 / r**2
        print(f'导水系数 T = {T:.4f} m^2/min')
        print(f'储水系数 S = {S:.4e}')
        return fig

    # 例 4 数据
    Q4 = 528 / 1440
    r4 = 90.0
    t4 = np.array([1, 2, 4, 6, 9, 20, 30, 40, 50, 60,
                   90, 120, 150, 360, 550, 720])
    s4 = np.array([2.5, 3.9, 6.1, 8.0, 10.6, 16.8, 20.0,
                   22.6, 24.7, 26.4, 30.4, 33.0, 35.0,
                   42.6, 44.0, 44.5]) / 100
    T_est4, S_est4, x0_est4, slope_est4 = initial_parameters(t4, s4, Q4, r4)
    x0_min4 = x0_est4 * 10**(-0.5)
    x0_max4 = x0_est4 * 10**(0.5)
    x0_step4 = (x0_max4 - x0_min4) / 50
    return (np, plt, line_fit, Q4, r4, t4, s4,
            x0_est4, slope_est4, x0_min4, x0_max4, x0_step4)

@app.cell
def _(mo, x0_est4, slope_est4, x0_min4, x0_max4, x0_step4):
    x0_slider4 = mo.ui.slider(
        start=x0_min4, stop=x0_max4, step=x0_step4,
        value=3.564, label="截距:", show_value=True)
    slope_slider4 = mo.ui.slider(
        start=slope_est4 - 0.5, stop=slope_est4 + 0.5, step=0.01,
        value=0.215, label="斜率:", show_value=True)
    ui4 = mo.vstack([x0_slider4, slope_slider4])
    return x0_slider4, slope_slider4, ui4

@app.cell
def _(Q4, line_fit, mo, r4, s4, slope_slider4, t4, ui4, x0_slider4):
    mo.vstack([ui4, line_fit(
        x0_slider4.value, slope_slider4.value, t4, s4, Q4, r4)])
    return

if __name__ == "__main__":
    app.run()
