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
    # 实验 3 交互式拐点法求参

    Hantush-Jacob 公式：

    $$s=\frac{Q}{4\pi T}W(u,\beta),\quad u=\frac{r^2S}{4Tt},\ \beta=\frac{r}{B}$$

    单对数坐标下 $s$-$\lg t$ 曲线存在拐点 $P$，拐点处：

    $$t_p=\frac{SBr}{2T},\quad s_p=\frac{Q}{4\pi T}K_0\!\left(\frac{r}{B}\right),
    \quad i_p=\frac{2.3Q}{4\pi T}e^{-\frac{r}{B}}$$

    且 $2.3\dfrac{s_p}{i_p}=e^{\frac{r}{B}}K_0\!\left(\frac{r}{B}\right)$。

    **求参步骤**：1) 调拐点 $(t_p,s_p)$；2) 调切线斜率 $i_p$；
    3) 二分法解 $e^{\beta}K_0(\beta)-2.3s_p/i_p=0$ 得 $\beta=r/B$；
    4) 计算 $B=r/\beta$，$T=\dfrac{2.3Q}{4\pi i_p}e^{-\beta}$，$S=\dfrac{2Tt_p}{Br}$。
    """)
    return

@app.cell
def _():
    import os
    import math

    import numpy as np
    import scipy.special as sps
    from scipy.optimize import bisect
    import matplotlib.pyplot as plt
    from common import setup_matplotlib, setup_semilog_axes, hantush_jacob

    setup_matplotlib()
    np.set_printoptions(precision=4)
    os.makedirs("fig_files/auto", exist_ok=True)

    def inflection_point_fit(tp, sp, slope, t, s, Q, r):
        fig, ax = plt.subplots()
        imin = math.floor(math.log10(min(t)))
        imax = math.ceil(math.log10(max(t)))
        xmin = 10**imin
        xmax = 10**imax
        ymin = 0.0
        ymax = math.ceil(max(s * 10)) / 10
        setup_semilog_axes(ax, t, ymax, ymin=ymin)

        def f(beta):
            return np.exp(beta) * sps.k0(beta) - 2.3 * sp / slope
        beta = bisect(f, 0.01, 5)

        t_plot = 10**np.linspace(imin, imax, (imax - imin) * 10 + 1)
        T = 2.3 * Q * np.exp(-beta) / (4 * np.pi * slope)
        S = 2 * T * tp * beta / r**2
        B = r / beta
        u = 0.25 * r**2 * S / (T * t_plot)
        s_theory = 0.25 * Q * hantush_jacob(u, beta) / (np.pi * T)
        ax.plot(t_plot, s_theory, label="Hantush-Jacob 曲线")
        ax.plot(t_plot, sp + slope * np.log10(t_plot / tp), label="拐点切线")
        ax.plot(t, s, '*', label="观测值")
        ax.plot(tp, sp, marker="o", markersize=5, label="拐点")
        plt.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                   title_fontproperties={'family': 'SimHei'})
        ax.set_title("Hantush-Jacob拐点法", fontfamily='SimHei')
        plt.tight_layout()
        plt.savefig('fig_files/auto/inflection-point-match.png', dpi=300,
                    bbox_inches='tight')
        print(f'导水系数 T = {T:.4f} m^2/min')
        print(f'储水系数 S = {S:.4e}')
        print(f'越流因素 B = {B:.4f} m')
        return fig

    # ---- 例 5 数据 ----
    Q3 = 69.1 / 60
    r3 = 197.0
    t3 = np.array(
        [1, 4, 7, 10, 15, 20, 25, 30, 45, 60, 75, 90, 120, 150, 180, 210,
         240, 270, 300, 330, 360, 390, 420, 450, 480, 510, 540])
    s3 = np.array(
        [0.05, 0.054, 0.12, 0.175, 0.26, 0.33, 0.383, 0.425, 0.52, 0.575,
         0.62, 0.64, 0.685, 0.725, 0.735, 0.755, 0.76, 0.76, 0.763, 0.77,
         0.772, 0.785, 0.79, 0.792, 0.794, 0.795, 0.796])
    sp_initial = 0.5 * s3[-1]
    idx = np.where(s3 > sp_initial)[0][0]
    tp_initial = t3[idx]
    slope_initial = (s3[idx] - s3[idx + 1]) / np.log10(t3[idx] / t3[idx + 1])
    tp_min = tp_initial * 10**(-0.5)
    tp_max = tp_initial * 10**(0.5)
    tp_step = (tp_max - tp_min) / 50
    slope_min = slope_initial - 0.5
    slope_max = slope_initial + 0.5

    return (inflection_point_fit, Q3, r3, t3, s3,
            tp_min, tp_max, tp_step, slope_min, slope_max)

@app.cell
def _(mo, tp_min, tp_max, tp_step, slope_min, slope_max):
    tp_slider = mo.ui.slider(start=tp_min, stop=tp_max, step=tp_step,
                             value=26.6, label="拐点时间:", show_value=True)
    sp_number = mo.ui.number(start=0.0, stop=1.0, step=0.001, value=0.398,
                             label="拐点降深:")
    slope_slider = mo.ui.slider(start=slope_min, stop=slope_max, step=0.01,
                                value=0.5, label="切线斜率:", show_value=True)
    ui3 = mo.vstack([tp_slider, sp_number, slope_slider])
    return tp_slider, sp_number, slope_slider, ui3

@app.cell
def _(inflection_point_fit, Q3, r3, t3, s3,
      tp_slider, sp_number, slope_slider, ui3, mo):
    mo.vstack([ui3, inflection_point_fit(
        tp_slider.value, sp_number.value, slope_slider.value,
        t3, s3, Q3, r3)])
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **参考结果**（与配线法对比）：
    $T=0.3093\ \mathrm{m^2/min}$，$S=1.3134\times10^{-4}$，$B=635.90\ \mathrm{m}$。
    """)
    return

if __name__ == "__main__":
    app.run()
