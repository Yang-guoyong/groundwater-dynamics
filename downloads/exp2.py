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
    # 实验 2 交互式配线法求参

    井流模型的解通常具有如下形式：

    $$\frac{4\pi Ts}{Q}=W(u,\cdots)$$

    其中 $W(u,\cdots)$ 为无量纲标准井函数。在双对数坐标系下，观测数据 $(s,t)$
    的曲线形态与井函数标准曲线相同，通过匹配后的坐标位移量即可求得水文地质参数。
    配线法步骤：先绘制标准曲线，再移动观测数据曲线，根据水平与垂直方向的位移量
    确定参数 $T$ 和 $S$。

    > 公共函数 `plot_type_curves`、`hantush_jacob`、`initial_parameters`、
    > `setup_matplotlib` 均来自同目录下的 `common.py`。
    """)
    return

@app.cell
def _():
    import os

    import numpy as np
    import matplotlib.pyplot as plt
    from common import (
        setup_matplotlib,
        plot_type_curves,
        initial_parameters,
        hantush_jacob,
    )

    setup_matplotlib(tick_in=True)
    np.set_printoptions(precision=4)
    os.makedirs("fig_files/auto", exist_ok=True)

    def Theis_fit(dx, dy, tr2, s, Q, title_suffix="", fname="theis-match"):
        """绘制 Theis 配线图并计算参数。
        dx, dy : 水平、垂直方向的对数位移量
        tr2    : 观测数据中的 t/r^2 值数组
        s      : 降深数组
        Q      : 抽水量 (m^3/min)
        """
        fig, ax = plt.subplots()
        plot_type_curves(ax, betas=[0], labels=["Theis 标准曲线"],
                         linestyles=["-"])
        ax.plot(tr2 * 10**dx, s * 10**dy, "*", label="观测值")
        plt.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                   title_fontproperties={'family': 'SimHei'})
        ax.set_title(f"{title_suffix}", fontfamily='SimHei')
        plt.tight_layout()
        plt.savefig(f"fig_files/auto/{fname}.png", dpi=300,
                    bbox_inches='tight')
        T = 10**dy * Q / (4 * np.pi)
        S = 10**(-dx) * 4 * T
        print(f'导水系数: T = {T:.4f} m^2/min')
        print(f'储水系数: S = {S:.4e}')
        return fig

    def Hantush_Jacob_fit(dx, dy, beta, t, s, Q, r):
        fig, ax = plt.subplots()
        plot_type_curves(ax, betas=[0, beta],
                         labels=["Theis", rf"Hantush-Jacob ($\beta$={beta:.2f})"],
                         linestyles=["--", "-"])
        ax.plot(t * 10**dx, s * 10**dy, '*', label="观测值")
        plt.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                   title_fontproperties={'family': 'SimHei'})
        ax.set_title("Hantush-Jacob 配线法", fontfamily='SimHei')
        plt.tight_layout()
        plt.savefig('fig_files/auto/hantush-jacob-match.png', dpi=300,
                    bbox_inches='tight')
        T = Q / (4 * np.pi) * 10**dy
        S = 4 * T / r**2 * 10**(-dx)
        print(f'导水系数 T = {T:.4f} m^2/min')
        print(f'储水系数 S = {S:.4e}')
        if beta > 0:
            B = r / beta
            print(f'越流因素 B = {B:.2f} m')
        u = r**2 * S / (4 * T * t)
        s_calc = Q / (4 * np.pi * T) * hantush_jacob(u, beta)
        RSS = np.sum((s_calc - s)**2)
        print(f'残差平方和 RSS = {RSS:.4e}')
        return fig

    # ---- 例 2：单孔观测数据 ----
    Q2 = 60.0 / 60
    r1_2 = 43.0
    t1_2 = np.array([10, 20, 30, 40, 60, 80, 100, 120, 150, 210,
                     270, 330, 400, 450, 645, 870, 990, 1185])
    s1_2 = np.array([0.73, 1.28, 1.53, 1.72, 1.96, 2.14, 2.28,
                     2.39, 2.54, 2.77, 2.99, 3.10, 3.20, 3.26,
                     3.47, 3.68, 3.77, 3.85])
    tr2_2 = t1_2 / r1_2**2
    T_est2, S_est2, _, _ = initial_parameters(t1_2, s1_2, Q2, r1_2)
    dx_init2 = np.log10(4 * T_est2 / S_est2)
    dy_init2 = np.log10(4 * np.pi * T_est2 / Q2)

    return (np, plt, Theis_fit, Hantush_Jacob_fit,
            Q2, r1_2, t1_2, s1_2, tr2_2, dx_init2, dy_init2)

@app.cell
def _(dx_init2, dy_init2, mo):
    dx_slider2 = mo.ui.slider(
        start=dx_init2 - 0.5, stop=dx_init2 + 0.5, step=0.01,
        value=dx_init2, label="水平位移:", show_value=True)
    dy_slider2 = mo.ui.slider(
        start=dy_init2 - 0.5, stop=dy_init2 + 0.5, step=0.01,
        value=dy_init2, label="垂直位移:", show_value=True)
    ui2 = mo.vstack([dx_slider2, dy_slider2])
    return dx_slider2, dy_slider2, ui2

@app.cell
def _(Q2, Theis_fit, dx_slider2, dy_slider2, mo, s1_2, tr2_2, ui2):
    mo.vstack([ui2, Theis_fit(
        dx_slider2.value, dy_slider2.value, tr2_2, s1_2, Q2,
        title_suffix="单孔Theis配线法", fname="theis-single")])
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 例 3 多孔观测数据

    把两个观测孔的 $t/r^2$ 数据拼接到同一横轴上再行拟合。`Theis_fit`
    子例程与单孔完全相同，直接复用。
    """)
    return

@app.cell
def _(initial_parameters, np):
    # ---- 例 3：多孔观测数据 ----
    Q3 = 60.0 / 60
    r1_3 = 43.0
    t1_3 = np.array([10, 20, 30, 40, 60, 80, 100, 120, 150, 210,
                     270, 330, 400, 450, 645, 870, 990, 1185])
    s1_3 = np.array([0.73, 1.28, 1.53, 1.72, 1.96, 2.14, 2.28, 2.39, 2.54, 2.77,
                     2.99, 3.10, 3.20, 3.26, 3.47, 3.68, 3.77, 3.85])
    r2_3 = 140.0
    t2_3 = np.array([10, 20, 30, 40, 60, 80, 100, 120, 150, 210,
                     270, 330, 400, 450, 645, 870, 990, 1185])
    s2_3 = np.array([0.16, 0.48, 0.54, 0.65, 0.75, 1.00, 1.12, 1.22, 1.36, 1.55,
                     1.70, 1.83, 1.89, 1.98, 2.17, 2.38, 2.46, 2.54])
    tr2_3 = np.concatenate((t1_3 / r1_3**2, t2_3 / r2_3**2))
    s3 = np.concatenate((s1_3, s2_3))
    T_est3, S_est3, _, _ = initial_parameters(t1_3, s1_3, Q3, r1_3)
    dx_init3 = np.log10(4 * T_est3 / S_est3)
    dy_init3 = np.log10(4 * np.pi * T_est3 / Q3)
    return Q3, s3, tr2_3, dx_init3, dy_init3

@app.cell
def _(dx_init3, dy_init3, mo):
    dx_slider3 = mo.ui.slider(
        start=dx_init3 - 0.5, stop=dx_init3 + 0.5, step=0.01,
        value=3.34, label="水平位移:", show_value=True)
    dy_slider3 = mo.ui.slider(
        start=dy_init3 - 0.5, stop=dy_init3 + 0.5, step=0.01,
        value=0.25, label="垂直位移:", show_value=True)
    ui3 = mo.vstack([dx_slider3, dy_slider3])
    return dx_slider3, dy_slider3, ui3

@app.cell
def _(Q3, Theis_fit, dx_slider3, dy_slider3, mo, s3, tr2_3, ui3):
    mo.vstack([ui3, Theis_fit(
        dx_slider3.value, dy_slider3.value, tr2_3, s3, Q3,
        title_suffix="多孔Theis配线法", fname="theis-multi")])
    return

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Hantush-Jacob 公式的配线法

    与 Theis 配线法原理相同，唯一区别在于需根据特定曲线确定越流因素 $B$：

    $$T=\frac{Q}{4\pi}10^{\Delta\lg(s)},\quad S=\frac{4T}{r^2}10^{-\Delta\lg(t)}$$

    输入参数 $\beta=r/B$ 绘制对应的 Hantush-Jacob 标准曲线，以最佳匹配确定 $\beta$。
    """)
    return

@app.cell
def _(initial_parameters, np):
    # ---- 例 4 数据 ----
    Q4 = 528 / 1440
    r4 = 90.0
    t4 = np.array([1, 2, 4, 6, 9, 20, 30, 40, 50, 60,
                   90, 120, 150, 360, 550, 720])
    s4 = np.array([2.5, 3.9, 6.1, 8.0, 10.6, 16.8, 20.0, 22.6, 24.7, 26.4,
                   30.4, 33.0, 35.0, 42.6, 44.0, 44.5]) / 100
    T_est4, S_est4, _, _ = initial_parameters(t4, s4, Q4, r4)
    dx_init4 = np.log10(4 * T_est4 / S_est4 / r4**2)
    dy_init4 = np.log10(4 * np.pi * T_est4 / Q4)
    return Q4, r4, t4, s4, dx_init4, dy_init4

@app.cell
def _(dx_init4, dy_init4, mo):
    dx_slider4 = mo.ui.slider(
        start=dx_init4 - 0.5, stop=dx_init4 + 0.5, step=0.01,
        value=-0.3, label="水平位移:", show_value=True)
    dy_slider4 = mo.ui.slider(
        start=dy_init4 - 0.5, stop=dy_init4 + 0.5, step=0.01,
        value=1.03, label="垂直位移:", show_value=True)
    beta_slider4 = mo.ui.slider(
        start=0.0, stop=3.0, step=0.01, value=0.08,
        label=r"$\beta$:", show_value=True)
    ui4 = mo.vstack([dx_slider4, dy_slider4, beta_slider4])
    return dx_slider4, dy_slider4, beta_slider4, ui4

@app.cell
def _(Q4, Hantush_Jacob_fit, beta_slider4, dx_slider4, dy_slider4,
      mo, r4, s4, t4, ui4):
    mo.vstack([ui4, Hantush_Jacob_fit(
        dx_slider4.value, dy_slider4.value,
        beta_slider4.value, t4, s4, Q4, r4)])
    return

if __name__ == "__main__":
    app.run()