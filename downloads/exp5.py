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
    # 实验 5 最小二乘法应用

    最小二乘法通过最小化误差平方和 $E(\beta)=\sum_i(y_i-\hat y_i)^2$
    确定拟合模型参数，是抽水试验求参的常用手段。本实验依次演示：
    线性最小二乘原理、$Q$-$s$ 曲线类型判别、Jacob 公式线性拟合（含交互式数据筛选）
    以及 Theis 公式非线性拟合。

    > 公共函数 `setup_matplotlib`、`setup_semilog_axes`、`initial_parameters`
    > 来自同目录下的 `common.py`。
    """)
    return

@app.cell
def _():
    import os
    import math

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.special import exp1
    from common import setup_matplotlib, setup_semilog_axes, initial_parameters

    setup_matplotlib()
    np.set_printoptions(precision=4)
    os.makedirs("fig_files/auto", exist_ok=True)
    return (np, plt, math, exp1, setup_semilog_axes, initial_parameters)

# ===================== 例 7 线性最小二乘原理 =====================
@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 例 7 线性最小二乘拟合原理

    已知观测数据 $\{(x_i,y_i)\}$，拟合直线 $y=\beta_0+\beta_1 x$。
    方法1 构造正规方程 $(X^TX)\beta=X^Ty$ 用 `numpy.linalg.solve` 求解；
    方法2 直接用 `numpy.linalg.lstsq` 求解超定方程组。
    """)
    return

@app.cell
def _(mo, np, plt):
    x7 = np.array([0.00, 0.30, 0.60, 0.90, 1.08, 1.20, 1.30, 1.48, 1.60,
                   1.70, 1.78, 1.85, 1.90, 1.95, 2.00])
    y7 = np.array([1.78, 1.91, 2.01, 2.12, 2.20, 2.22, 2.25, 2.32, 2.38,
                   2.41, 2.43, 2.47, 2.49, 2.48, 2.51])
    X7 = np.vstack([np.ones(len(x7)), x7]).T
    beta7 = np.linalg.solve(X7.T @ X7, X7.T @ y7)
    y_fit7 = beta7[0] + beta7[1] * x7
    residuals7 = np.sum((y7 - y_fit7) ** 2)
    beta7b, res7b, _, _ = np.linalg.lstsq(X7, y7, rcond=None)

    def draw_ex7():
        fig, ax = plt.subplots()
        x_val7 = np.linspace(0.25, 2.25, 100)
        y_val7 = beta7[0] + beta7[1] * x_val7
        ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="#505050")
        ax.set(xlim=(0.25, 2.25), ylim=(1.6, 2.6))
        ax.plot(x_val7, y_val7, '-', label='最小二乘拟合直线')
        ax.plot(x7, y7, '*', label='观测值')
        ax.set(xlabel='x', ylabel='y')
        plt.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                   title_fontproperties={'family': 'SimHei'})
        ax.set_title('线性最小二乘拟合', fontfamily='SimHei')
        plt.tight_layout()
        plt.savefig('fig_files/auto/least-squares-principle.png', dpi=300,
                    bbox_inches='tight')
        print(f'方法1 拟合参数: 截距 beta0 = {beta7[0]:.4f}, 斜率 beta1 = {beta7[1]:.4f}')
        print(f'方法1 残差平方和: {residuals7:.4e}')
        print(f'方法2 拟合参数: 截距 beta0 = {beta7b[0]:.4f}, 斜率 beta1 = {beta7b[1]:.4f}')
        print(f'方法2 残差平方和: {res7b[0]:.4e}')
        return fig

    mo.vstack([draw_ex7()])
    return

# ===================== 例 8 Q-s 曲线类型判别 =====================
@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 例 8 确定 $Q$-$s$ 曲线类型

    对稳定流抽水试验数据，分别按直线型、抛物线型、幂函数型、对数型
    线性化后做最小二乘拟合，比较各模型预测降深的残差平方和，RSS 最小者为最优类型。
    """)
    return

@app.cell
def _(mo, np, plt):
    Q_raw8 = np.array([320.54, 421.63, 536.54])
    s8 = np.array([1.16, 1.60, 1.90])
    Q8 = Q_raw8 / 1440
    beta1_8 = np.dot(s8, Q8) / np.dot(s8, s8)
    X_para8 = np.vstack([np.ones(len(Q8)), Q8]).T
    Y_para8 = s8 / Q8
    beta2_8 = np.linalg.solve(X_para8.T @ X_para8, X_para8.T @ Y_para8)
    X_power8 = np.vstack([np.ones(len(s8)), np.log10(s8)]).T
    Y_power8 = np.log10(Q8)
    beta3_8 = np.linalg.solve(X_power8.T @ X_power8, X_power8.T @ Y_power8)
    X_log8 = np.vstack([np.ones(len(s8)), np.log10(s8)]).T
    Y_log8 = Q8
    beta4_8 = np.linalg.solve(X_log8.T @ X_log8, X_log8.T @ Y_log8)

    def plot_Qs8(s, Q, beta1, beta2, beta3, beta4):
        fig, ax = plt.subplots()
        xmax = np.ceil(max(s * 10 + 1)) / 10
        ymax = np.ceil(max(Q * 10)) / 10
        ax.set(xlim=(0, xmax), ylim=(0, ymax),
               xlabel=r'$s_w\,(m)$', ylabel=r'$Q\,(m^3/min)$')
        ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="#505050")
        s_curve = np.linspace(1e-4, xmax, 100)
        ax.plot(s_curve, beta1 * s_curve, label='直线型')
        Q_para = (-beta2[0] + np.sqrt(beta2[0] ** 2 + 4 * beta2[1] * s_curve)) / (2 * beta2[1])
        ax.plot(s_curve, Q_para, label='抛物线型')
        Q_power = 10 ** beta3[0] * s_curve ** beta3[1]
        ax.plot(s_curve, Q_power, label='幂函数型')
        Q_log = beta4[0] + beta4[1] * np.log10(s_curve)
        ax.plot(s_curve, Q_log, label='对数型')
        ax.plot(s, Q, '*', label='观测值', markersize=10)
        plt.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                   title_fontproperties={'family': 'SimHei'})
        ax.set_title(r"Q - s 曲线类型对比", fontfamily='SimHei')
        return fig

    def draw_ex8():
        fig = plot_Qs8(s8, Q8, beta1_8, beta2_8, beta3_8, beta4_8)
        plt.tight_layout()
        plt.savefig('fig_files/auto/qs-curve-types.png', dpi=300, bbox_inches='tight')
        s_pred_linear8 = Q8 / beta1_8
        rss_linear8 = np.sum((s8 - s_pred_linear8) ** 2)
        s_pred_para8 = beta2_8[0] * Q8 + beta2_8[1] * Q8 ** 2
        rss_para8 = np.sum((s8 - s_pred_para8) ** 2)
        s_pred_power8 = (Q8 / 10 ** beta3_8[0]) ** (1 / beta3_8[1])
        rss_power8 = np.sum((s8 - s_pred_power8) ** 2)
        s_pred_log8 = 10 ** ((Q8 - beta4_8[0]) / beta4_8[1])
        rss_log8 = np.sum((s8 - s_pred_log8) ** 2)
        print('各模型预测降深 s 的残差平方和：')
        print(f'  直线型: RSS = {rss_linear8:.4e}，beta1 = {beta1_8:.4f}')
        print(f'抛物线型: RSS = {rss_para8:.4e}，beta2 = {beta2_8}')
        print(f'幂函数型: RSS = {rss_power8:.4e}，beta3 = {beta3_8}')
        print(f'  对数型: RSS = {rss_log8:.4e}，beta4 = {beta4_8}')
        return fig

    mo.vstack([draw_ex8()])
    return

# ===================== 例 9 Jacob 公式线性拟合 =====================
@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 例 9 Jacob 公式线性拟合

    单对数坐标下 $s=s_0+i\lg t$，拟合得斜率 $i$ 与截距 $s_0$ 后：

    $$T=\frac{0.183Q}{i},\quad S=\frac{2.25T}{r^2}10^{-s_0/i}$$

    先对全部数据拟合，再筛选中段数据（去掉前 5 组与后 3 组）重新拟合，
    最后用交互式滑块自由选择参与拟合的数据区间。
    """)
    return

@app.cell
def _(np, plt, setup_semilog_axes):
    def plot_jacob9(t, s, beta, title_suffix="", fname="all"):
        fig, ax = plt.subplots()
        ymax = np.ceil(max(s * 10)) / 10
        imin = np.floor(np.log10(min(t)))
        imax = np.ceil(np.log10(max(t)))
        setup_semilog_axes(ax, t, ymax, xlabel=r'时间 $t\,(min)$',
                           ylabel=r'降深 $s\,(m)$', label_family="KaiTi")
        t_line = np.logspace(imin, imax, 50)
        s_line = beta[0] + beta[1] * np.log10(t_line)
        ax.plot(t_line, s_line, label='Jacob 拟合直线')
        ax.plot(t, s, '*', label='观测值')
        plt.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                   title_fontproperties={'family': 'SimHei'})
        ax.set_title(f"最小二乘法 - Jacob 直线{title_suffix}", fontfamily='SimHei')
        plt.savefig(f"fig_files/auto/jacob-fit-{fname}.png", dpi=300)
        return fig

    Q9 = 528 / 1440
    r9 = 90.0
    t9 = np.array([1, 2, 4, 6, 9, 20, 30, 40, 50, 60,
                   90, 120, 150, 360, 550, 720])
    s9 = np.array([2.5, 3.9, 6.1, 8.0, 10.6, 16.8, 20.0, 22.6, 24.7, 26.4,
                   30.4, 33.0, 35.0, 42.6, 44.0, 44.5]) / 100
    X_all9 = np.vstack([np.ones(len(t9)), np.log10(t9)]).T
    beta_all9 = np.linalg.lstsq(X_all9, s9, rcond=None)[0]
    T_all9 = 0.183 * Q9 / beta_all9[1]
    S_all9 = 2.25 * T_all9 / r9 ** 2 * 10 ** (-beta_all9[0] / beta_all9[1])
    u_all9 = r9 ** 2 * S_all9 / (4 * T_all9 * t9)
    idx_sel9 = slice(5, -3)
    t_sel9 = t9[idx_sel9]
    s_sel9 = s9[idx_sel9]
    X_sel9 = np.vstack([np.ones(len(t_sel9)), np.log10(t_sel9)]).T
    beta_sel9 = np.linalg.lstsq(X_sel9, s_sel9, rcond=None)[0]
    T_sel9 = 0.183 * Q9 / beta_sel9[1]
    S_sel9 = 2.25 * T_sel9 / r9 ** 2 * 10 ** (-beta_sel9[0] / beta_sel9[1])
    u_sel9 = r9 ** 2 * S_sel9 / (4 * T_sel9 * t9)
    return (plot_jacob9, Q9, r9, t9, s9,
            beta_all9, beta_sel9, T_all9, S_all9, u_all9,
            T_sel9, S_sel9, u_sel9)

@app.cell
def _(mo, plot_jacob9, t9, s9, beta_all9, T_all9, S_all9, u_all9):
    print(f'全部数据：T = {T_all9:.4f} m^2/min, S = {S_all9:.4e}')
    print('全部数据对应的 u 值：')
    print(u_all9)
    mo.vstack([plot_jacob9(t9, s9, beta_all9, "（全部数据）", "all")])
    return

@app.cell
def _(mo, plot_jacob9, t9, s9, beta_sel9, T_sel9, S_sel9, u_sel9):
    print(f'筛选后数据：T = {T_sel9:.4f} m^2/min, S = {S_sel9:.4e}')
    print('筛选后数据对应的 u 值：')
    print(u_sel9)
    mo.vstack([plot_jacob9(t9, s9, beta_sel9, "（筛选数据）", "filtered")])
    return

# ---- 例 9 交互式数据筛选 ----
@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **交互式筛选**：拖动滑块选择参与拟合的数据区间（1-based 序号），
    实时更新 Jacob 直线拟合结果与参数。初始区间对应原程序的 `[5, 12]`（0-based）。
    """)
    return

@app.cell
def _(np, plt, setup_semilog_axes):
    def fit_jacob9(data_lims, t, s, Q, r):
        fig, ax = plt.subplots()
        ymax = np.ceil(max(s * 10)) / 10
        setup_semilog_axes(ax, t, ymax, xlabel=r'时间 $t\,(min)$',
                           ylabel=r'降深 $s\,(m)$', label_family="KaiTi")
        ax.set_title("Jacob最小二乘法", fontfamily='SimHei')
        i, j = data_lims
        j += 1
        X9 = np.vstack([np.ones(j - i), np.log10(t[i:j])]).T
        sol9 = np.linalg.lstsq(X9, s[i:j], rcond=None)
        beta9 = sol9[0]
        ax.plot(t, beta9[0] + beta9[1] * np.log10(t), label="拟合直线")
        ax.plot(t, s, "*", label="观测值")
        plt.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                   title_fontproperties={'family': 'SimHei'})
        plt.tight_layout()
        plt.savefig('fig_files/auto/jacob-fit-interactive.png', dpi=300,
                    bbox_inches='tight')
        T9 = 0.183 * Q / beta9[1]
        S9 = 2.25 * T9 / r ** 2 / 10 ** (beta9[0] / beta9[1])
        print(f'T = {T9:.4f}, S = {S9:.4e}')
        u9 = r ** 2 * S9 / (4 * t * T9)
        print('全部数据对应的 u 值：')
        print(u9)
        return fig

    return (fit_jacob9,)

@app.cell
def _(mo, t9):
    range9 = mo.ui.range_slider(
        start=1, stop=len(t9), step=1, value=[6, 13],
        label="选用数据:", show_value=True)
    ui9 = mo.vstack([range9])
    return range9, ui9

@app.cell
def _(fit_jacob9, range9, ui9, mo, t9, s9, Q9, r9):
    lo9, hi9 = range9.value
    data_lims9 = [lo9 - 1, hi9 - 1]
    mo.vstack([ui9, fit_jacob9(data_lims9, t9, s9, Q9, r9)])
    return

# ===================== 例 10 Theis 公式非线性拟合 =====================
@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 例 10 Theis 公式非线性拟合

    将降深 $s(T,S)$ 在初值 $(T_0,S_0)$ 处泰勒展开，构造关于步长
    $(\Delta T,\Delta S)$ 的线性最小二乘问题，用高斯-牛顿法迭代修正参数，
    直至收敛。初值由 `initial_parameters`（Jacob 公式）给出。
    """)
    return

@app.cell
def _(mo, np, plt, math, exp1, initial_parameters):
    def theis_drawdown10(S, T, t, Q, r):
        u = r ** 2 * S / (4 * T * t)
        return Q / (4 * np.pi * T) * exp1(u)

    def theis_gradient10(S, T, t, Q, r):
        u = r ** 2 * S / (4 * T * t)
        exp_neg_u = np.exp(-u)
        dsdS = -Q / (4 * np.pi * T * S) * exp_neg_u
        dsdT = Q / (4 * np.pi * T ** 2) * (-exp1(u) + exp_neg_u)
        return np.array([dsdS, dsdT]).T

    def theis_residual10(S, T, t, s, Q, r):
        return np.sum((s - theis_drawdown10(S, T, t, Q, r)) ** 2)

    def theis_model_fit10(t, s, Q, r, max_iter=1000, tol_S=1e-8, tol_T=1e-6):
        T, S, _, _ = initial_parameters(t, s, Q, r)
        print(f'初始参数: S={S:.6e}, T={T:.6f}')
        iteration = 0
        for iteration in range(max_iter):
            Y = s - theis_drawdown10(S, T, t, Q, r)
            X = theis_gradient10(S, T, t, Q, r)
            beta = np.linalg.solve(X.T @ X, X.T @ Y)
            dS, dT = beta
            while S + dS < 0:
                dS /= 2
            while T + dT < 0:
                dT /= 2
            S += dS
            T += dT
            if abs(dS) < tol_S and abs(dT) < tol_T:
                break
        else:
            print('警告: 循环超过最大迭代次数，请检查程序！')
        return S, T, iteration

    def theis_model_plot10(t, s, Q, r, S, T):
        xmin = 10 ** math.floor(math.log10(min(t)))
        xmax = 10 ** math.ceil(math.log10(max(t)))
        ymin = 10 ** math.floor(math.log10(min(s)))
        ymax = 10 ** math.ceil(math.log10(max(s)))
        fig, ax = plt.subplots()
        ax.set(xscale="log", yscale="log", xlim=(xmin, xmax), ylim=(ymin, ymax))
        ax.set_xlabel(r'$\lg\,t$', fontfamily="KaiTi")
        ax.set_ylabel(r'$\lg\,s$', fontfamily="KaiTi")
        ax.set_title("最小二乘法-Theis公式拟合", fontfamily='SimHei')
        ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="#505050")
        ax.grid(True, which="minor", linestyle="-", linewidth=0.4, color="#808080")
        ax.set_aspect('equal')
        x_log = np.arange(np.log10(xmin), np.log10(xmax), 0.01)
        x = np.power(10, x_log)
        y = theis_drawdown10(S, T, x, Q, r)
        ax.plot(x, y, label='拟合曲线')
        ax.plot(t, s, '*', label='观测值')
        plt.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                   title_fontproperties={'family': 'SimHei'})
        plt.tight_layout()
        plt.savefig('fig_files/auto/theis-nonlinear-fit.png', dpi=300,
                    bbox_inches='tight')
        return fig

    r10, Q10 = 140.0, 1440
    t10 = np.array([10, 20, 30, 40, 60, 80, 100, 120, 150, 210, 270,
                    330, 400, 450, 645, 870, 990, 1185])
    Q10 = Q10 / 1440.0
    s10 = np.array([0.16, 0.48, 0.54, 0.65, 0.75, 1.0, 1.12, 1.22,
                    1.36, 1.55, 1.7, 1.83, 1.89, 1.98, 2.17, 2.38,
                    2.46, 2.54])
    S10, T10, iters10 = theis_model_fit10(t10, s10, Q10, r10)
    print(f'循环次数 = {iters10}')
    print(f'T = {T10:.2f} m²/d, S = {S10:.4e}')
    print(f'RSS = {theis_residual10(S10, T10, t10, s10, Q10, r10):.4e}')
    mo.vstack([theis_model_plot10(t10, s10, Q10, r10, S10, T10)])
    return

if __name__ == "__main__":
    app.run()