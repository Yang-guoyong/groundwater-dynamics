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
    # 实验 1 Dupuit 公式与影响半径经验公式求参

    ## 影响半径的经验公式

    - **吉哈尔特公式（承压水）**：$R = 10\, s_w \sqrt{K}$
    - **库萨金公式（潜水）**：$R = 2\, s_w \sqrt{K H_0}$

    式中 $K$ 为渗透系数 ($m/d$)，$s_w$ 为设计降深 ($m$)，$H_0$ 为含水层静止水位厚度 ($m$)。
    上述为经验公式，变量采用其他单位时常系数会相应变化。

    ## 单孔抽水试验计算

    承压水井联立 Dupuit 公式与经验公式迭代求解：

    $$
    \begin{cases}
    K = \dfrac{Q}{2\pi M s_w}\ln\dfrac{R}{r_w} \\[6pt]
    R = 10\, s_w\sqrt{K}
    \end{cases}
    $$

    迭代：先设 $K$ 初值，按经验公式算 $R$，再由 Dupuit 公式算新的 $K$，
    直到两次结果绝对误差小于误差限。
    """)
    return

@app.cell
def _():
    import numpy as np

    np.set_printoptions(formatter={'float': '{:.4f}'.format})

    # ---- 方法：单组数据迭代 ----
    def calculate_permeability_1(Q, M, sw, rw, tolerance=1e-4):
        K = 1.0
        error = np.inf
        while error > tolerance:
            R = 10 * sw * np.sqrt(K)
            new_K = Q / (2 * np.pi * M * sw) * np.log(R / rw)
            error = np.abs(new_K - K)
            K = new_K
        return K, R

    Q = 320.54      # m^3/d
    M = 16.5        # m
    rw = 0.4        # m
    sw = 1.16       # m
    K, R = calculate_permeability_1(Q, M, sw, rw)
    print('渗透系数 K = {:.4f} m/d'.format(K))
    print('影响半径 R = {:.4f} m'.format(R))

    # ---- 方法：数组批量计算 ----
    def calculate_permeability_2(Q, M, sw, rw, tolerance=1e-4):
        K = np.ones_like(Q)
        error = np.inf
        while np.any(error > tolerance):
            R = 10 * sw * np.sqrt(K)
            new_K = Q / (2 * np.pi * M * sw) * np.log(R / rw)
            error = np.abs(new_K - K)
            K = new_K
        return K, R

    Q = np.array([320.54, 421.63, 536.54])
    M = np.array([16.5, 16.5, 16.5])
    rw = np.array([0.4, 0.4, 0.4])
    sw = np.array([1.16, 1.60, 1.90])
    K, R = calculate_permeability_2(Q, M, sw, rw)
    print('渗透系数 K =', K, 'm/d')
    print('影响半径 R =', R, 'm')

    # ---- 方法：np.vectorize 向量化 ----
    calculate_permeability_3 = np.vectorize(calculate_permeability_1)
    Q = np.array([320.54, 421.63, 536.54])
    M = np.array([16.5, 16.5, 16.5])
    rw = np.array([0.4, 0.4, 0.4])
    sw = np.array([1.16, 1.60, 1.90])
    K, R = calculate_permeability_3(Q, M, sw, rw, tolerance=1e-4)
    print('渗透系数 K =', K, 'm/d')
    print('影响半径 R =', R, 'm')
    return

if __name__ == "__main__":
    app.run()
