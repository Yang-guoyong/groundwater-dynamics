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
    # 实验 6 一维显式有限差分法

    显式差分格式（时间向前差分、空间二阶中心差分）：

    $$u_j^{n+1}=r\,u_{j-1}^n+(1-2r)\,u_j^n+r\,u_{j+1}^n,
    \quad r=\frac{a\tau}{h^2}\le 0.5$$

    Neumann 边界采用虚拟节点法。本例定解问题：

    $$u_{xx}=u_t,\quad u(x,0)=\sin\!\frac{\pi x}{2},\quad
    u(0,t)=0,\quad u_x(1,t)=0$$

    精确解 $u(x,t)=e^{-\pi^2 t/4}\sin(\pi x/2)$。改变 `t_calc` 计算不同时刻。
    """)
    return

@app.cell
def _():
    import os

    import numpy as np
    import matplotlib.pyplot as plt
    from common import setup_matplotlib

    setup_matplotlib()
    np.set_printoptions(precision=4)
    os.makedirs("fig_files/auto", exist_ok=True)

    def exact_sol(x, t):
        return np.exp(-np.pi**2 / 4 * t) * np.sin(np.pi * x / 2)

    def explicit_fdm(init_func, a, t_end, nx=101, dt_safety=0.5,
                     bc_left_type='dirichlet', bc_right_type='dirichlet',
                     bc_left_val=0, bc_right_val=0):
        dx = 1.0 / (nx - 1)
        dt = dx**2 * dt_safety
        nt = int(t_end / dt)
        x = np.linspace(0, 1, nx)
        u = init_func(x)
        for _ in range(nt):
            u_prev = u.copy()
            u[1:-1] = u_prev[1:-1] + a * dt * (
                u_prev[2:] - 2 * u_prev[1:-1] + u_prev[:-2]) / dx**2
            if bc_left_type == 'dirichlet':
                u[0] = bc_left_val
            elif bc_left_type == 'neumann':
                g = bc_left_val
                u_left_vir = u_prev[1] - 2 * g * dx
                u[0] = u_prev[0] + a * dt * (
                    u_left_vir - 2 * u_prev[0] + u_prev[1]) / dx**2
            if bc_right_type == 'dirichlet':
                u[-1] = bc_right_val
            elif bc_right_type == 'neumann':
                g = bc_right_val
                u_right_vir = u_prev[-2] + 2 * g * dx
                u[-1] = u_prev[-1] + a * dt * (
                    u_prev[-2] - 2 * u_prev[-1] + u_right_vir) / dx**2
        return x, u, dt, nt

    def run_compare(u_exact, init_func, a, t_test=0.1, dt_safety=0.45,
                    bc_left_type='dirichlet', bc_right_type='dirichlet',
                    bc_left_val=0, bc_right_val=0, plot_exact=False):
        print("=" * 70)
        print("Neumann 边界：虚拟节点二阶格式")
        print("=" * 70)
        x, u_num, dt, nt = explicit_fdm(
            init_func, a, t_test, nx=101, dt_safety=dt_safety,
            bc_left_type=bc_left_type, bc_right_type=bc_right_type,
            bc_left_val=bc_left_val, bc_right_val=bc_right_val)
        print(f"时间步长 = {dt:.2e} | 迭代步数 = {nt}")
        fig, ax = plt.subplots()
        if plot_exact:
            u_ana = u_exact(x, t_test)
            max_err = np.max(np.abs(u_num - u_ana))
            print(f"最大误差 = {max_err:.2e}")
            ax.plot(x, u_ana, 'k-', linewidth=2, label='解析解')
        ax.plot(x, u_num, 'r--', linewidth=1.5, label='显式FDM数值解')
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.grid(True, which="major", linestyle="-", linewidth=0.6,
                color="#505050")
        ax.set_title(f'时刻 t = {t_test} 的图像', fontfamily='SimHei')
        ax.legend(loc='lower right', prop={"family": "KaiTi"}, title="图例",
                  title_fontproperties={'family': 'SimHei'})
        plt.tight_layout()
        plt.savefig('fig_files/auto/fdm-compare.png', dpi=300,
                    bbox_inches='tight')
        return fig

    # 模型参数
    coeff_a = 1.0
    init_cond = lambda x: np.sin(np.pi * x / 2)
    t_calc = 0.1
    left_bc_type = 'dirichlet'
    left_bc_val = 0.0
    right_bc_type = 'neumann'
    right_bc_val = 0.0
    fig6 = run_compare(
        exact_sol, init_func=init_cond, a=coeff_a, t_test=t_calc,
        dt_safety=0.45, bc_left_type=left_bc_type,
        bc_right_type=right_bc_type, bc_left_val=left_bc_val,
        bc_right_val=right_bc_val, plot_exact=True)
    return fig6

if __name__ == "__main__":
    app.run()