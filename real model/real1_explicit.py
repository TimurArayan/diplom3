import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import time
from scipy.interpolate import CubicSpline
from circulatory_system import CirculatorySystem
from scipy.optimize import fsolve

###
rho = 1060.0
mu = 4.0e-3 
Pext = 0.0
L = 0.126
A0_cm2 = 0.220
A0 = A0_cm2 * 1e-4
h = 0.0003
E = 700e3
nu = 0.5
beta = (sqrt(pi) * h * E) / (A0 * (1 - nu**2)) 
KR = 8.0 * np.pi * mu / rho 

R1 = 3.38e8
R2 = 1.78e9
C = 1.75e-10
P_out_venous = 0.0

Nx = 100
dx = L / (Nx-1)
x = np.linspace(0, L, Nx)


circ_system = CirculatorySystem(heart_rate=75)
T_cycle = 60.0 / circ_system.heart_rate  

t_end = T_cycle * 3 
CFL = 1

MMHG_TO_PA = 133.322


# --- ИСПРАВЛЕННОЕ P_of_A (как в MoC) ---
def P_of_A(A, beta, A0, Pext=0.0):
    A_safe = np.maximum(A, 1e-16)
    return Pext + beta * (np.sqrt(A_safe) - np.sqrt(A0))

def Pin_benchmark(t):
    return circ_system.arterial_pressure_graph(t) * MMHG_TO_PA

def update_Pc(Pc, Q_L, dt):
    return Pc + (dt / C) * (Q_L - (Pc - P_out_venous) / R2)


def wave_speed_state(A, Q, beta, rho):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    # --- c здесь также должно использовать P_of_A для производной dP/dA ---
    # c = sqrt( (dp/dA) * A / rho )
    # dP/dA для Pext + beta * (sqrt(A) - sqrt(A0)) равно beta / (2 * sqrt(A))
    # поэтому c = sqrt( (beta / (2 * sqrt(A))) * A / rho ) = sqrt( beta * sqrt(A) / (2 * rho) )
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return u, c


def flux_AQ_state(A, Q, beta, rho, Pext, A0):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    P = P_of_A(A_safe, beta, A0, Pext)
    F0 = Q
    F1 = Q * u + A_safe * P / rho
    return np.array([F0, F1])



def run_simulation_explicit():
    U = np.zeros((2, Nx))
    U[0, :] = A0
    U[1, :] = 0.0
    Pc = P_out_venous

    history = {'t': [], 'U': []}
    t = 0.0
    step = 0
    t_start = time.time()

    while t < t_end - 1e-12:
        A_curr, Q_curr = U[0, :], U[1, :]
        u_curr, c_curr = wave_speed_state(A_curr, Q_curr, beta, rho)
        smax = np.max(np.abs(u_curr) + c_curr)
        dt = CFL * dx / smax
        if t + dt > t_end:
            dt = t_end - t

        # === 1. Давление на входе (аналогично MOC) ===
        Pin = Pin_benchmark(t)

        # Используем значение внутри сосуда (вторая ячейка) для вычисления волны
        u_int, c_int = wave_speed_state(U[0, 1], U[1, 1], beta, rho)
        W2_inside = u_int - 4.0 * c_int

        # Решаем уравнение f(A) = P_of_A(A) - Pin = 0 для новой площади A_in
        def eq_in(A_arr):
            A = A_arr[0]
            c_from_A = np.sqrt((beta / (2 * rho)) * np.sqrt(np.maximum(A, 1e-16)))
            u_from_W2 = W2_inside + 4 * c_from_A
            Q_from_A = A * u_from_W2
            return P_of_A(A, beta, A0) - Pin

        A_guess = U[0, 0]
        sol, _, succ, _ = fsolve(eq_in, [A_guess], full_output=True)
        if succ and sol[0] > 0:
            A_in = sol[0]
            c_in = np.sqrt((beta / (2 * rho)) * np.sqrt(np.maximum(A_in, 1e-16)))
            u_in = W2_inside + 4 * c_in
            Qin = A_in * u_in
        else:
            A_in, Qin = U[0, 0], U[1, 0]

        # === 2. Шаг по времени (Runge–Kutta 3) ===
        U = step_RK3(U, Qin, dt, beta, rho, Pext, A0, KR, dx, apply_filter=True, alpha_filter=0.01)

        # === 3. Выход: трёхэлементная модель Виндельселя ===
        Q_L = U[1, -1]
        P_L = P_of_A(U[0, -1], beta, A0)
        Pc = Pc + (dt / C) * (Q_L - (Pc - P_out_venous) / R2)
        P_target = Pc + Q_L * R1
        dP = P_target - P_L
        U[0, -1] += (dP / beta) * np.sqrt(A0)

        # === 4. Время и история ===
        t += dt
        print(t)
        history['t'].append(t)
        history['U'].append(U.copy())

    print(f"Simulation finished in {time.time() - t_start:.2f}s")
    return history



def rhs_central(U, Qin_val, beta, rho, Pext, A0, KR, dx):
    Nx = U.shape[1]
    Uext = np.zeros((2, Nx + 2))
    Uext[:, 1:-1] = U # Внутренние точки

    # --- Граничное условие на входе (x=0): Заданный Qin ---
    # Здесь нужно установить A и Q. Если Q задано, то для A нужно предположение
    # Самый простой способ: использовать значение из внутренней точки (экстраполяция 0-го порядка)
    # Или, если Q задано, то можно зафиксировать A=A0 на границе для простоты.
    # Давайте пока установим Q[0]=Qin_val, а A[0]=A[1] (экстраполяция)
    Uext[1, 0] = Qin_val # Q на входе
    Uext[0, 0] = Uext[0, 1] # A на входе - экстраполяция 0-го порядка

    # --- Граничное условие на выходе (x=L): Абсорбирующее ---
    # Экстраполяция 0-го порядка: U_ext[-1] = U_ext[-2]
    Uext[:, -1] = Uext[:, -2]

    F = np.zeros_like(Uext)
    for i in range(Uext.shape[1]):
        F[:, i] = flux_AQ_state(Uext[0, i], Uext[1, i], beta, rho, Pext, A0)

    # Центральные разности для пространственных производных
    dF_dx = (F[:, 2:] - F[:, :-2]) / (2.0 * dx)
    
    # Правая часть dU/dt = -dF/dx + S
    r = -dF_dx

    # Член источника для вязкости (применяется только к уравнению импульса, второе уравнение)
    A = U[0, :]
    Q = U[1, :]
    u = Q / np.maximum(A, 1e-16)
    r[1, :] += -KR * u

    return r



def step_RK3(U, Qin_val, dt, beta, rho, Pext, A0, KR, dx, apply_filter=False, alpha_filter=0.05):
    # k1 = rhs(U)
    k1 = rhs_central(U, Qin_val, beta, rho, Pext, A0, KR, dx)
    U1 = U + dt * k1

    # k2 = rhs(U1)
    k2 = rhs_central(U1, Qin_val, beta, rho, Pext, A0, KR, dx)
    U2 = 0.75 * U + 0.25 * (U1 + dt * k2)

    # k3 = rhs(U2)
    k3 = rhs_central(U2, Qin_val, beta, rho, Pext, A0, KR, dx)
    Unew = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * k3)

    if apply_filter:
        Uf = Unew.copy()
        # Применяем фильтр к внутренним точкам, чтобы не затрагивать границы
        Uf[:, 1:-1] = (1 - 2 * alpha_filter) * Unew[:, 1:-1] + alpha_filter * (Unew[:, 0:-2] + Unew[:, 2:])
        return Uf
    return Unew


# ------------------ графики (как в MoC) ------------------
def plot_results(history):
    PA_TO_MMHG = 1 / 133.322
    M3S_TO_MLS = 1e6
    M_TO_MM = 1000

    times = np.array(history['t'])
    sort_idx = np.argsort(times)
    t_plot = times[sort_idx]
    U_frames = np.array(history['U'])[sort_idx]  # (nt,2,Nx)

    P_mid = P_of_A(U_frames[:, 0, Nx // 2], beta ,A0) * PA_TO_MMHG
    P_in = P_of_A(U_frames[:, 0, 0], beta ,A0) * PA_TO_MMHG
    P_out = P_of_A(U_frames[:, 0, -1], beta ,A0) * PA_TO_MMHG
    delta_P = P_in - P_out
    Q_mid = U_frames[:, 1, Nx // 2] * M3S_TO_MLS

    r_mid_m = np.sqrt(U_frames[:, 0, Nx // 2] / pi)
    r_min_m = np.min(r_mid_m)
    delta_r = (r_mid_m - r_min_m) * M_TO_MM

    fig, axs = plt.subplots(2, 2, figsize=(13, 11.8))
    fig.suptitle("EXPLICIT", fontsize=16)

    axs[0, 0].plot(t_plot, P_in, color='red', label='in')
    axs[0, 0].plot(t_plot, P_mid, color='green', label='mid')
    axs[0, 0].plot(t_plot, P_out, color='blue', label='out')
    axs[0, 0].set_title("(a) Pressure (mmHg)")
    axs[0, 0].legend(); axs[0,0].grid(True)
    axs[0, 0].set_ylim(60, 140)

    axs[0, 1].plot(t_plot, delta_P); axs[0,1].set_title("(b) ΔP")
    axs[0, 1].grid(True)
    axs[0, 1].set_ylim(-40, 120)

    axs[1, 0].plot(t_plot, Q_mid)
    axs[1,0].set_title("(c) Q_mid (ml/s)")
    axs[1,0].grid(True)
    axs[1, 0].set_ylim(0, 50)

    axs[1, 1].plot(t_plot, delta_r)
    axs[1,1].set_title("(d) Δr (mm)")
    axs[1,1].grid(True)
    axs[1, 1].set_ylim(0, 0.5)

    for ax in axs.flat:
        ax.set_xlabel("t (s)")
        ax.set_xlim(0, t_end)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("real1_explicit.png", dpi=200)
    plt.show()

# -----------------------------
if __name__ == "__main__":
    hist = run_simulation_explicit()
    plot_results(hist)
