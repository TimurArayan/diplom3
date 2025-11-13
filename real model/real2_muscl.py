# muscl_pressure_inlet.py
import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import time
from scipy.optimize import fsolve
from circulatory_system import CirculatorySystem

# ------------------ физика / параметры ------------------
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
# гравитация
g = 9.81        # м/с²
theta = np.pi/3     # угол наклона сосуда [рад]; 0 — горизонтально




R1 = 3.38e8
R2 = 1.78e9
C = 1.75e-10
P_out_venous = 0.0

# сетка
Nx = 100
dx = L / (Nx - 1)
x = np.linspace(0, L, Nx)

# циркуляция / входной сигнал
circ_system = CirculatorySystem(heart_rate=75)
T_cycle = 60.0 / circ_system.heart_rate

t_end = T_cycle * 3
CFL = 1

MMHG_TO_PA = 133.322

def Pin_benchmark(t):
    return circ_system.arterial_pressure_graph(t) * MMHG_TO_PA

# ------------------ физические функции ------------------
def P_of_A(A):
    return Pext + beta * (np.sqrt(np.maximum(A, 1e-16)) - np.sqrt(A0))

def wave_speed_state(A, Q):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return u, c

def flux_AQ_state(A, Q):
    # returns vector [Q, Q*u + A*P/rho]
    u, _ = wave_speed_state(A, Q)
    P = P_of_A(A)
    return np.array([Q, Q * u + A * P / rho])

# ------------------ MUSCL / Rusanov helpers ------------------
def minmod_vec(a, b):
    s = np.sign(a) + np.sign(b)
    res = np.where(s == 2, np.minimum(a, b), 0.0)
    res = np.where(s == -2, np.maximum(a, b), res)
    return res

def muscl_reconstruct(U_ext):
    # U_ext shape (2, nx_ext)
    nvar, nx_ext = U_ext.shape
    UL = np.zeros((nvar, nx_ext - 1))
    UR = np.zeros((nvar, nx_ext - 1))
    sigma = np.zeros_like(U_ext)
    sigma[:, 1:-1] = minmod_vec(U_ext[:, 1:-1] - U_ext[:, 0:-2], U_ext[:, 2:] - U_ext[:, 1:-1])
    UL[:, :] = U_ext[:, :-1] + 0.5 * sigma[:, :-1]
    UR[:, :] = U_ext[:, 1:] - 0.5 * sigma[:, 1:]
    return UL, UR

def rusanov_flux_state(UL, UR):
    # UL,UR shape (2,)
    Fl = flux_AQ_state(UL[0], UL[1])
    Fr = flux_AQ_state(UR[0], UR[1])
    (u_l, c_l) = wave_speed_state(UL[0], UL[1])
    (u_r, c_r) = wave_speed_state(UR[0], UR[1])
    smax = max(abs(u_l - c_l), abs(u_l + c_l), abs(u_r - c_r), abs(u_r + c_r))
    # cap smax to avoid extreme dt
    smax = max(smax, 1e-8)
    # small artificial viscosity scaling (optional)
    eps_visc = 1e-6 * dx * smax
    F = 0.5 * (Fl + Fr) - 0.5 * smax * (UR - UL) + eps_visc * (UL - UR)
    # sanitize
    F = np.where(np.isfinite(F), F, 0.0)
    return F

# ------------------ граничные условия ------------------
# вход: задать по измеренному Pin(t) как в MoC:
def inlet_from_pressure_by_characteristic(U_internal_cell, Pin):
    # U_internal_cell is U[:,0] (first interior cell)
    u_int, c_int = wave_speed_state(U_internal_cell[0], U_internal_cell[1])
    W2_inside = u_int - 4.0 * c_int
    # аналитическое решение для A из P_of_A(A) = Pin:
    sqrtA0 = np.sqrt(A0)
    delta = (Pin - Pext) / beta
    sqrtA = sqrtA0 + delta
    A_in = max(sqrtA * sqrtA, 1e-12)
    # compute c for A_in
    c_in = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_in))
    u_in = W2_inside + 4.0 * c_in
    Q_in = A_in * u_in
    return np.array([A_in, Q_in])

def outlet_windkessel_BC(U_internal_cell, Pc_new, A_guess):
    # as in your MUSCL code: solve P(A) - Pc_new - R1*Q = 0 with Q = u(A)*A where u from W1 characteristic
    u_int, c_int = wave_speed_state(U_internal_cell[0], U_internal_cell[1])
    W1_from_inside = u_int + 4.0 * c_int

    def eq(A_arr):
        A = A_arr[0]
        _, c = wave_speed_state(A, 0.0)
        u = W1_from_inside - 4.0 * c
        Q = u * A
        P = P_of_A(A)
        return P - Pc_new - R1 * Q

    try:
        sol, infodict, ier, mesg = fsolve(eq, [A_guess], full_output=True, xtol=1e-12, maxfev=1000)
        if ier == 1 and sol[0] > 0:
            A_new = sol[0]
            _, c_new = wave_speed_state(A_new, 0.0)
            u_new = W1_from_inside - 4.0 * c_new
            return np.array([A_new, u_new * A_new])
        else:
            # fallback: return interior
            return U_internal_cell
    except Exception:
        return U_internal_cell

# ------------------ правая часть и интегратор RK3 ------------------
def rhs(U, Qin, Pc, dx):
    # U shape (2, Nx)
    Nx = U.shape[1]
    U_ext = np.zeros((2, Nx + 2))
    U_ext[:, 1:-1] = U
    # left ghost from Pin-based inlet: Qin not used (we compute Qin inside), but kept for compatibility
    # Actually caller passes Qin computed from inlet_from_pressure_by_characteristic
    U_ext[:, 0] = Qin  # Qin is a 2-vector [A_in, Q_in] returned earlier (we put it into ghost slot)
    # right ghost from outlet (ghostR passed externally in main loop)
    # Here we expect Pc used only to compute ghostR externally; rhs() will be supplied with ghostR as rightmost cell:
    # We'll fill right ghost later in main loop by setting U_ext[:, -1] before calling rhs.
    # But to keep this function generic, require caller to set U_ext[:, -1] beforehand.
    # Reconstruct and flux:
    UL_ext, UR_ext = muscl_reconstruct(U_ext)
    Fif = np.zeros((2, Nx + 1))
    for i in range(Nx + 1):
        Fif[:, i] = rusanov_flux_state(UL_ext[:, i], UR_ext[:, i])
    r = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    # friction term: add -KR * u to momentum residual
    u_nodes = U[1, :] / np.maximum(U[0, :], 1e-16)
    r[1, :] += -KR * u_nodes
    r[1, :] +=  g * np.sin(theta) * U[0, :]
    # sanitize
    r = np.where(np.isfinite(r), r, 0.0)
    return r

def step_RK3(U, Qin_ghost, ghostR, Pc, dx, dt):
    # Stage 1
    U_ext = np.zeros((2, Nx + 2)); U_ext[:, 1:-1] = U; U_ext[:, 0] = Qin_ghost; U_ext[:, -1] = ghostR
    UL_ext, UR_ext = muscl_reconstruct(U_ext)
    Fif = np.zeros((2, Nx + 1))
    for i in range(Nx + 1):
        Fif[:, i] = rusanov_flux_state(UL_ext[:, i], UR_ext[:, i])
    r1 = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    r1[1, :] += -KR * (U[1, :] / np.maximum(U[0, :], 1e-16))
    r1[1, :] -= g * np.sin(theta) * U[0, :] # <-- ИЗМЕНЕНИЕ 1
    U1 = U + dt * r1

    # Stage 2
    U_ext = np.zeros((2, Nx + 2)); U_ext[:, 1:-1] = U1; U_ext[:, 0] = Qin_ghost; U_ext[:, -1] = ghostR
    UL_ext, UR_ext = muscl_reconstruct(U_ext)
    for i in range(Nx + 1):
        Fif[:, i] = rusanov_flux_state(UL_ext[:, i], UR_ext[:, i])
    r2 = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    r2[1, :] += -KR * (U1[1, :] / np.maximum(U1[0, :], 1e-16))
    r2[1, :] -= g * np.sin(theta) * U1[0, :] # <-- ИЗМЕНЕНИЕ 2
    U2 = 0.75 * U + 0.25 * (U1 + dt * r2)

    # Stage 3
    U_ext = np.zeros((2, Nx + 2)); U_ext[:, 1:-1] = U2; U_ext[:, 0] = Qin_ghost; U_ext[:, -1] = ghostR
    UL_ext, UR_ext = muscl_reconstruct(U_ext)
    for i in range(Nx + 1):
        Fif[:, i] = rusanov_flux_state(UL_ext[:, i], UR_ext[:, i])
    r3 = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    r3[1, :] += -KR * (U2[1, :] / np.maximum(U2[0, :], 1e-16))
    r3[1, :] -= g * np.sin(theta) * U2[0, :] # <-- ИЗМЕНЕНИЕ 3

    U_new = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * r3)
    # sanitize A
    U_new[0, :] = np.maximum(U_new[0, :], 1e-12)
    U_new = np.where(np.isfinite(U_new), U_new, np.array([[A0],[0.0]]))
    return U_new


# ------------------ основной цикл (с Pin как в MoC) ------------------
def run_muscl_pressure_inlet():
    # начальное условие
    U = np.zeros((2, Nx))
    U[0, :] = A0
    U[1, :] = 0.0

    Pc = P_out_venous
    history = {'t': [], 'U': []}
    t = 0.0
    t_start = time.time()
    it = 0

    print("Starting MUSCL simulation with pressure inlet...")

    while t < t_end:
        # compute max wave speed for CFL
        smax = 0.0
        for k in range(Nx):
            s, c = wave_speed_state(U[0, k], U[1, k])
            smax = max(smax, abs(s) + c)
        smax = max(smax, 1e-8)
        dt = CFL * dx / smax
        if t + dt > t_end:
            dt = t_end - t

        # left ghost by observed Pin(t)
        Pin = Pin_benchmark(t)
        ghostL = inlet_from_pressure_by_characteristic(U[:, 0], Pin)  # returns [A_in, Q_in]

        # right ghost via Windkessel: update Pc using last Q
        QL = U[1, -1]
        Pc_new = Pc + (dt / C) * (QL - (Pc - P_out_venous) / R2)
        ghostR = outlet_windkessel_BC(U[:, -1], Pc_new, U[0, -1])  # uses fsolve
        # set ghostR momentum to interior Q if solver returns 0
        if ghostR is None:
            ghostR = U[:, -1]

        # perform one RK3 step with ghost states
        U_next = step_RK3(U, ghostL, ghostR, Pc, dx, dt)

        # update
        U = U_next
        Pc = Pc_new
        t += dt
        it += 1

        history['t'].append(t)
        history['U'].append(U.copy())

        if it % 200 == 0:
            minA = float(np.min(U[0, :]))
            maxA = float(np.max(U[0, :]))
            maxQ = float(np.max(np.abs(U[1, :])))
            print(f"it={it}, t={t:.6f}, dt={dt:.3e}, smax={smax:.3f}, minA={minA:.3e}, maxA={maxA:.6e}, max|Q|={maxQ:.6e}")

    print(f"MUSCL simulation finished in {time.time() - t_start:.2f}s, steps={it}")
    return history

# ------------------ графики (как в MoC) ------------------
def plot_results(history):
    # Константы для преобразования единиц
    PA_TO_MMHG = 1 / 133.322  # Па -> мм рт.ст.
    M3S_TO_MLS = 1e6          # м³/с -> мл/с
    M_TO_MM = 1000            # метры -> миллиметры
    M_TO_MICROM = 1e6         # метры -> микрометры

    times = np.array(history['t'])
    # Удаляем маску, чтобы использовать все временные шаги
    # mask = times >= (t_end - T_cycle) # <-- Эта строка будет удалена или закомментирована
    t_plot = times # Используем все времена
    sort_idx = np.argsort(t_plot)
    t_plot = t_plot[sort_idx]
    U_frames = np.array(history['U'])[sort_idx] # Используем все фреймы

    # Преобразование давлений в мм рт.ст.
    P_mid = P_of_A(U_frames[:, 0, Nx // 2]) * PA_TO_MMHG
    P_in = P_of_A(U_frames[:, 0, 0]) * PA_TO_MMHG
    P_out = P_of_A(U_frames[:, 0, -1]) * PA_TO_MMHG
    delta_P = (P_in - P_out)
    
    # Преобразование расхода в мл/с
    Q_mid = U_frames[:, 1, Nx // 2] * M3S_TO_MLS
    
    # Преобразование радиусов в миллиметры
    r_mid_m = np.sqrt(U_frames[:, 0, Nx // 2] / pi)
    r_min_m = np.min(r_mid_m)
    delta_r = (r_mid_m - r_min_m) * M_TO_MM

    fig, axs = plt.subplots(2, 2, figsize=(13, 11.8))
    fig.suptitle("MUSCL", fontsize=16)

    # График (a) - давление на входе в мм рт.ст.
    axs[0, 0].plot(t_plot, P_in, color='red', label='in')
    axs[0, 0].plot(t_plot, P_mid, color='green', label='mid')
    axs[0, 0].plot(t_plot, P_out, color='blue', label='out')
    axs[0, 0].set_title("(a) Inlet Pressure")
    axs[0, 0].set_ylabel("P (мм рт.ст.)")
    axs[0, 0].set_ylim(60, 140)
    axs[0, 0].legend()
    axs[0, 0].grid(True)
    axs[0, 0].set_ylim(60, 140)

    # График (b) - разность давлений в мм рт.ст.
    axs[0, 1].plot(t_plot, delta_P)
    axs[0, 1].set_title("(b) Pressure Difference (Inlet - Outlet)")
    axs[0, 1].set_ylabel("ΔP (мм рт.ст.)")
    axs[0, 1].grid(True)
    axs[0, 1].set_ylim(-40, 120)

    # График (c) - расход в средней точке в мл/с
    axs[1, 0].plot(t_plot, Q_mid)
    axs[1, 0].set_title("(c) Flow at Midpoint")
    axs[1, 0].set_ylabel("Q (мл/с)")
    axs[1, 0].grid(True)
    axs[1, 0].set_ylim(0, 50)

    # График (d) - изменение радиуса в миллиметрах
    axs[1, 1].plot(t_plot, delta_r)
    axs[1, 1].set_title("(d) Radius Change at Midpoint")
    axs[1, 1].set_ylabel("Δr (мм)")
    axs[1, 1].grid(True)
    axs[1, 1].set_ylim(0, 0.5)

    for ax in axs.flat:
        ax.set_xlabel("t (с)")
        ax.set_xlim(0, t_end)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("real2_muscl.png")
    plt.show()

# ------------------ запуск ------------------
if __name__ == "__main__":
    hist = run_muscl_pressure_inlet()
    plot_results(hist)
    print("Done.")
