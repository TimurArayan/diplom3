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
# NOTE: beta will be made spatially varying below (beta_array)
KR = 8.0 * np.pi * mu / rho

# --- гравитация ---
g = 9.81
theta = np.deg2rad(90.0)  # угол сосуда относительно горизонтали (90° = вертикально вниз)




R1 = 3.38e8
R2 = 1.78e9
C = 1.75e-10
P_out_venous = 0.0

# сетка
Nx = 100
dx = L / (Nx - 1)
x = np.linspace(0, L, Nx)

# цилиндр. система / входной сигнал
circ_system = CirculatorySystem(heart_rate=75)
T_cycle = 60.0 / circ_system.heart_rate

t_end = T_cycle * 3
CFL = 1

MMHG_TO_PA = 133.322

def Pin_benchmark(t):
    return circ_system.arterial_pressure_graph(t) * MMHG_TO_PA

# ------------------ НЕОДНОРОДНОСТЬ: профиль сосуда ------------------
def vessel_geometry_profile(x):
    """
    Пример: плавное сужение на 10% (радиус уменьшается на 10% к концу),
    поэтому площадь уменьшается примерно на (1-0.1)^2 ~ 0.81 фактор.
    Возвращает A0_array и beta_array вдоль x.
    """
    # taper factor: 1.0 at inlet -> 0.9 at outlet
    taper = 1.0 - 0.1 * (x / L)  # линейный спад
    A0_x = A0 * taper**2
    h_x = h * taper  # можно варьировать толщина стенки тоже
    E_x = E
    beta_x = (np.sqrt(np.pi) * h_x * E_x) / (A0_x * (1 - nu**2))
    return A0_x, beta_x

A0_array, beta_array = vessel_geometry_profile(x)

# ------------------ физические функции (модифицированные под массивы) ------------------
def P_of_A(A, idx=None):
    """
    A can be scalar or array.
    If idx is None:
      - if A is array: use beta_array elementwise
      - if A is scalar: use beta_array[0] and A0_array[0] (inlet)
    If idx provided (int or array) use beta_array[idx] and A0_array[idx].
    """
    A = np.asarray(A)
    if idx is None:
        if A.ndim == 0:
            beta_loc = beta_array[0]
            A0_loc = A0_array[0]
            return Pext + beta_loc * (np.sqrt(max(A, 1e-16)) - np.sqrt(A0_loc))
        else:
            # array: use elementwise beta
            sqrtA = np.sqrt(np.maximum(A, 1e-16))
            sqrtA0 = np.sqrt(A0_array)
            return Pext + beta_array * (sqrtA - sqrtA0)
    else:
        # idx can be integer or array
        if np.isscalar(idx):
            beta_loc = beta_array[int(idx)]
            A0_loc = A0_array[int(idx)]
            return Pext + beta_loc * (np.sqrt(np.maximum(A, 1e-16)) - np.sqrt(A0_loc))
        else:
            # idx array-like: elementwise
            idx = np.asarray(idx, dtype=int)
            sqrtA = np.sqrt(np.maximum(A, 1e-16))
            sqrtA0 = np.sqrt(A0_array[idx])
            return Pext + beta_array[idx] * (sqrtA - sqrtA0)

def wave_speed_state(A, Q, idx=None):
    """
    Returns u, c. A,Q can be scalars or arrays.
    idx selects beta location(s).
    """
    A = np.asarray(A)
    Q = np.asarray(Q)
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    if idx is None:
        if A.ndim == 0:
            beta_loc = beta_array[0]
            c = np.sqrt((beta_loc / (2.0 * rho)) * np.sqrt(A_safe))
            return u, c
        else:
            # vectorized: use beta_array elementwise
            c = np.sqrt((beta_array / (2.0 * rho)) * np.sqrt(A_safe))
            return u, c
    else:
        if np.isscalar(idx):
            beta_loc = beta_array[int(idx)]
            c = np.sqrt((beta_loc / (2.0 * rho)) * np.sqrt(A_safe))
            return u, c
        else:
            idx = np.asarray(idx, dtype=int)
            c = np.sqrt((beta_array[idx] / (2.0 * rho)) * np.sqrt(A_safe))
            return u, c

def flux_AQ_state(A, Q, idx=None):
    # returns vector [Q, Q*u + A*P/rho]; supports array or scalar inputs
    u, _ = wave_speed_state(A, Q, idx=idx)
    P = P_of_A(A, idx=idx)
    # ensure shapes broadcast
    F1 = Q
    F2 = Q * u + A * P / rho
    return np.array([F1, F2])

# ------------------ MUSCL / Rusanov helpers (unchanged) ------------------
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

def rusanov_flux_state(UL, UR, idxL=None, idxR=None):
    # UL,UR shape (2,) or (2,N)
    # idxL/idxR optionally supply indices corresponding to UL/UR cells (for wave speed)
    Fl = flux_AQ_state(UL[0], UL[1], idx=idxL)
    Fr = flux_AQ_state(UR[0], UR[1], idx=idxR)
    (u_l, c_l) = wave_speed_state(UL[0], UL[1], idx=idxL)
    (u_r, c_r) = wave_speed_state(UR[0], UR[1], idx=idxR)
    smax = max(abs(u_l - c_l), abs(u_l + c_l), abs(u_r - c_r), abs(u_r + c_r))
    smax = max(smax, 1e-8)
    eps_visc = 1e-6 * dx * smax
    F = 0.5 * (Fl + Fr) - 0.5 * smax * (UR - UL) + eps_visc * (UL - UR)
    F = np.where(np.isfinite(F), F, 0.0)
    return F

# ------------------ граничные условия (адаптированы) ------------------
def inlet_from_pressure_by_characteristic(U_internal_cell, Pin):
    # U_internal_cell is U[:,0] (first interior cell)
    # Use local A0_array[0], beta_array[0] at inlet
    u_int, c_int = wave_speed_state(U_internal_cell[0], U_internal_cell[1], idx=0)
    W2_inside = u_int - 4.0 * c_int
    # analytic inverse for A at inlet using local beta/A0
    beta_in = beta_array[0]
    A0_in = A0_array[0]
    sqrtA0 = np.sqrt(A0_in)
    delta = (Pin - Pext) / beta_in
    sqrtA = sqrtA0 + delta
    A_in = max(sqrtA * sqrtA, 1e-12)
    c_in = np.sqrt((beta_in / (2.0 * rho)) * np.sqrt(A_in))
    u_in = W2_inside + 4.0 * c_in
    Q_in = A_in * u_in
    return np.array([A_in, Q_in])

def outlet_windkessel_BC(U_internal_cell, Pc_new, A_guess):
    # use local beta/A0 at outlet index Nx-1
    u_int, c_int = wave_speed_state(U_internal_cell[0], U_internal_cell[1], idx=Nx-1)
    W1_from_inside = u_int + 4.0 * c_int

    def eq(A_arr):
        A = A_arr[0]
        _, c = wave_speed_state(A, 0.0, idx=Nx-1)
        u = W1_from_inside - 4.0 * c
        Q = u * A
        P = P_of_A(A, idx=Nx-1)
        return P - Pc_new - R1 * Q

    try:
        sol, infodict, ier, mesg = fsolve(eq, [A_guess], full_output=True, xtol=1e-12, maxfev=1000)
        if ier == 1 and sol[0] > 0:
            A_new = sol[0]
            _, c_new = wave_speed_state(A_new, 0.0, idx=Nx-1)
            u_new = W1_from_inside - 4.0 * c_new
            return np.array([A_new, u_new * A_new])
        else:
            return U_internal_cell
    except Exception:
        return U_internal_cell

# ------------------ правая часть и интегратор RK3 (с учётом индексов) ------------------
def rhs(U, Qin, Pc, dx):
    Nx_local = U.shape[1]
    U_ext = np.zeros((2, Nx_local + 2))
    U_ext[:, 1:-1] = U
    U_ext[:, 0] = Qin
    # caller should set right ghost at U_ext[:,-1] prior to calling rhs if needed
    UL_ext, UR_ext = muscl_reconstruct(U_ext)
    Fif = np.zeros((2, Nx_local + 1))
    # fluxes across interfaces i=0..Nx
    for i in range(Nx_local + 1):
        # left cell index for interface i is i-1 in original domain, right is i
        idxL = max(i - 1, 0)
        idxR = min(i, Nx_local - 1)
        Fif[:, i] = rusanov_flux_state(UL_ext[:, i], UR_ext[:, i], idxL, idxR)
    r = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    u_nodes = U[1, :] / np.maximum(U[0, :], 1e-16)
    r[1, :] += -KR * u_nodes + U[0, :] * g * np.sin(theta)
    r = np.where(np.isfinite(r), r, 0.0)
    return r

def step_RK3(U, Qin_ghost, ghostR, Pc, dx, dt):
    # Stage 1
    U_ext = np.zeros((2, Nx + 2)); U_ext[:, 1:-1] = U; U_ext[:, 0] = Qin_ghost; U_ext[:, -1] = ghostR
    UL_ext, UR_ext = muscl_reconstruct(U_ext)
    Fif = np.zeros((2, Nx + 1))
    for i in range(Nx + 1):
        idxL = max(i - 1, 0)
        idxR = min(i, Nx - 1)
        Fif[:, i] = rusanov_flux_state(UL_ext[:, i], UR_ext[:, i], idxL, idxR)
    r1 = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    r1[1, :] += -KR * (U[1, :] / np.maximum(U[0, :], 1e-16)) + U[0, :] * g * np.sin(theta)
    U1 = U + dt * r1

    # Stage 2
    U_ext = np.zeros((2, Nx + 2)); U_ext[:, 1:-1] = U1; U_ext[:, 0] = Qin_ghost; U_ext[:, -1] = ghostR
    UL_ext, UR_ext = muscl_reconstruct(U_ext)
    for i in range(Nx + 1):
        idxL = max(i - 1, 0)
        idxR = min(i, Nx - 1)
        Fif[:, i] = rusanov_flux_state(UL_ext[:, i], UR_ext[:, i], idxL, idxR)
    r2 = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    r2[1, :] += -KR * (U1[1, :] / np.maximum(U1[0, :], 1e-16)) + U1[0, :] * g * np.sin(theta)
    U2 = 0.75 * U + 0.25 * (U1 + dt * r2)

    # Stage 3
    U_ext = np.zeros((2, Nx + 2)); U_ext[:, 1:-1] = U2; U_ext[:, 0] = Qin_ghost; U_ext[:, -1] = ghostR
    UL_ext, UR_ext = muscl_reconstruct(U_ext)
    for i in range(Nx + 1):
        idxL = max(i - 1, 0)
        idxR = min(i, Nx - 1)
        Fif[:, i] = rusanov_flux_state(UL_ext[:, i], UR_ext[:, i], idxL, idxR)
    r3 = -(Fif[:, 1:] - Fif[:, :-1]) / dx
    r3[1, :] += -KR * (U2[1, :] / np.maximum(U2[0, :], 1e-16)) + U2[0, :] * g * np.sin(theta)

    U_new = (1.0 / 3.0) * U + (2.0 / 3.0) * (U2 + dt * r3)
    U_new[0, :] = np.maximum(U_new[0, :], 1e-12)
    U_new = np.where(np.isfinite(U_new), U_new, np.array([[A0_array[0]],[0.0]]))
    return U_new

# ------------------ основной цикл (с Pin как в MoC) ------------------
def run_muscl_pressure_inlet():
    # начальное условие: согласуем A по A0_array (spatially varying)
    U = np.zeros((2, Nx))
    U[0, :] = A0_array.copy()   # initialize area to local A0
    U[1, :] = 0.0

    Pc = P_out_venous
    history = {'t': [], 'U': []}
    t = 0.0
    t_start = time.time()
    it = 0

    print("Starting MUSCL simulation with pressure inlet and spatial heterogeneity...")

    while t < t_end:
        # compute max wave speed for CFL using local beta
        smax = 0.0
        # vectorized call
        u_nodes, c_nodes = wave_speed_state(U[0, :], U[1, :])
        smax = np.max(np.abs(u_nodes) + c_nodes)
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
    PA_TO_MMHG = 1 / 133.322
    M3S_TO_MLS = 1e6
    M_TO_MM = 1000

    times = np.array(history['t'])
    sort_idx = np.argsort(times)
    t_plot = times[sort_idx]
    U_frames = np.array(history['U'])[sort_idx]  # (nt,2,Nx)

    # Using elementwise P_of_A with index map:
    P_in = np.array([P_of_A(U_frames[i,0,0], idx=0) for i in range(U_frames.shape[0])]) * PA_TO_MMHG
    P_mid = np.array([P_of_A(U_frames[i,0,Nx//2], idx=Nx//2) for i in range(U_frames.shape[0])]) * PA_TO_MMHG
    P_out = np.array([P_of_A(U_frames[i,0,-1], idx=Nx-1) for i in range(U_frames.shape[0])]) * PA_TO_MMHG

    delta_P = P_in - P_out
    Q_mid = U_frames[:, 1, Nx // 2] * M3S_TO_MLS

    r_mid_m = np.sqrt(U_frames[:, 0, Nx // 2] / pi)
    r_min_m = np.min(r_mid_m)
    delta_r = (r_mid_m - r_min_m) * M_TO_MM

    fig, axs = plt.subplots(2, 2, figsize=(13, 11.8))

    axs[0, 0].plot(t_plot, P_in, color='red', label='in')
    axs[0, 0].plot(t_plot, P_mid, color='green', label='mid')
    axs[0, 0].plot(t_plot, P_out, color='blue', label='out')
    axs[0, 0].set_title("(a) Pressure (mmHg)")
    axs[0, 0].legend(); axs[0,0].grid(True)

    axs[0, 1].plot(t_plot, delta_P); axs[0,1].set_title("(b) ΔP"); axs[0,1].grid(True)
    axs[1, 0].plot(t_plot, Q_mid); axs[1,0].set_title("(c) Q_mid (ml/s)"); axs[1,0].grid(True)
    axs[1, 1].plot(t_plot, delta_r); axs[1,1].set_title("(d) Δr (mm)"); axs[1,1].grid(True)

    for ax in axs.flat:
        ax.set_xlabel("t (s)")
        ax.set_xlim(0, t_end)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("real3_muscl.png", dpi=200)
    plt.show()

# ------------------ запуск ------------------
if __name__ == "__main__":
    hist = run_muscl_pressure_inlet()
    plot_results(hist)
    print("Done.")
