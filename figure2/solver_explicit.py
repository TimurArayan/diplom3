import numpy as np
from math import pi, sqrt
from scipy.optimize import fsolve


# --- ИСПРАВЛЕННОЕ P_of_A (как в MoC) ---
def P_of_A(A, beta, A0, Pext=0.0):
    A_safe = np.maximum(A, 1e-16)
    return Pext + beta * (np.sqrt(A_safe) - np.sqrt(A0))

def flux_AQ_state(A, Q, beta, rho, Pext, A0):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    P = P_of_A(A_safe, beta, A0, Pext)
    F0 = Q
    F1 = Q * u + A_safe * P / rho
    return np.array([F0, F1])

def wave_speed_state(A, Q, beta, rho):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    # --- c здесь также должно использовать P_of_A для производной dP/dA ---
    # c = sqrt( (dp/dA) * A / rho )
    # dP/dA для Pext + beta * (sqrt(A) - sqrt(A0)) равно beta / (2 * sqrt(A))
    # поэтому c = sqrt( (beta / (2 * sqrt(A))) * A / rho ) = sqrt( beta * sqrt(A) / (2 * rho) )
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return u, c


# --- УПРОЩЕННЫЕ ГРАНИЧНЫЕ УСЛОВИЯ для Central Difference ---
# (inlet_characteristic_BC удален, чтобы избежать конфликтов и упростить)
# Это будет простой Дирихле на входе и экстраполяция на выходе.
# Граничные условия будут реализованы прямо в rhs_central через Uext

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



