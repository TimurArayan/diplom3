# figure2_central.py
import numpy as np
import matplotlib.pyplot as plt
from math import pi, sqrt
import os, time
from scipy.optimize import curve_fit # Для диагностики му_eff
# from solver_explicit import P_of_A, step_RK3, wave_speed_state # <--- импортируем все из нашего solver_explicit.py
import solver_explicit as se # Импортируем как модуль для ясности


# ==========================================================
# 1. Параметры как в статье (Boileau et al., 2015, Table II)
# ==========================================================
L = 10.0
A0 = pi * 1e-4          # π cm^2  -> 3.14159e-4 m^2
rho = 1050.0
h = 1.5e-3              # 1.5 mm -> 0.0015 m
E = 4.0e5               # 400 kPa -> 4.0 * 10^5 Pa
nu = 0.5
Pext = 0.0

beta = (sqrt(pi) * E * h) / ((1 - nu**2) * A0)
c0_calculated = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A0)) # Расчет c0 для контроля
print("==== Параметры среды (согласно Table II) ====")
print(f"A0 = {A0:.6e} m^2")
print(f"h = {h:.6e} m")
print(f"E = {E:.6e} Pa")
print(f"beta = {beta:.6e}")
print(f"c0_calculated = {c0_calculated:.3f} m/s (из Table II: ~6.17 м/с)")
print("==========================\n")

Nx = 3200 #Используем Nx=800 как в вашем коде для разностной схемы
dx = L / (Nx) # dx для Nx ячеек (0..Nx-1), центры на (i+0.5)*dx
x = (np.arange(Nx) + 0.5) * dx # Координаты центров ячеек
CFL = 1 # Уменьшаем CFL для разностной схемы, т.к. она может быть менее стабильной
t_end = 1.6
profile_times = np.arange(0.1, 1.6, 0.2)


def Qin_gaussian_pulse(t):
    t0, tau, peak_flow = 0.05, 0.015, 1e-6
    return peak_flow * np.exp(-((t - t0) / tau)**2)


def run_simulation(is_viscous, apply_filter_flag=False):
    mu_val = 4.0e-3 if is_viscous else 0.0
    KR = 8.0 * pi * mu_val / rho # KR для использования в rhs_central
    
    U = np.zeros((2, Nx))
    U[0, :] = A0 # Начальные условия
    t = 0.0
    profiles = {}
    save_idx = 0
    start = time.time()

    while t < t_end:
        # Сохранение профилей
        if save_idx < len(profile_times) and t >= profile_times[save_idx]:
            profiles[f"{profile_times[save_idx]:.1f}s"] = U.copy()
            save_idx += 1

        u_arr, c_arr = se.wave_speed_state(U[0, :], U[1, :], beta, rho)
        smax = np.max(np.abs(u_arr) + c_arr)
        dt = CFL * dx / smax if smax > 1e-14 else 1e-6 # Защита от деления на ноль, если smax очень мал
        if t + dt > t_end:
            dt = t_end - t

        Qin_val = Qin_gaussian_pulse(t + dt) # Qin на следующий шаг
        # Вызываем step_RK3 из solver_explicit
        U = se.step_RK3(U, Qin_val, dt, beta, rho, Pext, A0, KR, dx, apply_filter=apply_filter_flag)
        t += dt

        print(f"Time: {t:.4f}, dt: {dt:.4e}") # Отладочный вывод
    
    # Убедимся, что последний профиль тоже сохранен
    if save_idx < len(profile_times) and t >= profile_times[save_idx]:
        profiles[f"{profile_times[save_idx]:.1f}s"] = U.copy()
        
    print(f"Simulation done ({'viscous' if is_viscous else 'inviscid'}), time={time.time()-start:.2f}s")
    return profiles


# ==========================================================
# 5. Подготовка и печать данных (в физических единицах)
# ==========================================================
def D_of_A(A):
    return 2 * np.sqrt(A / np.pi)

# Словарь для хранения всех величин для каждого профиля
data_invisc, data_visc = {}, {}

# Запускаем симуляции
print("\n=== Запуск невязкой симуляции (Central Difference) ===")
profiles_invisc_raw = run_simulation(is_viscous=False, apply_filter_flag=False) # Невязкий, без фильтра
print("\n=== Запуск вязкой симуляции (Central Difference, mu=4e-3) ===")
profiles_visc_raw = run_simulation(is_viscous=True, apply_filter_flag=False) # Вязкий, без фильтра

# Обработка результатов для графиков и диагностики
for t_str, U_snapshot in profiles_invisc_raw.items():
    A_val = U_snapshot[0, :]
    Q_val = U_snapshot[1, :]
    P_val = se.P_of_A(A_val, beta, A0, Pext)
    D_val = D_of_A(A_val)
    u_val = Q_val / np.maximum(A_val, 1e-16)
    c_val = np.sqrt((beta / (2.0 * rho)) * np.sqrt(np.maximum(A_val, 1e-16)))
    # W1, W2 не нужны для разностной схемы, но можно их рассчитать для общего представления
    data_invisc[t_str] = {'A': A_val, 'Q': Q_val, 'P': P_val, 'D': D_val, 'u': u_val, 'c': c_val}

for t_str, U_snapshot in profiles_visc_raw.items():
    A_val = U_snapshot[0, :]
    Q_val = U_snapshot[1, :]
    P_val = se.P_of_A(A_val, beta, A0, Pext)
    D_val = D_of_A(A_val)
    u_val = Q_val / np.maximum(A_val, 1e-16)
    c_val = np.sqrt((beta / (2.0 * rho)) * np.sqrt(np.maximum(A_val, 1e-16)))
    data_visc[t_str] = {'A': A_val, 'Q': Q_val, 'P': P_val, 'D': D_val, 'u': u_val, 'c': c_val}




# ==========================================================
# только нормализованное давление (1 ось)
# ==========================================================
fig, ax = plt.subplots(figsize=(12, 6))

config = {'title': 'Нормализованное давление', 
          'ylabel': r'$P/P_{\mathrm{peak}}$', 
          'key': 'P', 
          'normalize': 'peak'}

for i, t_val in enumerate(profile_times):
    t_str = f"{t_val:.1f}s"
    color = f"C{i}"

    # --- Нормализация по общему максимуму для обоих случаев ---
    max_common = max(
        np.max(np.abs(data_invisc[t_str][config["key"]])),
        np.max(np.abs(data_visc[t_str][config["key"]]))
    )
    max_common = max(max_common, 1e-12)

    P_invisc_norm = data_invisc[t_str]['P'] / max_common
    P_visc_norm   = data_visc[t_str]['P'] / max_common

    # --- Построение ---
    ax.plot(x, P_invisc_norm, "--", color=color, linewidth=2, label=f'Невязкий {t_str}')
    ax.plot(x, P_visc_norm, "-",  color=color, linewidth=2, label=f'Вязкий {t_str}')

    # --- Подписи над максимумами ---
    idx_max = np.argmax(P_visc_norm)
    ax.text(x[idx_max], P_visc_norm[idx_max] * 1.05, t_str, fontsize=9, ha="center", color=color)

# --- Оформление ---
ax.set_xlabel("x (м)", fontsize=12)
ax.set_ylabel(config['ylabel'], fontsize=12)
ax.set_title(config['title'], fontsize=14)
ax.grid(True)
ax.set_xlim(0, L)


# --- Легенда и сохранение ---
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=6, fontsize=10)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.suptitle("Нормализованное давление вдоль сосуда (невязкий vs вязкий)", fontsize=16)
plt.savefig("figure_normalized_pressure.png", dpi=200)
plt.show()

