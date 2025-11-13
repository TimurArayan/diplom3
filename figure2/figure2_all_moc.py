import numpy as np
import matplotlib.pyplot as plt
from math import sqrt, pi
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit # Импорт для curve_fit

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

Nx = 3200
dx = L / (Nx - 1)
x = np.linspace(0, L, Nx)
CFL = 1.0 # CFL оставлен 1.0
t_end = 1.6
profile_times = np.arange(0.1, 1.6, 0.2)

# ==========================================================
# 2. Входной импульс (согласно описанию Figure 2)
# ==========================================================
def Qin_gaussian_pulse(t):
    t0_pulse, tau_pulse, peak_flow_pulse = 0.05, 0.015, 1e-6
    return peak_flow_pulse * np.exp(-((t - t0_pulse) / tau_pulse)**2)

# ==========================================================
# 3. Вспомогательные функции для MoC (без изменений)
# ==========================================================
def P_of_A(A, beta, A0, Pext):
    A_safe = np.maximum(A, 1e-16)
    return Pext + beta * (np.sqrt(A) - np.sqrt(A0))



def U_to_W(A, Q, beta, rho):
    A_safe = np.maximum(A, 1e-16)
    u = Q / A_safe
    c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(A_safe))
    return u + 4.0 * c, u - 4.0 * c

def W_to_U(W1, W2, beta, rho):
    u = (W1 + W2) / 2.0
    c = (W1 - W2) / 8.0
    c_safe = np.maximum(c, 1e-10)
    A = ((2.0 * rho * c_safe**2) / beta)**2
    Q = A * u
    return A, Q

def step_moc(U_old, x, dt, beta, rho, mu, Qin_func, Pext=0.0):
    Nx = len(x)
    A_old = U_old[0, :]
    Q_old = U_old[1, :]

    u_old = Q_old / np.maximum(A_old, 1e-16)
    c_old = np.sqrt((beta / (2.0 * rho)) * np.sqrt(np.maximum(A_old, 1e-16)))

    W1_old, W2_old = U_to_W(A_old, Q_old, beta, rho)

    x_departure1 = x - (u_old + c_old) * dt
    x_departure2 = x - (u_old - c_old) * dt

    interp1 = PchipInterpolator(x, W1_old, extrapolate=True)
    interp2 = PchipInterpolator(x, W2_old, extrapolate=True)
    W1_extrapolated = interp1(x_departure1)
    W2_extrapolated = interp2(x_departure2)
    
    W1_new = W1_extrapolated.copy()
    W2_new = W2_extrapolated.copy()

    # --- Граничные условия ---
    Qin_at_boundary = Qin_func()
    u_inlet_approx = Qin_at_boundary / np.maximum(A_old[0], 1e-16)
    c_inlet_approx = np.sqrt((beta / (2.0 * rho)) * np.sqrt(np.maximum(A_old[0], 1e-16)))
    W1_new[0] = u_inlet_approx + 4.0 * c_inlet_approx

    W2_new[-1] = interp2(L - dx)              
    
    # Преобразуем W1_new, W2_new обратно в A_new, Q_new
    A_new, Q_new = W_to_U(W1_new, W2_new, beta, rho)

    # --- Вязкое затухание (экспоненциальный множитель) ---
    if mu > 1e-10:
        KR = 8.0 * pi * mu / rho
        Q_new *= np.exp(-dt * KR / np.maximum(A_new, 1e-16))

    return np.vstack([A_new, Q_new])

def run_moc_pulse_main(mu_val_local):
    U = np.zeros((2, Nx))
    U[0, :] = A0
    profiles = {}
    t = 0.0
    i_save = 0

    while t < t_end:
        u = U[1, :] / np.maximum(U[0, :], 1e-16)
        c = np.sqrt((beta / (2.0 * rho)) * np.sqrt(np.maximum(U[0, :], 1e-16)))
        smax = np.max(np.abs(u) + c)
        dt = CFL * dx / smax
        if t + dt > t_end:
            dt = t_end - t

        U = step_moc(
            U,
            x,
            dt,
            beta,
            rho,
            mu_val_local, 
            lambda t_curr=t: Qin_gaussian_pulse(t_curr + dt),
            Pext
        )

        t += dt

        if i_save < len(profile_times) and t >= profile_times[i_save]:
            profiles[f"{profile_times[i_save]:.1f}s"] = U.copy()
            i_save += 1

    return profiles


# ==========================================================
# 4. Запуск невязкого и вязкого случаев
# ==========================================================
profiles_invisc = run_moc_pulse_main(mu_val_local=0.0)
mu_val_for_viscous_run = 4.3e-3 # Установлено по вашему запросу
profiles_visc = run_moc_pulse_main(mu_val_local=mu_val_for_viscous_run)

def D_of_A(A):
    return 2 * np.sqrt(A / np.pi)



# Подготовим данные
data_invisc, data_visc = {}, {}

for t_str, U_snapshot in profiles_invisc.items():
    A_val = U_snapshot[0, :]
    Q_val = U_snapshot[1, :]
    P_val = P_of_A(A_val, beta, A0, Pext)
    D_val = D_of_A(A_val)
    data_invisc[t_str] = {'A': A_val, 'Q': Q_val, 'P': P_val, 'D': D_val}

for t_str, U_snapshot in profiles_visc.items():
    A_val = U_snapshot[0, :]
    Q_val = U_snapshot[1, :]
    P_val = P_of_A(A_val, beta, A0, Pext)
    D_val = D_of_A(A_val)
    data_visc[t_str] = {'A': A_val, 'Q': Q_val, 'P': P_val, 'D': D_val}




#$#########
# ==========================================================
# Мульти-график: добавляем (1) нормализованное давление, (2) 4 стандартных графика
# ==========================================================

fig, axs = plt.subplots(2, 3, figsize=(19.2, 10.8)) 
axs = axs.flatten()

# --- Конфигурации для 5 графиков ---
plot_configs = [
    {'title': 'Нормализованное давление', 'ylabel': r'$P/P_{\mathrm{peak}}$', 'key': 'P', 'normalize': 'peak'},
    {'title': 'Абсолютное давление', 'ylabel': r'$P$ (Па)', 'key': 'P'},
    {'title': 'Объемный расход', 'ylabel': r'$Q$ (м$^3$/с)', 'key': 'Q'},
    {'title': 'Площадь сечения', 'ylabel': r'$A$ (м$^2$)', 'key': 'A'},
    {'title': 'Диаметр', 'ylabel': r'$D$ (м)', 'key': 'D'},
]

for ax, config in zip(axs, plot_configs):
    all_values = []

    for i, t_val in enumerate(profile_times):
        t_str = f"{t_val:.1f}s"
        color = f"C{i}"

        # --- Нормализация ---
        if config.get("normalize") == "peak":
            max_common = max(
                np.max(np.abs(data_invisc[t_str][config["key"]])),
                np.max(np.abs(data_visc[t_str][config["key"]]))
            )
            max_common = max(max_common, 1e-12)
            val_invisc = data_invisc[t_str][config['key']] / max_common
            val_visc   = data_visc[t_str][config['key']] / max_common
        else:
            val_invisc = data_invisc[t_str][config['key']]
            val_visc   = data_visc[t_str][config['key']]

        # --- Графики ---
        ax.plot(x, val_invisc, "--", color=color, linewidth=2, label=f'Невязкий {t_str}')
        ax.plot(x, val_visc, "-", color=color, linewidth=2, label=f'Вязкий {t_str}')

        all_values.extend(val_invisc)
        all_values.extend(val_visc)

        # --- Метка времени над максимумом ---
        idx_max = np.argmax(val_visc)
        ax.text(x[idx_max], val_visc[idx_max]*1.05, t_str, fontsize=9, ha="center", color=color)

    # --- Подписи и стили ---
    ax.set_xlabel("x (м)", fontsize=12)
    ax.set_ylabel(config['ylabel'], fontsize=12)
    ax.set_title(config['title'], fontsize=14)
    ax.grid(True)
    ax.set_xlim(0, L)

    if len(all_values):
        ymin, ymax = np.min(all_values), np.max(all_values)
        pad = (ymax - ymin) * 0.1
        ax.set_ylim(ymin - pad, ymax + pad)

# --- Удаляем пустые подграфики, если не хватило ---
for i in range(len(plot_configs), len(axs)):
    fig.delaxes(axs[i])

# --- Общий стиль ---
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=6, fontsize=10)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.suptitle("Сравнение профилей (невязкий vs вязкий) [Центральные разности]", fontsize=16)

# --- Сохраняем всё в один файл ---
plt.savefig("figure2_all_moc.png", dpi=200)
plt.show()

print("Programm ended")











