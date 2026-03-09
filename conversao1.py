import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.integrate import solve_ivp

# --- Parâmetros do sistema ---
N = 1000
u0 = 4 * np.pi * 10**-7
g = 2 * 10**-3        # Entreferro (cada um)
d = 4 * 10**-2        # Largura do núcleo
L = 4 * 10**-2        # Profundidade do núcleo
Lc = 70 * 10**-2      # Comprimento do núcleo
massa = 0.1           # 100 g
R = 2.0               # Resistência total
x0_mola = 3 * 10**-2  # Posição de repouso (3 cm)

Ac = d * L
def Ag_func(x): return L * (d - x)  # Área do entreferro variável

# --- Curva BxH fornecida ---
H_data = np.array([0, 68, 135, 203, 271, 338, 406, 474, 542, 609, 1100, 1500, 2500, 4000, 5000, 9000, 12000, 20000, 25000])
B_data = np.array([0, 0.733, 1.205, 1.424, 1.517, 1.560, 1.588, 1.617, 1.631, 1.646, 1.689, 1.703, 1.724, 1.731, 1.738, 1.761, 1.770, 1.800, 1.816])

# Splines para os modelos de núcleo
f_H_real = CubicSpline(B_data, H_data, bc_type='natural')
# Aproximação linear (baseada no primeiro ponto não nulo)
mu_linear = B_data[1] / H_data[1] 
def f_H_linear(B): return B / mu_linear
# Núcleo ideal (H = 0 para qualquer B)
def f_H_ideal(B): return np.zeros_like(B)

# --- Cálculo da Tensão da Fonte (Baseada no Núcleo Real, B=1.8T em x=0) ---
B_target = 1.8
H_target = f_H_real(B_target)
# Ni = H*Lc + (B*Ac/Ag)*2g/u0. Em x=0, Ag=Ac.
i_regime = (H_target * Lc + (B_target * 2 * g) / u0) / N
V_fonte = R * i_regime

# --- Função para rodar a simulação ---
def simular_sistema(tipo_nucleo='real', k_val=100.0):
    if tipo_nucleo == 'real': f_H = f_H_real
    elif tipo_nucleo == 'linear': f_H = f_H_linear
    else: f_H = f_H_ideal

    # Pré-cálculo de tabelas de Fluxo e Força (Coenergia)
    n = 80
    x_v = np.linspace(0, 0.039, n)
    i_v = np.linspace(0, 30, n)
    B_v = np.linspace(0, max(B_data), n)
    
    Fluxo_m = np.zeros((n, n))
    Forca_m = np.zeros((n, n))

    for idx_x, xv in enumerate(x_v):
        lam_temp = N * Ac * B_v
        i_temp = (f_H(B_v) * Lc) / N + (B_v * Ac * 2 * g) / (Ag_func(xv) * u0 * N)
        f_lambda_i = CubicSpline(i_temp, lam_temp, bc_type='natural')
        Fluxo_m[idx_x, :] = f_lambda_i(i_v)

    for idx_i, iv in enumerate(i_v):
        wc_temp = np.zeros(n)
        for idx_x in range(n):
            wc_temp[idx_x] = sp.integrate.trapezoid(Fluxo_m[idx_x, :idx_i+1], i_v[:idx_i+1])
        f_wc_x = CubicSpline(x_v, wc_temp, bc_type='natural')
        Forca_m[:, idx_i] = f_wc_x.derivative()(x_v)

    interp_fluxo = RectBivariateSpline(x_v, i_v, Fluxo_m)
    interp_forca = RectBivariateSpline(x_v, i_v, Forca_m)

    def d_dt(t, y):
        x, v, i = y
        if x <= 0 and v < 0: return [0, 0, 0]
        F_mag = interp_forca.ev(x, i)
        F_mola = k_val * (x - x0_mola)
        dL_di = interp_fluxo.ev(x, i, dy=1)
        dL_dx = interp_fluxo.ev(x, i, dx=1)
        didt = (V_fonte - R * i - dL_dx * v) / (dL_di + 1e-6)
        return [v, (F_mag - F_mola) / massa, didt]

    def hit_anteparo(t, y): return y[0] - 1e-5
    hit_anteparo.terminal = True
    
    sol = solve_ivp(d_dt, (0, 0.2), [x0_mola, 0, 0], events=hit_anteparo, max_step=1e-4)
    # Cálculo de B(t) = Fluxo / (N * Ac)
    B_t = interp_fluxo.ev(sol.y[0], sol.y[2]) / (N * Ac)
    F_t = interp_forca.ev(sol.y[0], sol.y[2])
    
    return sol, B_t, F_t

# --- Execução e Gráficos ---
tipos = ['real', 'linear', 'ideal']
cores = ['b', 'g', 'r']
labels = ['Núcleo Real', 'Núcleo Linear', 'Núcleo Ideal']

plt.figure(figsize=(12, 10))

for t_nuc, c, lab in zip(tipos, cores, labels):
    sol, B_t, F_t = simular_sistema(tipo_nucleo=t_nuc)
    
    plt.subplot(2, 2, 1)
    plt.plot(sol.t, sol.y[0]*100, color=c, label=lab)
    plt.title("Posição do Êmbolo")
    plt.ylabel("Posição (cm)")
    
    plt.subplot(2, 2, 2)
    plt.plot(sol.t, B_t, color=c, label=lab)
    plt.title("Densidade de Fluxo (B)")
    plt.ylabel("B (Tesla)")
    
    plt.subplot(2, 2, 3)
    plt.plot(sol.t, sol.y[2], color=c, label=lab)
    plt.title("Corrente na Bobina")
    plt.ylabel("Corrente (A)")
    
    plt.subplot(2, 2, 4)
    plt.plot(sol.t, F_t, color=c, label=lab)
    plt.title("Força Magnética")
    plt.ylabel("Força (N)")

for i in range(1, 5):
    plt.subplot(2, 2, i); plt.grid(True); plt.legend(); plt.xlabel("Tempo (s)")

plt.tight_layout()
plt.show()

# --- Cálculos de Energia (Apenas para o Núcleo Real) ---
s100, _, _ = simular_sistema('real', k_val=100.0)
v100 = s100.y[1][-1]
e100 = 0.5 * massa * v100**2

s1000, _, _ = simular_sistema('real', k_val=1000.0)
v1000 = s1000.y[1][-1]
e1000 = 0.5 * massa * v1000**2

print(f"\nENERGIA DISSIPADA (Núcleo Real):")
print(f"Cenário 1 (k=100 N/m):  v_impacto = {abs(v100):.2f} m/s, Energia = {e100:.3f} J")
print(f"Cenário 2 (k=1000 N/m): v_impacto = {abs(v1000):.2f} m/s, Energia = {e1000:.3f} J")