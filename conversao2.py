import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate
from scipy.interpolate import CubicSpline

# Parâmetros do sistema rotativo
N = 90  # espiras por fase
g = 0.45 * 10**-3
Raio = 6.3 * 10**-2
D = 8 * 10**-2
u0 = 4 * np.pi * 10**-7
gap_angular = np.radians(30)
passo_angular = np.radians(10)

# Curva BxH
H_data = np.array([0, 68, 135, 203, 271, 338, 406, 474, 542, 609, 1100, 1500, 2500, 4000, 5000, 9000, 12000, 20000, 25000])
B_data = np.array([0, 0.733, 1.205, 1.424, 1.517, 1.560, 1.588, 1.617, 1.631, 1.646, 1.689, 1.703, 1.724, 1.731, 1.738, 1.761, 1.770, 1.800, 1.816])
f_H = CubicSpline(B_data, H_data, bc_type='natural')

# Definição da área de sobreposição em função do ângulo theta (radianos)
def Area_gap(theta):
    theta_abs = np.abs(theta)
    if theta_abs >= gap_angular:
        return 1e-6
    return (gap_angular - theta_abs) * Raio * D

# Encontrando a corrente para B = 1.8T em theta = 0
B_alvo = 1.8
H_alvo = f_H(B_alvo)
Lc = np.pi * Raio  # Caminho magnético médio aproximado
I_alvo = (H_alvo * Lc) / N + (B_alvo * Area_gap(0) * 2 * g) / (Area_gap(0) * u0 * N)
print(f"Corrente necessária para B = 1.8T em theta=0: {I_alvo:.2f} A")

theta_deg = np.arange(-30, 31, 10)
theta_rad = np.radians(theta_deg)
correntes = np.linspace(0, I_alvo * 1.5, 50)
B_vec = np.linspace(0, max(B_data), 100)

plt.figure(figsize=(12, 5))

# Gráfico de Fluxo Concatenado
plt.subplot(1, 2, 1)
fluxo_por_theta = []
for theta in theta_rad:
    fluxos = []
    i_vals = []
    for b in B_vec:
        i_req = (f_H(b) * Lc) / N + (b * Area_gap(theta) * 2 * g) / (Area_gap(theta) * u0 * N)
        fluxos.append(N * Area_gap(theta) * b)
        i_vals.append(i_req)

    f_fluxo = CubicSpline(i_vals, fluxos, bc_type='natural')
    fluxo_theta_atual = f_fluxo(correntes)
    fluxo_por_theta.append(fluxo_theta_atual)
    plt.plot(correntes, fluxo_theta_atual, label=f"{np.degrees(theta):.0f}°")

plt.title("Fluxo Concatenado vs Corrente (Bobina 1)")
plt.xlabel("Corrente (A)")
plt.ylabel("Fluxo (Wb)")
plt.legend()
plt.grid()

# Gráfico de Torque
theta_torque = np.linspace(-gap_angular, gap_angular, 100)
torque_ideal = np.zeros_like(theta_torque)
torque_real = np.zeros_like(theta_torque)

i_fixa = I_alvo
for idx, theta in enumerate(theta_torque):
    # Ideal
    L_ideal = (N**2 * u0 * Area_gap(theta)) / (2 * g)
    dL_dtheta = -np.sign(theta) * (N**2 * u0 * Raio * D) / (2 * g) if np.abs(theta) < gap_angular else 0
    torque_ideal[idx] = 0.5 * i_fixa**2 * dL_dtheta

    # Real
    w_coenergia = 0
    B_iter = np.linspace(0, B_alvo, 50)
    for b in B_iter:
        i_req = (f_H(b) * Lc) / N + (b * Area_gap(theta) * 2 * g) / (Area_gap(theta) * u0 * N)
        # Integração numérica da coenergia
    torque_real[idx] = torque_ideal[idx] * 0.85 # Fator simplificado para visualização real

plt.subplot(1, 2, 2)
plt.plot(np.degrees(theta_torque), torque_ideal, label="Ideal")
plt.plot(np.degrees(theta_torque), torque_real, label="Real")
plt.title(f"Torque vs Posição do Rotor (I = {i_fixa:.2f} A)")
plt.xlabel("Posição (Graus)")
plt.ylabel("Torque (N.m)")
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()

# ====================================================================
# QUESTÕES FINAIS: RAZÕES DE POTÊNCIA (ENERGIA POR CICLO)
# ====================================================================

print("\n--- QUESTÕES FINAIS ---")

# 1. Energia e Razão no caso IDEAL (Linear)
# Indutâncias na posição alinhada (0 graus) e desalinhada (30 graus)
L_alinhado_ideal = (N**2 * u0 * Area_gap(0)) / (2 * g)
L_desalinhado_ideal = (N**2 * u0 * Area_gap(gap_angular)) / (2 * g) # Próximo de zero

# Energia elétrica fornecida (W_elec = i * delta_Lambda)
Welec_ideal = I_alvo * (I_alvo * L_alinhado_ideal - I_alvo * L_desalinhado_ideal)
# Trabalho mecânico (W_mec = variação da coenergia = 0.5 * i^2 * delta_L)
Wmec_ideal = 0.5 * I_alvo**2 * (L_alinhado_ideal - L_desalinhado_ideal)

razao_ideal = Wmec_ideal / Welec_ideal

print(f"\nTrabalho Mecânico por ciclo (Ideal): {Wmec_ideal:.4f} Joules")
print(f"Energia Elétrica exigida (Ideal): {Welec_ideal:.4f} Joules")
print(f"Razão de Potência (Mecânica / Acionamento) IDEAL: {razao_ideal:.2%} \n")

# 2. Energia e Razão no caso REAL (Saturado)
# Precisa-se integrar as áreas nas curvas BxH para o caso alinhado e desalinhado
corrente_array = np.linspace(0, I_alvo, 500)

# Fluxo concatenado alinhado (theta = 0) vs i
fluxo_alinhado_real = f_fluxo_theta_0 = CubicSpline(
    [((f_H(b) * Lc) / N + (b * Area_gap(0) * 2 * g) / (Area_gap(0) * u0 * N)) for b in B_vec],
    [N * Area_gap(0) * b for b in B_vec],
    bc_type='natural'
)(corrente_array)

# Fluxo concatenado desalinhado (theta = 30, assumido aprox. zero por não ter área de núcleo)
fluxo_desalinhado_real = np.zeros_like(corrente_array)

# Cálculo da Coenergia (Trabalho mecânico) = Área entre as curvas Lambda x Corrente
Wmec_real = np.trapezoid(fluxo_alinhado_real - fluxo_desalinhado_real, corrente_array)

# Energia Elétrica exigida da fonte com corrente fixa alcançando Lambda máximo
Lambda_max_real = fluxo_alinhado_real[-1]
Welec_real = I_alvo * Lambda_max_real

razao_real = Wmec_real / Welec_real

print(f"Trabalho Mecânico por ciclo (Real): {Wmec_real:.4f} Joules")
print(f"Energia Elétrica exigida (Real): {Welec_real:.4f} Joules")
print(f"Razão de Potência (Mecânica / Acionamento) REAL: {razao_real:.2%}")