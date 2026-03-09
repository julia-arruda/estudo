import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp

# ==========================================
# PARÂMETROS DO SISTEMA
# ==========================================
W = 4e-2           # Comprimento W (4 cm)
D = 3.5e-2         # Espessura (3.5 cm)
d_ima = 8e-3       # Comprimento do ímã (8 mm)
g0 = 1e-3          # Comprimento do entreferro FIXO (1 mm)
N = 1000           # Número de espiras
u0 = 4 * np.pi * 1e-7
gravidade = 9.81

Area = W * D

# ==========================================
# CURVA DO ÍMÃ (CURVA NORMAL)
# ==========================================
H_ima_dados_kA = np.array([-50.0, -48.0, -46.0, -41.0, -31.0, -20.0, -10.0,  0.0])
B_ima_dados    = np.array([  0.0,  0.40,  0.75,  0.95,  1.08,  1.12,  1.18,  1.2])

H_ima_dados = H_ima_dados_kA * 1000
f_B_ima = CubicSpline(H_ima_dados, B_ima_dados, bc_type='natural')
Hc = H_ima_dados[0]

# ==========================================
# NOVA APROXIMAÇÃO LINEAR (Linha de Recuo)
# ==========================================
Br = B_ima_dados[-1]
# Calcula a inclinação (permeabilidade de recuo) usando os dois primeiros pontos
H_1 = H_ima_dados[-2]
B_1 = B_ima_dados[-2]
u_rec = (Br - B_1) / (0 - H_1)

def B_ima_linear(H):
    return Br + u_rec * H

# ==========================================
# FUNÇÃO DO PONTO DE OPERAÇÃO
# ==========================================
def ponto_operacao(x_val, i_corrente, modo="real"):
    # O entreferro magnético total é a soma de g0 com o deslocamento x
    gap_total = g0 + max(x_val, 1e-6)

    # O teste de H deve permitir que a reta linear cruze no 3º quadrante
    H_test = np.linspace(Hc * 3, 0, 2000)
    Reta_carga = - (u0 * d_ima / gap_total) * H_test - (u0 * N * i_corrente / gap_total)

    if modo == "real":
        # Evita extrapolação. Se passar de Hc, o material desmagnetizou (B=0)
        Curva_ima = np.where(H_test < Hc, 0, f_B_ima(np.clip(H_test, Hc, 0)))
    else:
        Curva_ima = B_ima_linear(H_test)

    idx_intersec = np.argmin(np.abs(Curva_ima - Reta_carga))
    return Curva_ima[idx_intersec]

# ==========================================
# PARTE 1: SEM CORRENTE NA BOBINA (i = 0)
# ==========================================
x_vec_mm = np.linspace(0.1, 5.0, 100)
x_vec = x_vec_mm * 1e-3

Forca_linear = np.zeros_like(x_vec)
Forca_real = np.zeros_like(x_vec)

for idx, x_val in enumerate(x_vec):
    B_real = ponto_operacao(x_val, 0, "real")
    B_lin = ponto_operacao(x_val, 0, "linear")

    # Força atrativa = (B^2 * Area) / (2 * u0)
    Forca_real[idx] = (B_real**2 * Area) / (2 * u0)
    Forca_linear[idx] = (B_lin**2 * Area) / (2 * u0)

plt.figure(figsize=(18, 5))

plt.subplot(1, 4, 1)
plt.plot(x_vec_mm, Forca_real, label='Curva Real')
plt.plot(x_vec_mm, Forca_linear, '--', label='Aproximação Linear')
plt.title('Força Magnética vs Distância (x)\n(Sem corrente)')
plt.xlabel('Distância x (mm)')
plt.ylabel('Força (N)')
plt.legend()
plt.grid()

# ==========================================
# PARTE 2: COM CORRENTE NA BOBINA
# ==========================================

# Corrente positiva = Oposição ao ímã / Corrente negativa = Assistindo o ímã
i_vec = np.linspace(-10, 10, 500)
B_gap_i = np.zeros_like(i_vec)
x_fixo = 0.5e-3 # 0.5 mm

for idx, i_val in enumerate(i_vec):
    B_gap_i[idx] = ponto_operacao(x_fixo, i_val, "real")

plt.subplot(1, 4, 2)
plt.plot(i_vec, B_gap_i, color='purple')
plt.title('Densidade de Fluxo (B) vs Corrente\n(Em x = 0.5 mm)')
plt.xlabel('Corrente (A)')
plt.ylabel('B no entreferro (T)')
plt.grid()

# Ponto de operação indicado (B = 1.08 T)
B_alvo = 1.08
i_op = i_vec[np.argmin(np.abs(B_gap_i - B_alvo))]
print(f"Corrente para atingir B={B_alvo}T em x=0.5mm: {i_op:.2f} A")

Forca_com_corrente = np.zeros_like(x_vec)
for idx, x_val in enumerate(x_vec):
    B_atual = ponto_operacao(x_val, i_op, "real")
    Forca_com_corrente[idx] = (B_atual**2 * Area) / (2 * u0)

plt.subplot(1, 4, 3)
plt.plot(x_vec_mm, Forca_com_corrente, color='orange')
plt.title(f'Força vs Distância (x)\n(Com i = {i_op:.2f} A)')
plt.xlabel('Distância x (mm)')
plt.ylabel('Força (N)')
plt.grid()

# ==========================================
# PARTE 3: DINÂMICA DE QUEDA
# ==========================================
x_inicial = 0.4e-3 # 0.4 mm

# Força magnética inicial (em x = 0.4 mm) retendo o corpo
B_init = ponto_operacao(x_inicial, i_op, "real")
F_mag_inicial = (B_init**2 * Area) / (2 * u0)

# Massa 10% maior que a necessária para cair (Peso > Força Magnética)
massa_minima = F_mag_inicial / gravidade
massa = massa_minima * 1.10
print(f"Massa do corpo ajustada (+10% para cair): {massa:.4f} kg")

def derivadas_queda(t, y):
    x, v = y

    # Se x passar de 10 mm, assume-se que saiu do entreferro útil
    if x >= 10e-3:
        return [v, gravidade]

    B_atual = ponto_operacao(x, i_op, "real")
    F_mag = (B_atual**2 * Area) / (2 * u0)

    # Aceleração para baixo (positiva para o referencial de x crescendo)
    dvdt = gravidade - (F_mag / massa)
    return [v, dvdt]

def caiu_do_entreferro(t, y):
    return y[0] - 10e-3
caiu_do_entreferro.terminal = True
caiu_do_entreferro.direction = 1

y0 = [x_inicial, 0.0]
t_span = (0, 0.2)     # Simulação de 200 ms
D
sol = solve_ivp(derivadas_queda, t_span, y0, events=caiu_do_entreferro, max_step=1e-4)

plt.subplot(1, 4, 4)
plt.plot(sol.t * 1000, sol.y[0] * 1000, color='red')
plt.title('Posição na Queda vs Tempo\n(Até x = 10 mm)')
plt.xlabel('Tempo (ms)')
plt.ylabel('Distância x (mm)')
plt.grid()

plt.tight_layout()
plt.show()