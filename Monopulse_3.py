import numpy as np
import matplotlib.pyplot as plt

# =====================================
# Parameters
# =====================================
np.random.seed(42)
f = 3e9
c = 299792458.0

lam = c / f
k = 2 * np.pi / lam

d = 8 * lam / 2

N = 5000

# =====================================
# Radar + target system
# =====================================

h_ant = 20
h_tar = 100

R0 = 10000
R_end = 1000

R_tar = np.linspace(R0, R_end, N)

theta_tar = np.arcsin((h_tar - h_ant) / R_tar)
theta_ref = np.arcsin(-(h_tar + h_ant) / R_tar)

phi_tar = k * d * np.sin(theta_tar)
phi_ref = k * d * np.sin(theta_ref)

# =====================================
# Diffuse reflection component
# =====================================

N_diff = 5

Rt_spec = h_ant / np.tan(-theta_ref)

sigma_h = 100

Rt_min = Rt_spec - 4 * sigma_h
Rt_max = Rt_spec + 4 * sigma_h

# =====================================
# Smoothing coefficient
# =====================================

mu = np.linspace(0.01, 0.15, N)

# Alternatives:
# mu = np.exp(-0.05*np.arange(N))
# mu = np.linspace(0.2, 0.05, N)


phi1_init = phi_tar[0]
phi2_init = phi_ref[0]

phi1_est = np.zeros(N + 1)
phi2_est = np.zeros(N + 1)

phi1_est[0] = phi1_init
phi2_est[0] = phi2_init

# =====================================
# Signals Parameters
# =====================================

SKO_1 = 100
SKO_2 = 100

SKO_diff = 20
SKO_noise = 10

m1 = 0
m2 = 0
m_diff = 0
m_noise = 0



phim1 = np.zeros(N)
phim2 = np.zeros(N)
phim_avg = np.zeros(N)

# =====================================
# Main simulation loop
# =====================================

for j in range(N):

    N_rand = 5 + N_diff

    e1 = np.random.rand(N_rand)
    e2 = np.random.rand(N_rand)

    rho = np.sqrt(-2 * np.log(e1))
    fi = 2 * np.pi * e2

    e_complex = rho * np.cos(fi) + 1j * rho * np.sin(fi)



    A1 = SKO_1 * e_complex[0] + m1
    A2 = SKO_2 * e_complex[1] + m2

    An1 = SKO_noise * e_complex[2] + m_noise
    An2 = SKO_noise * e_complex[3] + m_noise
    An3 = SKO_noise * e_complex[4] + m_noise

    Adiff = SKO_diff * e_complex[5:5 + N_diff] + m_diff

    # -----------------------------
    # Diffusion conponents
    # -----------------------------

    Rt_diff = Rt_min[j] + np.random.rand(N_diff) * (Rt_max[j] - Rt_min[j])


    theta_diff = np.arctan(h_ant / Rt_diff)

    phi_diff = k * d * np.sin(theta_diff)

    U1_diff = np.sum(Adiff)

    U2_diff = np.sum(
        Adiff * np.exp(1j * phi_diff)
    )

    U3_diff = np.sum(
        Adiff * np.exp(1j * 2 * phi_diff)
    )

    # -----------------------------
    # Adaptive monopulse algorithm
    # -----------------------------

    U1 = (
        A1 * np.exp(1j * phi_tar[j] * 0)
        + A2 * np.exp(1j * phi_ref[j] * 0)
        + An1
        + U1_diff
    )

    U2 = (
        A1 * np.exp(1j * phi_tar[j])
        + A2 * np.exp(1j * phi_ref[j])
        + An2
        + U2_diff
    )

    U3 = (
        A1 * np.exp(1j * 2 * phi_tar[j])
        + A2 * np.exp(1j * 2 * phi_ref[j])
        + An3
        + U3_diff
    )

    # -----------------------------
    # Difference signals
    # -----------------------------

    d11 = U2 - U1 * np.exp(1j * phi1_est[j])
    d12 = U3 - U2 * np.exp(1j * phi1_est[j])

    d21 = U2 - U1 * np.exp(1j * phi2_est[j])
    d22 = U3 - U2 * np.exp(1j * phi2_est[j])


    d11 = np.exp(1j * np.angle(d11))
    d12 = np.exp(1j * np.angle(d12))

    d21 = np.exp(1j * np.angle(d21))
    d22 = np.exp(1j * np.angle(d22))

    # -----------------------------
    # Phase Detectors
    # -----------------------------

    Ufd1 = np.imag(d12 / d11)
    Ufd2 = np.imag(d22 / d21)

    Ufd1 = np.clip(Ufd1, -1.0, 1.0)
    Ufd2 = np.clip(Ufd2, -1.0, 1.0)

    # -----------------------------
    # Phase estimate update
    # -----------------------------

    phi1_est[j + 1] = (
        np.arcsin(Ufd2) * mu[j]
        + phi1_est[j] * (1 - mu[j]) 
    )

    phi2_est[j + 1] = (
        np.arcsin(Ufd1) * mu[j]
        + phi2_est[j] * (1 - mu[j]) 
    )

    # -----------------------------
    # Classic Monopulse
    # -----------------------------

    U1m = np.exp(1j * np.angle(U1))
    U2m = np.exp(1j * np.angle(U2))
    U3m = np.exp(1j * np.angle(U3))

    Ufdm1 = np.imag(U2m / U1m)
    Ufdm2 = np.imag(U3m / U2m)

    Ufdm1 = np.clip(Ufdm1, -1.0, 1.0)
    Ufdm2 = np.clip(Ufdm2, -1.0, 1.0)

    phim1[j] = np.arcsin(Ufdm1)
    phim2[j] = np.arcsin(Ufdm2)

    phim_avg[j] = (
        phim1[j] + phim2[j]
    ) / 2



phi1_est = phi1_est[1:]
phi2_est = phi2_est[1:]

theta1_est = np.degrees(
    np.arcsin(phi1_est / (k * d))
)

theta2_est = np.degrees(
    np.arcsin(phi2_est / (k * d))
)

theta_mono = np.degrees(
    np.arcsin(phim_avg / (k * d))
)

theta_tar_deg = np.degrees(theta_tar)
theta_ref_deg = np.degrees(theta_ref)

# =====================================
# Graphs
# =====================================

plt.figure(figsize=(10, 8))

plt.subplot(2, 1, 1)

plt.plot(theta1_est, 'r', label='Target')
plt.plot(theta2_est, 'b', label='Antipode')

plt.plot(theta_tar_deg, 'g', linewidth=2,
         label='True target angle')

plt.plot(theta_ref_deg, 'g', linewidth=2)

plt.grid(True)

plt.title(
    'Convergence of target and antipode estimates'
)

plt.xlabel('Iteration')
plt.ylabel('Theta, degrees')

plt.legend()

plt.subplot(2, 1, 2)

plt.plot(theta_mono, 'r',
         label='Monopulse')

plt.plot(theta_tar_deg, 'g')
plt.plot(theta_ref_deg, 'g')

plt.grid(True)

plt.title(
    'Classic Monopulse'
)

plt.xlabel('Iteration')
plt.ylabel('Theta, degrees')

plt.legend()

plt.tight_layout()
plt.show()

error1 = theta1_est - theta_tar_deg
error2 = theta2_est - theta_ref_deg

plt.figure(figsize=(10,4))

plt.plot(error1,
         label='Target error')

plt.plot(error2,
         label='Antipode error')

plt.grid(True)

plt.xlabel('Iteration')
plt.ylabel('Error (deg)')

plt.title(
    'Tracking error'
)

plt.legend()
plt.tight_layout()
plt.show()