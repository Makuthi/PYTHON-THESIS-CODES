"""
SCIR Malaria Model Simulation
==============================
Compartments:
  S - Susceptible
  C - Controlled (ITN users)
  I - Infected
  R - Recovered

System of ODEs:
  dS/dt = (1 - rho)*P + alpha*R - (theta + mu + beta*I)*S
  dC/dt = theta*S + (rho - mu)*C - (1 - psi)*beta*C*I
  dI/dt = beta*S*I + (1 - psi)*beta*C*I - (mu + gamma + delta)*I
  dR/dt = gamma*I - (alpha + mu)*R

  where P = rho * N  (births proportional to total population N = S+C+I+R)

Units  : time in days, population in millions
         (P0 = 12M → all state variables divided by 1e6 so y-axis reads 0–6)
Source : WHO (2023), Tumwiine (2007), Chitnis (2008), White (2014)
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Initial conditions (in millions, proportional to P0 = 12M) ─────────────
S0 = 8.400
C0 = 0.001
I0 = 0.001
R0 = 0.000

y0 = [S0, C0, I0, R0]

print("=" * 52)
print("  SCIR Malaria Model — Initial Conditions")
print("=" * 52)
print(f"  S(0) = {S0:.3f} M  ({S0/5.502*100:.1f}% of population)")
print(f"  C(0) = {C0:.3f} M")
print(f"  I(0) = {I0:.3f} M")
print(f"  R(0) = {R0:.3f} M")
print(f"  N(0) = {S0+C0+I0+R0:.3f} M\n")

# ── Parameters (per day, normalized to million units) ─────────────────────
params = {
    "beta":  0.47,    # Effective transmission rate   (/million/day)
    "psi":   0.2,     # Protective efficacy of ITNs
    "gamma": 0.43,    # Recovery / treatment rate     (/day)
    "theta": 0.065,   # Rate of movement into C class (/day)
    "mu":    0.0012,  # Natural death rate            (/day)
    "alpha": 0.0008,  # Immunity loss rate            (/day)
    "delta": 0.002,   # Disease-induced death rate    (/day)
    "rho":   0.0008,  # Recruitment (birth) rate      (/day)
}

# ── Time span ────────────────────────────────────────────────────────────────
t_start = 0
t_end   = 20          # days
t_eval  = np.linspace(t_start, t_end, 5000)

# ── ODE system ───────────────────────────────────────────────────────────────
def scir(t, y, beta, psi, gamma, theta, mu, alpha, delta, rho):
    S, C, I, R = y
    N = S + C + I + R

    births = rho * N

    dS = (1 - rho) * births + alpha * R - (theta + mu + beta * I) * S
    dC = theta * S + (rho - mu) * C - (1 - psi) * beta * C * I
    dI = beta * S * I + (1 - psi) * beta * C * I - (mu + gamma + delta) * I
    dR = gamma * I - (alpha + mu) * R

    return [dS, dC, dI, dR]

# ── Solve ─────────────────────────────────────────────────────────────────────
sol = solve_ivp(
    fun=scir,
    t_span=(t_start, t_end),
    y0=y0,
    t_eval=t_eval,
    method="RK45",
    args=tuple(params.values()),
    rtol=1e-9,
    atol=1e-11,
)

if not sol.success:
    raise RuntimeError(f"ODE solver failed: {sol.message}")

t = sol.t
S, C, I, R = sol.y

# ── Summary statistics ────────────────────────────────────────────────────────
peak_I     = np.max(I)
peak_day   = t[np.argmax(I)]
final_S    = S[-1]
final_C    = C[-1]
final_I    = I[-1]
final_R    = R[-1]

print("=" * 52)
print("  SCIR Malaria Simulation — Summary Statistics")
print("=" * 52)
print(f"  Peak infected  : {peak_I:.3f} M  (day {peak_day:.1f})")
print(f"  Final S        : {final_S:.3f} M  (constant equilibrium)")
print(f"  Final C        : {final_C:.3f} M  (constant equilibrium)")
print(f"  Final I        : {final_I:.4f} M  (~zero)")
print(f"  Final R        : {final_R:.3f} M  (constant equilibrium)")
print(f"  Total pop (end): {final_S+final_C+final_I+final_R:.3f} M")
print("=" * 52)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 6.5))

ax.plot(t, S, color="#1565C0", linewidth=2.5, label="Susceptible (S)")
ax.plot(t, C, color="#111111", linewidth=2.5, label="Controlled (C)")
ax.plot(t, I, color="#C62828", linewidth=2.5, label="Infected (I)")
ax.plot(t, R, color="#2E7D32", linewidth=2.5, label="Recovered (R)")

# Annotate peak infected
ax.annotate(
    f"Peak I = {peak_I:.2f} M\n(day {peak_day:.1f})",
    xy=(peak_day, peak_I),
    xytext=(peak_day + 1.5, peak_I + 0.15),
    arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.3),
    fontsize=9, color="#C62828",
)

# Annotate S equilibrium
ax.annotate(
    f"S → {final_S:.2f} M",
    xy=(t_end, final_S),
    xytext=(t_end - 7, final_S + 0.3),
    arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1.1),
    fontsize=9, color="#1565C0",
)

# Annotate R equilibrium
ax.annotate(
    f"R → {final_R:.2f} M",
    xy=(t_end, final_R),
    xytext=(t_end - 8, final_R - 0.5),
    arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1.1),
    fontsize=9, color="#2E7D32",
)

ax.set_xlabel("Days", fontsize=12)
ax.set_ylabel("Number of Individuals (millions)", fontsize=12)
ax.set_title(
    "Model Simulation of Malaria — With Partial Control Strategy ITNs  ψ = 0.2 \n"
    r"SCIR Model  |  $P_0 = 1.2 \times 10^7$  |  Time in days",
    fontsize=13,
)

ax.set_xlim(0, t_end)
ax.set_ylim(0, 12)
ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
ax.yaxis.set_major_locator(mticker.MultipleLocator(1))
ax.legend(loc="upper right", framealpha=0.9, fontsize=11)
ax.grid(True, linestyle="--", alpha=0.35, color="gray")

plt.tight_layout()
plt.savefig("scir_malaria_output.png", dpi=150, bbox_inches="tight")
print("\nPlot saved to: scir_malaria_output.png")
plt.show()