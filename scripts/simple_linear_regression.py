import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

# ============================================================
# SIMPLE LINEAR REGRESSION
# Relationship between Apartment Size (X) and Rent (Y)
# Significance Level: alpha = 0.05
# ============================================================

# ------------------------------------------------------------
# STEP 1: LOAD DATA
# ------------------------------------------------------------

# CSV must contain columns: Area_in_sqft and Rent
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "dubai_properties_cleaned.csv"

data = pd.read_csv(DATA_PATH)

# Remove observations with missing values in either variable
data = data[["Area_in_sqft", "Rent"]].dropna()

x = data["Area_in_sqft"].to_numpy(dtype=float)
y = data["Rent"].to_numpy(dtype=float)

n = len(x)
alpha = 0.05
df = n - 2


# ------------------------------------------------------------
# STATISTICAL ANALYSIS OUTPUT
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("          SIMPLE LINEAR REGRESSION - STATISTICAL ANALYSIS")
print("=" * 65)

print(f"\nSignificance level (α) = {alpha}")
print(f"Number of observations (n) = {n}")

# ------------------------------------------------------------
# STEP 1: HYPOTHESIS TEST
# ------------------------------------------------------------

print("\n" + "-" * 65)
print("STEP 1: HYPOTHESIS TEST")
print("-" * 65)

print("H₀: β₁ = 0")
print("H₁: β₁ ≠ 0")
print("Test type: Two-tailed")

# ------------------------------------------------------------
# STEP 2: SAMPLE MEANS
# ------------------------------------------------------------

x_mean = np.mean(x)
y_mean = np.mean(y)

print("\n" + "-" * 65)
print("STEP 2: SAMPLE MEANS")
print("-" * 65)

print(f"x̄ = {x_mean:,.4f} sq. ft.")
print(f"ȳ = AED {y_mean:,.4f}")

# ------------------------------------------------------------
# STEP 3: REGRESSION COEFFICIENTS
# ------------------------------------------------------------

Sxx = np.sum((x - x_mean) ** 2)
Sxy = np.sum((x - x_mean) * (y - y_mean))

b1 = Sxy / Sxx
b0 = y_mean - b1 * x_mean

print("\n" + "-" * 65)
print("STEP 3: REGRESSION COEFFICIENTS")
print("-" * 65)

print(f"Σ(xᵢ − x̄)² = {Sxx:,.4f}")
print(f"Σ(xᵢ − x̄)(yᵢ − ȳ) = {Sxy:,.4f}")
print(f"β₁ = {b1:,.6f}")
print(f"β₀ = {b0:,.6f}")

# ------------------------------------------------------------
# STEP 4: REGRESSION EQUATION
# ------------------------------------------------------------

print("\n" + "-" * 65)
print("STEP 4: ESTIMATED REGRESSION EQUATION")
print("-" * 65)

print(f"ŷ = {b0:,.4f} + ({b1:,.6f})X")

# ------------------------------------------------------------
# STEP 5: COEFFICIENT OF DETERMINATION
# ------------------------------------------------------------

y_hat = b0 + b1 * x

SSR = np.sum((y_hat - y_mean) ** 2)
SST = np.sum((y - y_mean) ** 2)
SSE = np.sum((y - y_hat) ** 2)

R_squared = SSR / SST

print("\n" + "-" * 65)
print("STEP 5: COEFFICIENT OF DETERMINATION")
print("-" * 65)

print(f"SSR = {SSR:,.4f}")
print(f"SST = {SST:,.4f}")
print(f"SSE = {SSE:,.4f}")
print(f"R² = {R_squared:.6f}")
print(f"R² = {R_squared * 100:.2f}%")

# ------------------------------------------------------------
# STEP 6: CORRELATION COEFFICIENT
# ------------------------------------------------------------

r = np.sign(b1) * np.sqrt(R_squared)

print("\n" + "-" * 65)
print("STEP 6: CORRELATION COEFFICIENT")
print("-" * 65)

print(f"r = {r:.6f}")

# ------------------------------------------------------------
# STEP 7: STANDARD ERROR OF THE SLOPE
# ------------------------------------------------------------

MSE = SSE / df
S_b1 = np.sqrt(MSE / Sxx)

print("\n" + "-" * 65)
print("STEP 7: STANDARD ERROR OF β₁")
print("-" * 65)

print(f"df = {df}")
print(f"MSE = {MSE:,.6f}")
print(f"Sβ₁ = {S_b1:.6f}")

# ------------------------------------------------------------
# STEP 8: TEST STATISTIC
# ------------------------------------------------------------

t_stat = b1 / S_b1

print("\n" + "-" * 65)
print("STEP 8: TEST STATISTIC")
print("-" * 65)

print(f"t = {t_stat:.6f}")

# ------------------------------------------------------------
# STEP 9: HYPOTHESIS TEST AND DECISION
# ------------------------------------------------------------

p_value = 2 * stats.t.sf(abs(t_stat), df)
t_critical = stats.t.ppf(1 - alpha / 2, df)

print("\n" + "-" * 65)
print("STEP 9: HYPOTHESIS TEST AND DECISION")
print("-" * 65)

print(f"df = {df}")
print(f"t-critical = ±{t_critical:.6f}")
if p_value < 0.001:
    print("p-value < 0.001")
else:
    print(f"p-value = {p_value:.10f}")
print(f"α = {alpha}")

if abs(t_stat) >= t_critical:
    print("Critical value approach: Reject H₀")
else:
    print("Critical value approach: Fail to reject H₀")

if p_value <= alpha:
    print("P-value approach: Reject H₀")
else:
    print("P-value approach: Fail to reject H₀")

# ------------------------------------------------------------
# STEP 10: CONFIDENCE INTERVAL
# ------------------------------------------------------------

lower = b1 - t_critical * S_b1
upper = b1 + t_critical * S_b1

print("\n" + "-" * 65)
print("STEP 10: 95% CONFIDENCE INTERVAL FOR β₁")
print("-" * 65)

print(f"β₁ ± t-critical × Sβ₁")
print(f"({lower:.6f}, {upper:.6f})")

# ------------------------------------------------------------
# FINAL CONCLUSION
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FINAL CONCLUSION")
print("=" * 65)

if p_value <= alpha:
    print("Reject H₀")
    print("A significant linear relationship exists between")
    print("apartment size and rent.")
else:
    print("Fail to reject H₀")
    print("A significant linear relationship between")
    print("apartment size and rent cannot be established.")

print("=" * 65)

# ------------------------------------------------------------
# REGRESSION PLOT
# ------------------------------------------------------------

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
PLOT_PATH = RESULTS_DIR / "simple_linear_regression.png"

# Generate the fitted line from left to right.
line_x = np.linspace(x.min(), x.max(), 200)
line_y = b0 + b1 * line_x

plt.figure(figsize=(10, 6))
plt.scatter(x, y, alpha=0.6, label="Observed data")
plt.plot(line_x, line_y, color="red", linewidth=2, label="Fitted regression line")
plt.xlabel("Apartment Size (sq. ft.)")
plt.ylabel("Rent (AED)")
plt.title("Apartment Size vs. Rent with Fitted Linear Regression Line")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=300)
print(f"\nRegression plot saved to: {PLOT_PATH}")
plt.show()
