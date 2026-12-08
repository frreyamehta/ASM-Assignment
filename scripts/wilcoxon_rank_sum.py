import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "rideshare_cleaned.csv"

data = pd.read_csv(DATA_PATH)

TOTAL_SAMPLE_SIZE = 300
RANDOM_STATE = 42

# Stratified random sample: take 150 rides from each cab type.
uber_prices = pd.to_numeric(
    data.loc[data["cab_type"] == "Uber", "price"], errors="coerce"
).dropna()
lyft_prices = pd.to_numeric(
    data.loc[data["cab_type"] == "Lyft", "price"], errors="coerce"
).dropna()

# Allocate the 300 observations proportionally, using largest remainders so
# the integer sample sizes add up to exactly 300.
group_sizes = np.array([len(uber_prices), len(lyft_prices)])
if group_sizes.sum() < TOTAL_SAMPLE_SIZE:
    raise ValueError(f"At least {TOTAL_SAMPLE_SIZE} valid prices are required in total.")

quotas = TOTAL_SAMPLE_SIZE * group_sizes / group_sizes.sum()
sample_sizes = np.floor(quotas).astype(int)
remaining = TOTAL_SAMPLE_SIZE - sample_sizes.sum()
largest_remainders = np.argsort(-(quotas - sample_sizes))
sample_sizes[largest_remainders[:remaining]] += 1

uber_sample_size, lyft_sample_size = sample_sizes
if uber_sample_size > len(uber_prices) or lyft_sample_size > len(lyft_prices):
    raise ValueError("The available group sizes cannot support a 300-observation sample.")

X = uber_prices.sample(n=uber_sample_size, random_state=RANDOM_STATE).to_numpy(dtype=float)
Y = lyft_prices.sample(n=lyft_sample_size, random_state=RANDOM_STATE).to_numpy(dtype=float)
if len(X) + len(Y) != TOTAL_SAMPLE_SIZE:
    raise RuntimeError("The stratified sample does not contain exactly 300 observations.")

alpha = 0.05

n = len(X)
m = len(Y)
N = n + m

if n == 0 or m == 0:
    raise ValueError("Both groups must contain observations.")

# ------------------------------------------------------------
# STEP 1: HYPOTHESIS TEST
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("          WILCOXON RANK-SUM TEST")
print("=" * 65)

print(f"\nSignificance level (α) = {alpha}")
print(f"Target sample size = {TOTAL_SAMPLE_SIZE}")
print(f"Sampling random state = {RANDOM_STATE}")
print(f"Uber observations (n) = {n}")
print(f"Lyft observations (m) = {m}")
print(f"Total observations (N) = {N}")

print("\nMedian Ride Prices:")
print(f"Uber: ${np.median(X):.2f}")
print(f"Lyft: ${np.median(Y):.2f}")

print("\n" + "-" * 65)
print("STEP 1: HYPOTHESIS TEST")
print("-" * 65)

print("H₀: Fₓ = Fᵧ")
print("H₁: Fₓ ≠ Fᵧ")
print("Test type: Two-tailed")

# ------------------------------------------------------------
# STEP 2: COMBINED RANKING
# ------------------------------------------------------------

combined = np.concatenate([X, Y])
ranks = stats.rankdata(combined, method="average")

x_ranks = ranks[:n]
y_ranks = ranks[n:]

print("\n" + "-" * 65)
print("STEP 2: COMBINED RANKING")
print("-" * 65)

print(f"Total observations ranked = {len(ranks)}")

# ------------------------------------------------------------
# STEP 3: WILCOXON RANK-SUM STATISTIC
# ------------------------------------------------------------

W_X = np.sum(x_ranks)

print("\n" + "-" * 65)
print("STEP 3: WILCOXON RANK-SUM STATISTIC")
print("-" * 65)

print(f"Wₓ = ΣRₓ = {W_X:.4f}")

# ------------------------------------------------------------
# STEP 4: EXPECTED VALUE AND STANDARD DEVIATION
# ------------------------------------------------------------

expected_W = n * (N + 1) / 2

# Tie correction
_, tie_counts = np.unique(combined, return_counts=True)
tie_sum = np.sum(tie_counts**3 - tie_counts)

variance_W = (
    n * m / 12
) * (
    (N + 1) - tie_sum / (N * (N - 1))
)

std_W = np.sqrt(variance_W)

print("\n" + "-" * 65)
print("STEP 4: EXPECTED VALUE AND STANDARD DEVIATION")
print("-" * 65)

print(f"E(Wₓ) = {expected_W:.4f}")
print(f"Var(Wₓ) = {variance_W:.4f}")
print(f"σ(Wₓ) = {std_W:.4f}")

# ------------------------------------------------------------
# STEP 5: Z-TEST STATISTIC
# ------------------------------------------------------------

# Continuity correction
if W_X > expected_W:
    correction = 0.5
elif W_X < expected_W:
    correction = -0.5
else:
    correction = 0

Z = (W_X - expected_W - correction) / std_W

print("\n" + "-" * 65)
print("STEP 5: TEST STATISTIC")
print("-" * 65)

print(f"Z = {Z:.6f}")

# ------------------------------------------------------------
# STEP 6: CRITICAL VALUE AND P-VALUE
# ------------------------------------------------------------

z_critical = stats.norm.ppf(1 - alpha / 2)
p_value = 2 * stats.norm.sf(abs(Z))

print("\n" + "-" * 65)
print("STEP 6: CRITICAL VALUE AND P-VALUE")
print("-" * 65)

print(f"Z-critical = ±{z_critical:.6f}")
if p_value < 0.001:
    print("p-value < 0.001")
else:
    print(f"p-value = {p_value:.10f}")
print(f"α = {alpha}")

# ------------------------------------------------------------
# STEP 7: HYPOTHESIS TEST AND DECISION
# ------------------------------------------------------------

print("\n" + "-" * 65)
print("STEP 7: HYPOTHESIS TEST AND DECISION")
print("-" * 65)

if abs(Z) >= z_critical:
    print("Critical value approach: Reject H₀")
else:
    print("Critical value approach: Fail to reject H₀")

if p_value <= alpha:
    print("P-value approach: Reject H₀")
else:
    print("P-value approach: Fail to reject H₀")

# ------------------------------------------------------------
# FINAL CONCLUSION
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FINAL CONCLUSION")
print("=" * 65)

if p_value <= alpha:
    print("Reject H₀")
    print("The Uber and Lyft fare distributions differ significantly.")
else:
    print("Fail to reject H₀")
    print("There is insufficient evidence of a significant")
    print("difference in the Uber and Lyft fare distributions.")

print("=" * 65)

# ------------------------------------------------------------
# BOX PLOT
# ------------------------------------------------------------

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
PLOT_PATH = RESULTS_DIR / "wilcoxon_rank_sum.png"

plt.figure(figsize=(8, 6))
plt.boxplot([X, Y], tick_labels=["Uber", "Lyft"])
plt.ylabel("Price ($)")
plt.title("Ride Prices by Cab Type")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=300)
print(f"\nBox plot saved to: {PLOT_PATH}", flush=True)
plt.show()
