import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import studentized_range

# =====================================================
# READ DATA
# =====================================================

file_path = "RCBD_Example_Data.xlsx"   # Excel data file
df = pd.read_excel(file_path)

rep_col = "Replicate"
treat_col = "Treatment"
trait_cols = df.columns[2:]

df[rep_col] = df[rep_col].astype("category")
df[treat_col] = df[treat_col].astype("category")

# =====================================================
# RCBD ANOVA FUNCTION (SPACE-SAFE)
# =====================================================

def rcbd_anova(data, trait):
    formula = f'Q("{trait}") ~ C(Q("{treat_col}")) + C(Q("{rep_col}"))'

    model = smf.ols(formula, data=data).fit()
    anova = sm.stats.anova_lm(model, typ=2)

    mse = anova.loc["Residual", "sum_sq"] / anova.loc["Residual", "df"]
    df_error = anova.loc["Residual", "df"]

    return anova, mse, df_error

# =====================================================
# DMRT FUNCTION
# =====================================================

def dmrt_rcbd(data, trait, mse, df_error, alpha=0.05):
    means = (
        data.groupby(treat_col)[trait]
        .mean()
        .sort_values(ascending=False)
    )

    treatments = means.index.tolist()
    mean_vals = means.values
    k = len(means)

    n_rep = data.groupby(treat_col)[trait].count().iloc[0]
    se = np.sqrt(mse / n_rep)

    sig = np.ones((k, k))

    for i in range(k):
        for j in range(i + 1, k):
            r = j - i + 1
            q = studentized_range.ppf(1 - alpha, r, df_error)
            d_crit = q * se
            diff = abs(mean_vals[i] - mean_vals[j])

            if diff > d_crit:
                sig[i, j] = sig[j, i] = 0

    letters = {}
    current_letter = "a"

    for i, trt in enumerate(treatments):
        if trt not in letters:
            letters[trt] = current_letter
            for j in range(i + 1, k):
                if sig[i, j] == 1:
                    letters[treatments[j]] = (
                        letters.get(treatments[j], "") + current_letter
                    )
            current_letter = chr(ord(current_letter) + 1)

    return letters

# =====================================================
# PLOTTING FUNCTION (SAVE JPG, SPACE-SAFE)
# =====================================================

def plot_trait(data, trait, letters):
    stats = data.groupby(treat_col)[trait].agg(
        mean="mean",
        std="std",
        n="count"
    )

    stats["se"] = stats["std"] / np.sqrt(stats["n"])

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(
        stats.index,
        stats["mean"],
        yerr=stats["se"],
        capsize=5
    )

    ax.set_xlabel("Treatment")
    ax.set_ylabel(trait)
    ax.set_title(f"{trait} (RCBD + DMRT)")
    ax.set_xticklabels(stats.index, rotation=45, ha="right")

    for i, trt in enumerate(stats.index):
        ax.text(
            i,
            stats.loc[trt, "mean"] + stats.loc[trt, "se"] * 1.3,
            letters[trt],
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold"
        )

    plt.tight_layout()

    safe_trait = trait.replace(" ", "_")
    file_name = f"{safe_trait}_RCBD_DMRT.jpg"

    plt.savefig(file_name, dpi=300, bbox_inches="tight")
    #plt.show()

# =====================================================
# ANALYSIS LOOP + EXPORT ANOVA TABLES
# =====================================================

anova_output_file = "RCBD_ANOVA_Results.xlsx"

with pd.ExcelWriter(anova_output_file, engine="openpyxl") as writer:

    for trait in trait_cols:
        print("\n" + "=" * 70)
        print(f"Trait: {trait}")

        anova, mse, df_error = rcbd_anova(df, trait)

        print("\nANOVA (RCBD):")
        print(anova)

        anova.to_excel(
            writer,
            sheet_name=trait[:31]
        )

        letters = dmrt_rcbd(df, trait, mse, df_error)
        plot_trait(df, trait, letters)

print("\nAll analyses completed successfully.")
print(f"ANOVA tables saved to: {anova_output_file}")
print("Plots saved as JPG files in the working directory.")
