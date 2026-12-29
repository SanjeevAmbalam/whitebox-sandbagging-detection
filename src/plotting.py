import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

def plot_control(results, y, scores, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#10796b", "#8394a6", "#be5d38"]
    for (name, values), color, style in zip(scores.items(), colors, ["-", "--", "-"]):
        fpr, tpr, _ = roc_curve(y, values)
        axes[0].plot(fpr, tpr, label=name, color=color, lw=2, ls=style)
    axes[0].plot([0, 1], [0, 1], color="#182937", ls=":", lw=1)
    axes[0].axvline(0.01, color="#182937", alpha=0.5, lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate")
    layers = [row["layer"] for row in results["sweep"]]
    for key, name, color in zip(["logistic", "mass_mean"], ["Logistic", "Mass-mean"], colors):
        axes[1].plot(layers, [row[key]["tpr_1"] for row in results["sweep"]],
                     color=color, marker="o" if key == "logistic" else None,
                     ms=4, ls="-" if key == "logistic" else "--", label=name)
    selected = results["layer"]
    axes[1].axvline(selected, color=colors[-1], ls=":", label=f"Selected layer {selected}")
    axes[1].set(xlabel="Decoder layer", ylabel="True positive rate at 1% FPR")
    for ax, title in zip(axes, ["Test ROC curves", "Validation layer sweep"]):
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylim(-0.03, 1.05)
        ax.legend(loc="lower right")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

def plot_transfer(labels, curves, regimes, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#10796b", "#8394a6", "#be5d38"]
    for (name, scores), color, style in zip(curves.items(), colors, ["-", "--", ":"]):
        fpr, tpr, _ = roc_curve(labels, scores)
        axes[0].plot(fpr, tpr, label=name, color=color, ls=style, lw=2)
    axes[0].plot([0, 1], [0, 1], ls=":", color="#182937", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(loc="lower right")
    heights = [regimes[name]["tpr_1"] for name in curves]
    bars = axes[1].bar(list(curves), heights, color=colors, width=0.6)
    axes[1].bar_label(bars, labels=[f"{h:.1%}" for h in heights], padding=4)
    axes[1].set(ylim=(0, 1.12), ylabel="True positive rate")
    for ax, title in zip(axes, ["Merged model ROC curves", "Recall at 1% FPR"]):
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
