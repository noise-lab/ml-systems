"""Redraw Tran et al. (IMC 2026) Table 6, multi-flow setting, as absolute values.
Table 6 reports baselines (no mitigation) and changes; EMD changes are negated
in the paper, so EMD_after = baseline - (reported value)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Helvetica", "font.size": 12, "svg.fonttype": "none"})

labels = ["None", "Const.", "Pseudo.", "Prefix", "DP\nε=0.1", "DP\nε=1"]
colors = ["#8a8986", "#2a78d6", "#2a78d6", "#2a78d6", "#eb6834", "#eb6834"]
base = dict(mia=.81, ext=.66, emd=.10, prec=.94, rec=.18, acc=.64)
delta = {  # CA, PS, PP, DP 0.1, DP 1 (Table 6, multi-flow rows)
    "mia":  [-.23, -.44, -.37, -.06, -.06],
    "ext":  [-.66, -.66, -.66, -.06, -.14],
    "emd":  [-(-.01), -0.0, -(+.01), -(-.11), -(-.08)],  # un-negate
    "prec": [-.94, -.94, -.94, +.02, -.01],
    "rec":  [-.18, -.18, -.18, +.01, 0.0],
    "acc":  [-.03, -.04, -.01, -.08, -.08],
}
panels = [
    ("mia",  "Membership inference", "true positive rate at ≤1% false positives", "lower = more private"),
    ("ext",  "Data extraction", "fraction of outputs with ≥10 copied tokens", "lower = more private"),
    ("prec", "Source-IP precision", "fraction of generated IPs that are real", "lower = more private"),
    ("rec",  "Source-IP recall", "fraction of training IPs reproduced in output", "lower = more private"),
    ("emd",  "Fingerprinting-field distance", "normalized EMD of TTL, IP ID, ToS, …", "higher = more private"),
    ("acc",  "Downstream accuracy", "train on synthetic, test on real", "higher = more useful"),
]
fig, axes = plt.subplots(2, 3, figsize=(17, 7.2), sharey=True)
fig.subplots_adjust(left=0.04, right=0.99, top=0.82, bottom=0.09, wspace=0.1, hspace=0.8)
for ax, (k, title, unit, direction) in zip(axes.flat, panels):
    vals = [base[k]] + [round(base[k] + d, 2) for d in delta[k]]
    xs = range(len(vals))
    ax.bar(xs, vals, color=colors, width=0.72, edgecolor="white", linewidth=2)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color="#333333")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(list(xs), labels, fontsize=11)
    ax.set_title(title, fontsize=15, fontweight="semibold", loc="left", color="#111111", pad=36)
    ax.text(0, 1.04, f"{unit}\n{direction}", transform=ax.transAxes, fontsize=11, color="#52514e", va="bottom", linespacing=1.3)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999999"); ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#52514e", length=0)
    ax.yaxis.grid(True, color="#e6e6e3", linewidth=0.8); ax.set_axisbelow(True)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color="#8a8986", label="No mitigation"),
                    Patch(color="#2a78d6", label="Anonymize IP and MAC addresses"),
                    Patch(color="#eb6834", label="DP noise on header fields (budget ε)")],
           loc="upper center", ncol=3, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, 1.01))
fig.savefig("images/mitigation-chart.png", dpi=200, bbox_inches="tight")
fig.savefig("/private/tmp/claude-501/-Users-feamster/e31458ed-4a5d-4925-9560-d3d30f36eca4/scratchpad/mitigation.png", dpi=90, bbox_inches="tight")
