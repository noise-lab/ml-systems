#!/usr/bin/env python3
"""Generated figures for the 19-Reinforcement deck (run with a Python that has
numpy and matplotlib: /usr/local/bin/python3.12 figures.py). Writes SVGs to
images/. Every figure comes from a simulation in this file that reproduces the
Hands-On 19 notebook (docs/notebooks/19-Reinforcement-Clean.ipynb) line for
line: the same four servers, the same trace generator, the same ABREnv, the same
baselines, the same training schedule and seeds. The numbers printed here are
therefore the numbers students see in the notebook's own tables, and the
slides quote them.

  bandit-regret.svg          cumulative regret of epsilon-greedy over the hands-on's
                             four servers, epsilon in {0, 0.1, 0.3}, 2,000 requests,
                             mean of 50 runs (the notebook's Part 1 plot)
  bandit-best-arm.svg        fraction of runs choosing the truly fastest server at
                             each request; pure greedy plateaus (it never retries
                             a server it underestimated)
  ucb-thompson.svg           UCB: estimate plus confidence bonus per server;
                             Thompson: one posterior per server
  abr-learning-curve.svg     the notebook's Part 3 learner, greedy policy evaluated
                             on the 20 held-out sessions every 25 episodes, against
                             the three baselines
  abr-policy-grid.svg        the notebook's "What did it learn?" table as a picture:
                             greedy bitrate per (buffer bucket, throughput bucket)
                             after a 750 kbps chunk
  abr-discretization.svg     the same learner with 2, 5 and 15 buffer buckets
  abr-reward-penalty.svg     what the learned policy does when the rebuffer
                             penalty changes (1, 4.3, 10): mean bitrate, rebuffer
                             seconds, and QoE scored at 4.3 on the held-out sessions;
                             the 4.3 and 10 bars are the notebook's own Part 3 experiment

Hands-on constants (do not change here without changing the notebook): bitrates
300/750/1200/1850 kbps, 4-second chunks, 200-chunk sessions, 30 s buffer cap,
buffer buckets at 4/8/12/20 s, throughput buckets at the bitrate levels, reward =
bitrate (Mbps) - 4.3 x rebuffer seconds - 1 x |bitrate change| (Pensieve's
linear QoE), one training trace with 10% log-normal jitter, 20 held-out traces,
1,000 episodes, gamma 0.9, alpha 0.3 -> 0.01 and epsilon 1 -> 0.05 decaying
geometrically over the first 80% of training.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams.update({
    "svg.fonttype": "none",
    "font.family": "Helvetica",
    "font.size": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT = Path(__file__).parent / "images"
GREY = "#555555"
BLUE = "#2b6cb0"
ORANGE = "#c05621"
GREEN = "#2f855a"
PURPLE = "#6b46c1"
LIGHT = "#bbbbbb"

SEED = 0   # the notebook's SEED


# ----------------------------------------------------------------------------
# Part 1: bandits over four servers (verbatim from the notebook)
# ----------------------------------------------------------------------------
class ServerBandit:
    def __init__(self, latency_means, latency_std, rng):
        self.means = np.asarray(latency_means, dtype=float)
        self.std = float(latency_std)
        self.rng = rng
        self.n_arms = len(self.means)

    def pull(self, arm):
        latency = max(1.0, self.rng.normal(self.means[arm], self.std))
        return -latency

    def regret_of(self, arm):
        return self.means[arm] - self.means.min()


LATENCY_MEANS = [100.0, 70.0, 80.0, 90.0]   # ms; server 1 is best
LATENCY_STD = 35.0
SERVER_NAMES = ["server 0", "server 1", "server 2", "server 3"]
EPSILONS = [0.0, 0.1, 0.3]
N_RUNS = 50
STEPS = 2000


def select_action(Q, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(Q)))
    return int(np.argmax(Q))


def run_bandit(epsilon, steps=STEPS, seed=0):
    """One run; returns cumulative regret per step, the 'chose the best server'
    indicator per step, and the final estimates."""
    rng = np.random.default_rng(seed)
    bandit = ServerBandit(LATENCY_MEANS, LATENCY_STD, rng)
    Q = np.zeros(bandit.n_arms)
    N = np.zeros(bandit.n_arms)
    regret = np.zeros(steps)
    best = np.zeros(steps)
    total = 0.0
    best_arm = int(np.argmin(LATENCY_MEANS))
    for t in range(steps):
        a = select_action(Q, epsilon, rng)
        r = bandit.pull(a)
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        total += bandit.regret_of(a)
        regret[t] = total
        best[t] = a == best_arm
    return regret, best, Q


def bandit_figures():
    styles = {0.0: (ORANGE, "ε = 0 (pure greedy)"), 0.1: (BLUE, "ε = 0.1"), 0.3: (GREEN, "ε = 0.3")}
    curves = {}
    for eps in EPSILONS:
        runs = [run_bandit(eps, STEPS, seed=s) for s in range(N_RUNS)]
        mean_regret = np.mean([r for r, _, _ in runs], axis=0)
        best_frac = np.mean([b for _, b, _ in runs], axis=0)
        found_best = np.mean([np.argmax(Q) == np.argmin(LATENCY_MEANS) for _, _, Q in runs])
        curves[eps] = (mean_regret, best_frac, found_best)
        print(f"eps={eps}: regret after {STEPS} steps = {mean_regret[-1]:.1f} ms; "
              f"runs ending up preferring the best server = {found_best:.2f}; "
              f"best-server rate over the last 200 requests = {best_frac[-200:].mean():.2f}")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for eps in EPSILONS:
        color, label = styles[eps]
        reg = curves[eps][0]
        ax.plot(reg, color=color, lw=2.2, label=label)
        ax.annotate(f"{reg[-1]:,.0f} ms", (STEPS - 1, reg[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=11, color=GREY)
    ax.set_xlabel("request number")
    ax.set_ylabel("cumulative regret (ms of extra latency)")
    ax.set_xlim(0, STEPS * 1.14)
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    ax.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(OUT / "bandit-regret.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    k = 50
    kern = np.ones(k) / k
    for eps in EPSILONS:
        color, label = styles[eps]
        sm = np.convolve(curves[eps][1], kern, mode="valid")
        ax.plot(np.arange(k - 1, STEPS), sm, color=color, lw=2.2, label=label)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("request number")
    ax.set_ylabel("fraction of runs choosing the fastest server")
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    ax.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(OUT / "bandit-best-arm.svg")
    plt.close(fig)


def ucb_thompson_figure(t=60):
    rng = np.random.default_rng(7)
    means = np.array(LATENCY_MEANS)
    n = np.array([10, 30, 15, 5])                 # pulls so far, per server
    est = -(means + LATENCY_STD / np.sqrt(n) * rng.standard_normal(4))
    c = 2.0 * LATENCY_STD
    bonus = c * np.sqrt(np.log(t) / n)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.0))
    x = np.arange(4)
    ax1.bar(x, est, color=[LIGHT] * 4, width=0.55, edgecolor=GREY)
    ax1.errorbar(x, est, yerr=[np.zeros(4), bonus], fmt="none", ecolor=PURPLE, elinewidth=2.4, capsize=8)
    for i in range(4):
        ax1.text(x[i], est[i] + bonus[i] + 3, f"n = {n[i]}", ha="center", fontsize=11, color=GREY)
    pick = int(np.argmax(est + bonus))
    ax1.scatter([pick], [est[pick] + bonus[pick] + 12], marker="v", s=120, color=PURPLE, zorder=3)
    ax1.text(pick + 0.42, est[pick] + bonus[pick] + 12, "UCB picks this", ha="left", va="center", fontsize=11, color=PURPLE)
    ax1.set_xticks(x, SERVER_NAMES)
    ax1.set_ylabel("estimated reward (−latency, ms)")
    ax1.set_ylim(-150, 0)
    ax1.set_title("UCB: estimate + bonus for uncertainty", fontsize=13, color=GREY)
    ax1.grid(True, axis="y", color="#eeeeee")

    grid = np.linspace(-160, -20, 400)
    colors = [BLUE, ORANGE, GREEN, PURPLE]
    for i in range(4):
        sd = LATENCY_STD / np.sqrt(n[i])
        pdf = np.exp(-0.5 * ((grid - est[i]) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        ax2.plot(grid, pdf, color=colors[i], lw=2.2, label=f"{SERVER_NAMES[i]} (n = {n[i]})")
        ax2.fill_between(grid, pdf, color=colors[i], alpha=0.12)
    ax2.set_xlabel("reward (−latency, ms)")
    ax2.set_ylabel("posterior density")
    ax2.set_yticks([])
    ax2.set_title("Thompson: sample one value per server, play the max", fontsize=13, color=GREY)
    ax2.legend(frameon=False, fontsize=11, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "ucb-thompson.svg")
    plt.close(fig)
    print("UCB picks", SERVER_NAMES[pick])


# ----------------------------------------------------------------------------
# Parts 2 and 3: the ABR MDP and tabular Q-learning (verbatim from the notebook)
# ----------------------------------------------------------------------------
BITRATES_KBPS = np.array([300, 750, 1200, 1850])
CHUNK_SECONDS = 4.0
N_CHUNKS = 200


def make_trace(n_chunks, seed, mean_mbps=1.6, theta=0.15, sigma=0.18,
               drop_prob=0.06, drop_factor=0.25):
    rng = np.random.default_rng(seed)
    log_mu = np.log(mean_mbps)
    x = log_mu
    trace = np.empty(n_chunks)
    drop_left = 0
    for i in range(n_chunks):
        x = x + theta * (log_mu - x) + sigma * rng.normal()
        if drop_left == 0 and rng.random() < drop_prob:
            drop_left = int(rng.integers(3, 7))
        value = np.exp(x) * (drop_factor if drop_left > 0 else 1.0)
        if drop_left > 0:
            drop_left -= 1
        trace[i] = np.clip(value, 0.15, 6.0)
    return trace


TRAIN_TRACE = make_trace(N_CHUNKS, seed=1)
EVAL_TRACES = [make_trace(N_CHUNKS, seed=1000 + k) for k in range(20)]


class ABREnv:
    BUFFER_EDGES = np.array([4.0, 8.0, 12.0, 20.0])
    THROUGHPUT_EDGES = BITRATES_KBPS / 1000.0

    def __init__(self, trace, buffer_cap=30.0, rebuf_penalty=4.3, smooth_penalty=1.0,
                 noise=0.0, seed=0, buffer_edges=None):
        self.trace = np.asarray(trace, dtype=float)
        self.buffer_cap = float(buffer_cap)
        self.rebuf_penalty = float(rebuf_penalty)
        self.smooth_penalty = float(smooth_penalty)
        self.noise = float(noise)
        self.rng = np.random.default_rng(seed)
        if buffer_edges is not None:                      # discretisation experiment only
            self.BUFFER_EDGES = np.asarray(buffer_edges, dtype=float)
        self.n_actions = len(BITRATES_KBPS)
        self.n_buffer_buckets = len(self.BUFFER_EDGES) + 1
        self.n_throughput_buckets = len(self.THROUGHPUT_EDGES) + 1
        self.n_states = self.n_buffer_buckets * self.n_throughput_buckets * self.n_actions
        self.reset()

    def _state(self):
        b = int(np.searchsorted(self.BUFFER_EDGES, self.buffer_s, side="right"))
        t = int(np.searchsorted(self.THROUGHPUT_EDGES, self.throughput_mbps, side="right"))
        return (b, t, self.last_action)

    def state_index(self, state):
        b, t, a = state
        return (b * self.n_throughput_buckets + t) * self.n_actions + a

    def reset(self):
        self.chunk = 0
        self.buffer_s = 0.0
        self.last_action = 0
        self.throughput_mbps = float(self.trace[0])
        return self._state()

    def step(self, action):
        action = int(action)
        throughput = float(self.trace[self.chunk])
        if self.noise > 0:
            throughput *= float(np.exp(self.rng.normal(0.0, self.noise)))
        chunk_bits = BITRATES_KBPS[action] * 1000.0 * CHUNK_SECONDS
        download_s = chunk_bits / (throughput * 1e6)
        rebuffer_s = max(0.0, download_s - self.buffer_s)
        self.buffer_s = max(0.0, self.buffer_s - download_s) + CHUNK_SECONDS
        self.buffer_s = min(self.buffer_s, self.buffer_cap)
        quality = BITRATES_KBPS[action] / 1000.0
        prev_quality = BITRATES_KBPS[self.last_action] / 1000.0
        reward = quality - self.rebuf_penalty * rebuffer_s - self.smooth_penalty * abs(quality - prev_quality)
        self.throughput_mbps = throughput
        self.last_action = action
        self.chunk += 1
        done = self.chunk >= len(self.trace)
        info = {"bitrate_kbps": int(BITRATES_KBPS[action]), "rebuffer_s": rebuffer_s, "buffer_s": self.buffer_s}
        return self._state(), reward, done, info


def run_policy(env, policy):
    state = env.reset()
    done = False
    rows = []
    while not done:
        action = policy(state, env)
        state, reward, done, info = env.step(action)
        info["action"] = action
        info["reward"] = reward
        rows.append(info)
    return pd.DataFrame(rows)


def summarize(log):
    switches = int((log["action"].diff().fillna(0) != 0).sum())
    return {"total QoE": log["reward"].sum(), "mean bitrate (kbps)": log["bitrate_kbps"].mean(),
            "rebuffer (s)": log["rebuffer_s"].sum(), "switches": switches}


def evaluate(policy, rebuf_penalty=4.3, traces=None, buffer_edges=None):
    traces = EVAL_TRACES if traces is None else traces
    rows = [summarize(run_policy(ABREnv(t, rebuf_penalty=rebuf_penalty, buffer_edges=buffer_edges), policy))
            for t in traces]
    return pd.DataFrame(rows).mean()


def policy_lowest(state, env):
    return 0


def policy_rate_based(state, env):
    affordable = np.where(BITRATES_KBPS / 1000.0 <= env.throughput_mbps)[0]
    return int(affordable.max()) if len(affordable) else 0


def policy_buffer_based(state, env):
    buffer_s = env.buffer_s
    if buffer_s < 10:
        return 0
    if buffer_s < 16:
        return 1
    if buffer_s < 22:
        return 2
    return 3


def policy_from_q(Q):
    def policy(state, env):
        return int(np.argmax(Q[env.state_index(state)]))
    return policy


def train_q_learning(env, episodes=1000, gamma=0.9, alpha_start=0.3, alpha_end=0.01,
                     eps_start=1.0, eps_end=0.05, seed=0, eval_every=None, buffer_edges=None):
    """The notebook's training loop. `eval_every` adds a held-out evaluation of the
    greedy policy every N episodes; it uses fresh noise-free environments and no
    random draws, so the training trajectory (and the final Q-table) is unchanged."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    eps_decay = (eps_end / eps_start) ** (1.0 / (0.8 * episodes))
    alpha_decay = (alpha_end / alpha_start) ** (1.0 / (0.8 * episodes))
    epsilon, alpha = eps_start, alpha_start
    episode_reward = np.zeros(episodes)
    curve = []
    for ep in range(episodes):
        s = env.state_index(env.reset())
        done = False
        total = 0.0
        while not done:
            a = select_action(Q[s], epsilon, rng)           # epsilon_greedy(Q, s, ...)
            state_next, r, done, _ = env.step(a)
            s_next = env.state_index(state_next)
            Q[s, a] += alpha * (r + gamma * np.max(Q[s_next]) - Q[s, a])   # q_update
            s = s_next
            total += r
        episode_reward[ep] = total
        epsilon = max(eps_end, epsilon * eps_decay)
        alpha = max(alpha_end, alpha * alpha_decay)
        if eval_every and (ep % eval_every == eval_every - 1 or ep == 0):
            curve.append((ep + 1, evaluate(policy_from_q(Q), buffer_edges=buffer_edges)["total QoE"]))
    return Q, episode_reward, np.array(curve)


GAMMA, EPISODES = 0.9, 1000


def abr_figures():
    heuristics = {"fixed lowest": policy_lowest, "rate-based": policy_rate_based, "buffer-based": policy_buffer_based}
    base = {name: evaluate(p) for name, p in heuristics.items()}
    for name, v in base.items():
        print(f"{name}: " + ", ".join(f"{k} {val:.2f}" for k, val in v.items()))

    train_env = ABREnv(TRAIN_TRACE, noise=0.1, seed=SEED)
    Q, learning_curve, curve = train_q_learning(train_env, episodes=EPISODES, gamma=GAMMA, seed=3, eval_every=25)
    visited = (Q != 0).any(axis=1).sum()
    final = evaluate(policy_from_q(Q))
    print(f"Q-learning: " + ", ".join(f"{k} {val:.2f}" for k, val in final.items()))
    print(f"{visited} of {Q.shape[0]} states were visited during training")
    cross = next((ep for ep, v in curve if v > base["buffer-based"]["total QoE"]), None)
    print("greedy policy first beats buffer-based on held-out sessions at episode", cross)

    # learning curve: held-out greedy QoE against the baselines, with the exploring
    # episodes' QoE faint behind it (what the notebook itself plots)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(np.arange(1, EPISODES + 1), pd.Series(learning_curve).rolling(50).mean(), color=LIGHT, lw=1.4,
            label="training episodes (while exploring), 50-episode mean")
    ax.plot(curve[:, 0], curve[:, 1], color=PURPLE, lw=2.2, label="greedy policy on 20 held-out sessions")
    for (name, val), color in zip(base.items(), [GREY, BLUE, GREEN]):
        ax.axhline(val["total QoE"], color=color, lw=1.6, ls="--")
        ax.text(EPISODES * 1.01, val["total QoE"], name, va="center", fontsize=11, color=color)
    ax.set_xlabel("training episodes (one episode = one 200-chunk session)")
    ax.set_ylabel("total QoE per session")
    ax.set_xlim(0, EPISODES * 1.3)
    ax.set_ylim(0, 200)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(OUT / "abr-learning-curve.svg")
    plt.close(fig)

    # the notebook's "What did it learn?" table as a heatmap
    buffer_labels = ["< 4 s", "4–8 s", "8–12 s", "12–20 s", "> 20 s"]
    tp_labels = ["< 300", "300–750", "750–1200", "1200–1850", "> 1850"]
    grid = np.full((5, 5), np.nan)
    for b in range(5):
        for t in range(5):
            row = Q[train_env.state_index((b, t, 1))]
            if row.any():
                grid[b, t] = np.argmax(row)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    cmap = matplotlib.colors.ListedColormap(["#e6e1f4", "#b9a9e0", "#8a6fcc", "#5a3fb0"])
    masked = np.ma.masked_invalid(grid)
    ax.imshow(masked, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto")
    for b in range(5):
        for t in range(5):
            if np.isnan(grid[b, t]):
                ax.text(t, b, "–", ha="center", va="center", fontsize=12, color=GREY)
            else:
                a = int(grid[b, t])
                ax.text(t, b, f"{BITRATES_KBPS[a]}", ha="center", va="center", fontsize=12,
                        color="white" if a >= 2 else GREY, fontweight="bold")
    ax.set_xticks(range(5), tp_labels)
    ax.set_yticks(range(5), buffer_labels)
    ax.set_xlabel("throughput measured on the last download (kbps)")
    ax.set_ylabel("buffer level")
    ax.set_title("Greedy bitrate (kbps) after a 750 kbps chunk; – = never visited", fontsize=11, color=GREY)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "abr-policy-grid.svg")
    plt.close(fig)

    # discretisation: 2, 5 and 15 buffer buckets, everything else identical
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    settings = [([10.0], GREEN, "2 buffer buckets"),
                (None, PURPLE, "5 buffer buckets (the notebook)"),
                (list(np.arange(2.0, 30.0, 2.0)), ORANGE, "15 buffer buckets")]
    for edges, color, label in settings:
        e = ABREnv(TRAIN_TRACE, noise=0.1, seed=SEED, buffer_edges=edges)
        Qd, _, c = train_q_learning(e, episodes=EPISODES, gamma=GAMMA, seed=3, eval_every=25, buffer_edges=edges)
        vis = (Qd != 0).any(axis=1).sum()
        ax.plot(c[:, 0], c[:, 1], color=color, lw=2.0, label=f"{label}, {e.n_states} states")
        print(f"{label}: {e.n_states} states, {vis} visited, final held-out QoE {c[-1, 1]:.1f}")
    ax.axhline(base["buffer-based"]["total QoE"], color=GREY, lw=1.4, ls="--")
    ax.text(10, base["buffer-based"]["total QoE"] + 3, "buffer-based baseline", fontsize=10, color=GREY)
    ax.set_xlabel("training episodes")
    ax.set_ylabel("held-out QoE per session (greedy policy)")
    ax.set_ylim(0, 200)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.grid(True, color="#eeeeee")
    fig.tight_layout()
    fig.savefig(OUT / "abr-discretization.svg")
    plt.close(fig)

    # reward design: change the rebuffer penalty, retrain, compare behaviour on the
    # held-out sessions (the 4.3 and 10 runs are the notebook's own experiment)
    settings = [(1.0, BLUE), (4.3, PURPLE), (10.0, ORANGE)]
    stats = []
    for pen, _ in settings:
        e = ABREnv(TRAIN_TRACE, rebuf_penalty=pen, noise=0.1, seed=SEED)
        Qp, _, _ = train_q_learning(e, episodes=EPISODES, gamma=GAMMA, seed=3)
        res = evaluate(policy_from_q(Qp))        # scored at 4.3 for all three; behaviour is what we plot
        stats.append((res["mean bitrate (kbps)"], res["rebuffer (s)"], res["switches"], res["total QoE"]))
        print(f"rebuffer penalty {pen}: mean bitrate {stats[-1][0]:.0f} kbps, rebuffer {stats[-1][1]:.2f} s, "
              f"switches {stats[-1][2]:.1f}, QoE scored at 4.3 = {stats[-1][3]:.1f}")
    stats = np.array(stats)[:, [0, 1, 3]]          # bitrate, rebuffer, QoE scored at 4.3
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0))
    titles = ["mean bitrate (kbps)", "rebuffering per session (s)", "total QoE, scored at penalty 4.3"]
    for k, (ax, title) in enumerate(zip(axes, titles)):
        x = np.arange(3)
        ax.bar(x, stats[:, k], color=[c for _, c in settings], width=0.6)
        for i in range(3):
            ax.text(x[i], stats[i, k] + stats[:, k].max() * 0.02,
                    f"{stats[i, k]:.0f}" if k != 1 else f"{stats[i, k]:.1f}", ha="center", fontsize=14, color=GREY)
        ax.set_xticks(x, [f"rebuffer\npenalty {p:g}" for p, _ in settings])
        ax.tick_params(labelsize=14)
        ax.set_title(title, fontsize=16, color=GREY)
        ax.set_ylim(0, stats[:, k].max() * 1.22)
        ax.grid(True, axis="y", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(OUT / "abr-reward-penalty.svg")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    bandit_figures()
    ucb_thompson_figure()
    abr_figures()
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
