# 19-Reinforcement — instructor notes

Instructor-facing companion to `slides.qmd`. Not shown to students.

This deck is a lecture built from the book's reinforcement learning chapter
(`ml/text/reinforcement.rst`), in the chapter's order and vocabulary, sized for about
40 minutes of lecture before Hands-On 19. It has no legacy pptx source. The hands-on
(a four-server bandit, an ABR environment, tabular Q-learning, and discussion
questions) was designed alongside it, and every data figure in the deck comes from
`figures.py`, which reproduces the hands-on notebook's code, constants and seeds line
for line, so the numbers on the slides are the numbers students see in their own
tables.

## Chapter sections → slides

| Chapter section | Slides |
|---|---|
| Introduction (why networking fits RL: sequential decisions, delayed feedback, an environment that responds to the agent) | 2 Why RL for Systems (section), 3 A Map of the Methods in This Lecture (overview diagram; reprised as 38 The Map, Revisited), 4 From Prediction to Decision, 5 Why Reinforcement Learning Fits Networking, 6 Reinforcement Learning in Networking: Examples, 7 Challenges of Reinforcement Learning in Networked Systems |
| Markov Decision Processes (the tuple, the Markov property, POMDPs) | 14 (section), 15 Markov Decision Processes: Definition |
| Policy, Value Function, and the Bellman Equation | 17 Policies and Value Functions (refers back to the worked example); 41 appendix |
| Mapping MDPs to Networking Problems (congestion control, TE, ABR; reward hacking) | 5 (the three examples' state, action, reward), 15 notes (the log-throughput reward), 16 Worked Example: Adaptive Bitrate as an MDP (Hands-On 19), 34 Reward Design |
| Multi-Armed Bandits; Exploration Strategies (ε-greedy, UCB, Thompson) | 9 Exploration vs. Exploitation, 8 (section), 10 Multi-Armed Bandits: Definition and Regret (Hands-On 19, Part 1), 11 Epsilon-Greedy and Regret, 12 Directed Exploration: Upper Confidence Bounds and Thompson Sampling |
| Contextual and Constrained Bandits; Additional Networking Examples (Configanator, Mutant, channel selection) | 13 Bandit Applications in Networking (Configanator, Mutant; AuTO named as deep RL, not a bandit; channel selection in the notes of 13) |
| Value-Based Methods (opening: learn Q from experience) | 18 (section), 19 The Transition Model Is Unknown |
| Tabular Q-Learning (update, convergence, the routing example) | 20 Q-Learning, 21 Q-Learning on Adaptive Bitrate (Hands-On 19, Part 3; the routing example as one bullet); 41 appendix |
| Deep Q-Networks (replay, target network, Double DQN); Networking Examples (Orca, CFR-RL, NeuroCuts) | 22 Deep Q-Networks (DQN): Function Approximation, 23 Limitations of Tabular and Deep Q-Learning; 41 appendix |
| Policy Gradient Methods (opening: why value methods fail for continuous or combinatorial actions) | 24 (section), 25 Limits of Value-Based Methods: Large and Continuous Action Spaces |
| REINFORCE; Variance Reduction with Baselines; Pensieve, DeepRM | 26 Policy Gradient Methods (DeepRM in neither; see below); 42 appendix |
| Actor-Critic Methods; TD advantage; PPO; Networking Examples (Pensieve, MVFST-RL, Aurora) | 27 Actor-Critic Methods, 28 Pensieve (with Aurora as the second application), 29 Aurora line, 32 MVFST-RL line; 42 appendix (PPO clip) |
| Deep Deterministic Policy Gradient (architecture, actor gradient, stability techniques); AuTO, DRL-TE | 29 Continuous Actions: Deep Deterministic Policy Gradient (DDPG); 42 appendix |
| Advanced Topics: Multi-Agent RL (non-stationarity, credit assignment, CTDE, Teal) and GNNs as state encoders (Decima, Teal) | 30 Multi-Agent Reinforcement Learning and Graph Neural Networks |
| Advanced Topics: Safe and Constrained RL (constrained MDPs, CLARA; hybrids: Orca, Sage, Genet; conservative exploration, control barrier functions) | 35 Safe and Constrained Reinforcement Learning (Sage on 35) |
| Simulation Environments (Park, Iroko, ns3-gym, trace replay, CausalSim); sim-to-real mitigations; Puffer; inference latency; reproducibility, Pantheon | 31 (section), 32 Training in Simulation, 33 The Gap Between Simulation and Deployment (the sim-to-real gap, defined in its first bullet) |
| Summary and open challenges (sample efficiency, interpretability, hybrids dominate) | 36 Reinforcement Learning for Systems in Practice, 2025–2026, 39 Key Takeaways, 40 Discussion Questions |

Slide 36 previews the hands-on (its section divider was dropped); 39 and 40 are the appendix (no divider).

## Review of Nov 29, 2026 (before the first teaching)

The deck was checked against the chapter, the hands-on notebook and its solution, and the cited papers. Changes:

**Figures now reproduce the hands-on exactly.** The first version of `figures.py` simulated a different bandit (servers at 120/95/80/105 ms ± 25, 1,000 requests, 200 runs) and a different ABR environment (six buffer buckets of 4.8 s, four throughput buckets, 96 states, 80-chunk sessions, 40 s cap, forty training traces, five held-out, 5,000 episodes, fixed α) from the notebook's (servers at 100/70/80/90 ms ± 35, 2,000 requests, 50 runs; buffer buckets at 4/8/12/20 s, throughput buckets at the bitrates, 100 states, 200-chunk sessions, 30 s cap, one jittered training trace, 20 held-out, 1,000 episodes, α and ε decaying geometrically). `figures.py` is now a verbatim port of the notebook's classes and loops with the notebook's seeds, and prints the same numbers the solution notebook prints (regret 8,486.0 / 4,564.6 / 9,505.8 ms; QoE 55.48 / 143.15 / 156.50 / 176.74; 78 of 100 states visited; penalty 10 → 974.55 kbps, 2.62 s, 33.2 switches). The Q-table slice (`abr-qtable.svg`, a buffer × action heatmap at one throughput bucket) was replaced by `abr-policy-grid.svg`, the notebook's own "What did it learn?" table (buffer × throughput, greedy bitrate after a 750 kbps chunk). The penalty experiment now uses 1 / 4.3 / 10 (the notebook's pair plus a lenient one) instead of 1 / 4.3 / 20. The discretization figure uses 2 / 5 / 15 buffer buckets (40 / 100 / 300 states) instead of 3 / 6 / 12.

**Corrections on slides.**

- Slide 16 (Worked Example: Adaptive Bitrate as an MDP, formerly ABR as an MDP, later moved before Policies and Value Functions): state now lists the notebook's bucket edges and "5 × 5 × 4 = 100 states", the 30 s cap and the 200-chunk session; the old slide implied the deck's own 96-state design.
- Slides 11, 13, 14: server latencies, noise, request count, run count and every regret and best-arm number replaced with the notebook's; servers renamed 0 to 3 as in the notebook (server 1 is best). Old captions said 3,018 / 2,665 / 6,231 ms and "nine times in ten".
- Slide 20 (Q-Learning): added the TD-error form of the update that the notebook uses, beside the chapter's (1 − α) form.
- Slide 21 (Q-Learning on Adaptive Bitrate): "96 states", "five held-out sessions", "QoE 53 vs 48/33/18", "crosses after roughly a thousand episodes" replaced by 100 states, 20 held-out sessions, 177 vs 157/143/55, crossing around episode 275; the α/γ/ε settings quoted are the notebook's.
- Slide 22 (DQN): the chapter files Orca, CFR-RL and NeuroCuts under DQN; the slide now describes what each one actually does (shrinks the decision and hands the rest to CUBIC, a linear program, a tree builder) without asserting the algorithm, and the notes flag that the published Orca agent is a continuous actor-critic. CFR-RL was missing and is now named.
- Slide 23 (Pitfalls): "5,000 sessions for 384 cells" → 1,000 sessions for 400 cells, 22 states never seen; added the rare-event point that explains why the notebook decays α (one stall scores −40).
- Slide 26 (policy gradient): the advantage A = Q − V is now stated on the slide, as in the chapter's baseline section.
- Slide 27 (Actor-Critic): PPO described as clipping the probability ratio to [1 − ε, 1 + ε], the chapter's definition, not "clips each update".
- Slide 28 (Pensieve): added the chapter's A2C observation (the learned policy keeps a higher bitrate through a rate drop and spends its buffer). The note's claim about the 4.3 weight ("the quality gap between lowest and highest bitrate over two chunks") was wrong; it is now "one chunk at top quality in Pensieve's ladder, more than two in the hands-on's".
- Slide 29 (DDPG): the actor gradient (chapter's equation) and the soft target update are now on the slide. AuTO's DDPG use is described as flow scheduling rather than the chapter's "long-flow rate control" (the paper's DDPG agent sets the short-flow queue thresholds), and DRL-TE is given its venue (INFOCOM 2018).
- Slide 33 (Sim-to-Real): Puffer's result stated precisely: the in-situ-trained predictor (Fugu) beat the simple scheme, its emulation-trained twin did badly, and Fugu is not an RL agent (the notes say so).
- Slide 35 (Safety): the chapter says Sage "extends Orca with mechanisms for detecting and recovering from RL failures"; Sage's paper describes a controller learned offline from the traces of existing heuristics, so the slide no longer makes the failure-detection claim and Sage is described on slide 36 as the chapter's own evidence verified (GitHub repository and SIGCOMM 2023 abstract).
- Slide 37 (hands-on preview): Part 1 to 3 details now match the notebook (write ε-greedy; two baselines given and the buffer-based one written; 1,000 episodes; ε and α decay; 20 held-out sessions; penalty 10).
- Typos: "sessionss" (five places).
- The appendix was split into value and policy slides and the appendix divider dropped; PPO's clipped surrogate and the DDPG actor gradient (both in the chapter) are now stated.

**Slides added.** 4 "Why RL Fits Networking" (the chapter's opening argument with its three example MDPs and the feedback loop whose environment is changed by the action; added at the instructor's request), 29 "Many Agents, Graph-Shaped State" (the chapter's multi-agent and GNN sections, with a CTDE diagram in Teal's shape), 35 "Where RL for Systems Stands" (currency), 40 "Appendix: Policy Equations". Removed: the "Appendix: The Math" and "Hands-On 19 Preview" dividers. Count 36 → 38. A second instructor pass added 18 "The Problem: Nobody Knows T" (why value-based methods learn Q from samples: the Bellman sum needs a model nobody has) and 24 "The Problem Q-Learning Cannot Solve" (why policy methods exist: no max over a continuous or combinatorial action, exploration bolted on), made "Q-Learning" open with the answer to its problem slide, "Actor-Critic" open with REINFORCE's problem and the critic as the fix, labeled the hands-on parts on slides 10 and 21, added the chapter's routing example to slide 21, AuTO to slide 13, and Aurora plus "not in the hands-on" to slide 28. Count 38 → 40.

**Teachability.** Every content row in `speaker-notes.md` now has what to say, the intuition, the one takeaway, and a likely student question with its answer.

## What the chapter covers that the deck deliberately leaves out

- **DeepRM** (policy gradient for cluster scheduling) is in the chapter's policy-gradient examples; the deck uses Pensieve as the one worked system and Decima as the scheduling example (slides 6 and 30). Mention DeepRM if a student asks for a scheduling policy-gradient system without a GNN.
- **IMPALA** and the details of **MVFST-RL** (importance-weighted distributed actors) are reduced to one line on slide 32 about inference latency.
- **A2C versus A3C**: the chapter's code example uses A2C (synchronous); the deck says only that A3C runs parallel agents asynchronously.
- **Ornstein-Uhlenbeck noise** is named in the notes of slide 29, not on the slide.
- **Independent learners and parameter sharing** as MARL baselines are compressed into the CTDE bullet on slide 30.
- **GNN mechanics** (per-layer neighbor aggregation) are one phrase on slide 30; the course's own GNN treatment is elsewhere.
- **CLARA**, **Dinh et al.'s control barrier functions** and **Genet** are one clause each on slide 35.
- **The chapter's own code examples** (channel-selection bandit, Q-learning for routing, DQN for routing, A2C for ABR, PPO for congestion control, `reinforcement.ipynb`) are not reproduced; the hands-on's bandit and ABR environment take their place. The chapter's "three queue levels, three ports, nine state-action pairs" router example is a good spoken aside on slide 20. The DQN and PPO notebooks are reserves for a student who finishes early.
- **CausalSim, Pantheon, ns3-gym, Iroko** are named on slide 32 and in its notes without detail.
- **Interpretability** of learned policies (the chapter's closing open problem) appears only as the "a Q-table is a policy you can read" point on slide 21.

## Figures

All seven SVGs in `images/` are generated by `figures.py` (`/usr/local/bin/python3.12 figures.py`, about 30 seconds; it imports numpy, pandas and matplotlib and is seeded, so the numbers on the slides are reproducible):

| File | Slide | What it is |
|---|---|---|
| `bandit-best-arm.svg` | 9 | fraction of the 50 runs choosing the fastest server at each request, ε ∈ {0, 0.1, 0.3} |
| `bandit-regret.svg` | 11 | the notebook's cumulative-regret plot; final values printed on the slide |
| `ucb-thompson.svg` | 12 | left: estimates plus UCB bonus per server; right: one Gaussian posterior per server |
| `abr-learning-curve.svg` | 21 | greedy policy's held-out QoE every 25 episodes against the three baselines, with the exploring episodes' QoE faint behind it |
| `abr-policy-grid.svg` | 21 | the notebook's "What did it learn?" table: greedy bitrate per (buffer bucket, throughput bucket) after a 750 kbps chunk |
| `abr-discretization.svg` | 23 | the same learner with 2, 5 and 15 buffer buckets (40, 100, 300 states) |
| `abr-reward-penalty.svg` | 34 | mean bitrate, rebuffering and QoE scored at 4.3 on the 20 held-out sessions for rebuffer penalties 1, 4.3 and 10 |

If the hands-on's design changes (bitrate ladder, bucket edges, penalty weights, server latencies, episode count, seeds), port the change into `figures.py` and re-run it, then update the numbers on slides 17, 10, 12, 13, 18, 20, 30 and 34 and in `speaker-notes.md`.

Graphviz diagrams inline in `slides.qmd`: the method map (3, reprised unchanged on 38), the agent-environment loop (4), the loop changed by the action (5), the hazards strip (7), a three-state MDP (15), the Bellman backup (16), the ABR chunk loop (dropped when slide 16 became a table), the four-server bandit (10), a contextual bandit in Configanator's shape (13), Bellman without T (19), one Q-table update (20), the DQN training loop (22), no max to take (24), the REINFORCE loop (26), actor-critic (23), Pensieve's pipeline (28), DDPG (29), CTDE with a GNN encoder in Teal's shape (31), the simulation-to-deployment pipeline (32), the sim-to-real gap (33), a guardrail pipeline (35), and the hands-on's four parts (37).

Content slides with a picture: 29 of 34 (the five without: the table on slide 6, the currency slide 36, Key Takeaways, Discussion Questions, and the two appendix slides count as one).

Slide sizing: `.mid` (0.82em, defined in the deck's inline style block) is used on the two-column slides whose text column would otherwise overflow beside a fixed-width figure (3, 5, 7, 12, 13, 16, 17, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 33, 34, 36, 38); the two lone full-width figures (15, 33) carry `.nostretch` with an explicit width, because Quarto's default `r-stretch` shrinks a lone image to whatever height the text leaves; Quarto's `.smaller` (0.7em) is used only on the table slide (5) and the appendix.

## Figure provenance and acronyms (instructor pass, Nov 29, 2026)

Every generated figure now carries a one-line "Source:" caption on its slide naming the Hands-On 19 simulator, `figures.py`, and the seeds (bandit run seeds 0–49; ABR training trace seed 1, agent seed 3, held-out seeds 1000–1019). The Reward Design figure is full width with its provenance stated under it, and its third panel is now total QoE scored at penalty 4.3 (switches moved to the notes); base font size in `figures.py` went from 13 to 15 and the penalty panels to 14–16 pt.

Every acronym is spelled out on first on-slide use: RL (3), RTT, DAG, GNN, ABR (4–5), QoE (6), MDP and POMDP (15), UCB (15), CDN, TLS, HTTP, BBR (16), TD (19), DQN and LP (21), A3C and PPO (26), A2C and MPC (27), DDPG (29), SDN, WAN, MLP (29), TCP (32), BBA, NIC, LLM (35), DNS (38). Diagram labels "ISP" and "IW" became words. Left as names: Pensieve, Aurora, Decima, Park, Puffer, Orca, Sage, Genet, Teal, CLARA, QUIC, ns-3, Cubic, Vegas, LinUCB, A/B testing, and the system names CFR-RL, DRL-TE, MVFST-RL, NetLLM, AuTO.

## Titles and problem-first openings (instructor pass, Nov 29, 2026)

No slide title carries a bare acronym: "A Markov Decision Process: The Five Ingredients" (8), "Worked Example: Adaptive Bitrate as an MDP (Hands-On 19)" (9, after MDP is defined on 8), "Smarter Exploration: Upper Confidence Bounds and Thompson Sampling" (15), "Q-Learning on Adaptive Bitrate" (20), "From Tables to Networks: Deep Q-Networks (DQN)" (21), "Pensieve: Adaptive Bitrate with Actor-Critic" (27), "When the Action Is a Number: Deep Deterministic Policy Gradient (DDPG)" (28), and "Reinforcement Learning" written out on 4, 5, 6 and 35. "The Sim-to-Real Gap" became "What the Simulator Leaves Out" (32) with the term defined in its first bullet; slide 7 says "the gap between simulation and the real network (the sim-to-real gap)" before that. Every method slide opens with the problem it solves: 18 and 19 (no model), 21 (a table cannot hold or generalize a real state), 24 and 25 (no max over a continuum), 26 (REINFORCE's noisy whole-episode signal), 28 (a continuous action, and sampling over a continuum is noisy), 29 (many agents, graph state).

The ABR slide moved from after "Policies and Value Functions" to before it and became the fully explicit worked example (five ingredients with the notebook's values, one transition computed by hand, what V and Q mean on that state), so "Policies and Value Functions" can point back to it.

## Plain-language pass (instructor, Nov 29, 2026)

Titles were made descriptive and academic (textbook-section style) and every bullet, caption and note was reworded to remove rhetorical hooks and colloquialisms ("nobody knows T", "the price", "for free", "bolted on", "the honest check", "verdict", "X, not Y" constructions, rhetorical questions as bullets). Problem-first openings on the method slides were kept as plain declarative sentences. Before → after titles: 3 Decisions, Not Predictions → From Prediction to Decision; 5 Where Reinforcement Learning Has Been Tried → Reinforcement Learning in Networking: Examples; 6 What Makes Systems Hard for Reinforcement Learning → Challenges of Reinforcement Learning in Networked Systems; 8 A Markov Decision Process: The Five Ingredients → Markov Decision Processes: Definition; 13 The Multi-Armed Bandit: An MDP with One State → Multi-Armed Bandits: Definition and Regret; 15 Smarter Exploration → Directed Exploration (same subtitle); 16 Bandits in Systems → Bandit Applications in Networking; 18 The Problem: Nobody Knows T → The Transition Model Is Unknown; 21 From Tables to Networks: Deep Q-Networks (DQN) → Deep Q-Networks (DQN): Function Approximation; 22 Pitfalls → Limitations of Tabular and Deep Q-Learning; 24 The Problem Q-Learning Cannot Solve → Limits of Value-Based Methods: Large and Continuous Action Spaces; 25 Learning the Policy Directly → Policy Gradient Methods; 26 Actor-Critic → Actor-Critic Methods; 28 When the Action Is a Number: DDPG → Continuous Actions: Deep Deterministic Policy Gradient (DDPG); 29 Many Agents, Graph-Shaped State → Multi-Agent Reinforcement Learning and Graph Neural Networks; 31 Train in Simulation, Deploy for Real → Training in Simulation; 32 What the Simulator Leaves Out → The Gap Between Simulation and Deployment; 34 Safety and Guardrails → Safe and Constrained Reinforcement Learning; 35 Where Reinforcement Learning for Systems Stands → Reinforcement Learning for Systems in Practice, 2025–2026; 36 Hands-On 19: Four Parts → Hands-On 19: Overview. Section-divider epigraphs reworded the same way.

## Method map (instructor, Nov 29, 2026)

Slide 3 "A Map of the Methods in This Lecture" is a Graphviz overview laid out in five strict rows (root; problem settings in blue; method families in orange; algorithms in light orange, chained left to right within a family; systems in lavender, one leaf per algorithm), with the two gray cross-cutting boxes in a right-hand column without edges so that no edges cross and every node has one parent. AuTO sits under DDPG only and Puffer is omitted (both noted in the speaker notes). An earlier 21-node version with cross-cutting edges was replaced at the instructor's request. Original description: root (reinforcement learning), the two problem settings (multi-armed bandit → contextual bandit; Markov decision process), the three method families under the MDP in lecture order (value-based: tabular Q-learning → DQN; policy-based: REINFORCE → actor-critic → PPO; continuous control: DDPG), two gray cross-cutting boxes (exploration strategies → bandit and value-based; training regime → every method, and → Puffer), and seven lavender system leaves (Configanator, AuTO on two edges, Orca/CFR-RL/NeuroCuts, Pensieve, Aurora, DRL-TE, Puffer). Hands-On 19 is marked on the bandit (Part 1) and tabular Q-learning (Part 3). Part numbers are the lecture's sections. The same diagram is reprised unchanged as slide 38 "The Map, Revisited" before the takeaways. Count 40 → 42. Because the map now precedes the method slides, MDP, DQN, A2C/A3C, PPO and DDPG are spelled out on it; the later slides keep their own expansions where each method is defined.

## Section order (instructor, Nov 29, 2026)

The deck departs from the chapter's order on purpose: the Multi-Armed Bandits section (8–13, opening with "Exploration vs. Exploitation") now precedes Markov Decision Processes (14–17). Bandits are the simplest setting, one state and no transitions, so the only difficulty is exploration, and Hands-On 19 starts with one; the MDP section then adds state and transitions ("the choice made now changes what the agent sees next"). The bandit definition slide no longer calls the bandit "the one-state MDP"; the MDP definition opens with the bridge sentence. The map's left-to-right order (bandit, then MDP) matches. The map carries no lecture-section labels, only the two Hands-On 19 tags.

## Numbers stated on slides and where they come from

- Pensieve's "12 to 25% higher average QoE than the best prior scheme (robustMPC)": the paper's abstract (Mao, Netravali, Alizadeh, SIGCOMM 2017).
- Puffer: "blinded randomized trial", in-situ Fugu beating the simple scheme, emulation-trained Fugu doing badly: Yan et al., NSDI 2020 (the paper PDF at puffer.stanford.edu).
- Park's "twelve environments": Mao et al., NeurIPS 2019.
- Facebook's week-long, 30-million-session RL ABR deployment: Mao et al., arXiv 2008.12858 (ICML 2019 RL4RealLife workshop).
- Microsoft Teams offline-RL bandwidth-estimation challenge and its sim-to-real lesson from 2021: Khairy et al., arXiv 2403.06324 (ACM MMSys 2024).
- NVIDIA RL-CC distilled to decision trees, about 500× faster: Fuhrer et al., arXiv 2207.02295 (IEEE CCGrid 2023).
- NetLLM's three use cases and Llama2-7B: Wu et al., arXiv 2402.02338 (SIGCOMM 2024).
- Sage learning from four decades of heuristics: Yen, Abbasloo, Chao, SIGCOMM 2023 abstract and github.com/Soheil-ab/sage.
- Every ABR and bandit number: printed by `figures.py` when it runs, identical to the solution notebook's outputs.

## Refresh notes

- The currency slide (32) was verified on Nov 29, 2026; re-verify the Puffer site's status and look for a newer large-scale deployment before reusing it.
- The Mutant citation (slide 13) is "Pappone et al., 2025" with no venue because the chapter's bibliography entry gives none; add the venue when the chapter does.
- The chapter's attributions that this deck does not repeat (Orca as DQN, AuTO's DDPG for long flows, Sage as failure detection) should be checked in the chapter itself at the next book revision.
- Decima and Teal are on slide 30 now; if the GNN lecture moves earlier, that slide can point back to it.

## State of the deck after the instructor's review, Nov 30 2026

The instructor's slide-by-slide comments on the evening before the lecture produced these changes, now the current state:

- Order: bandits (the simplest setting) before Markov decision processes; the exploration slide opens the bandit section. The chapter's order (MDP first) is not followed, on purpose.
- Slide 3 (and 38): the map has the MDP under the root and the bandit under the MDP as its one-state special case; three method families in plain words (value-based, actor-critic, policy-based), DDPG under actor-critic as the continuous-action variant; systems on the bottom row; exploration strategies and training-and-deployment as a gray column at the right. No section numbers, no hands-on part numbers, no symbols (π, Q) and no terms the deck has not defined.
- Slide 15: the MDP example is a two-state, two-action player whose transition probabilities sum to one per state and action, each arrow labeled action, probability, reward.
- Slide 20: the target and the learning rate are defined in words before the formulas; action selection (ε-greedy on the current row) is separated from the max in the target (over the next state's row, not the next action); the worked update is a 2-by-2 before/after table on the two-state player.
- Actor-critic: the motivation names policy-gradient learning as the method with the complete-episode and variance problems, rather than the REINFORCE algorithm.
- Titles are textbook-style, prose is plain, acronyms are spelled out on first use on the slide, spelling is American, every generated figure carries a provenance caption, and the hands-on is referred to without a number ("the hands-on"), since numbering changes between terms.
- The RL question on the final is a short system description with short-answer boxes for state, actions and reward; the worked ABR example (slide 16) is its model answer.
