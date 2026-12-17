# Speaker Script: Generative AI, Synthetic Data, and Privacy

Guest lecture, Noah Apthorpe's security and privacy course, Colgate University (via Zoom), December 2, 2026. 50 minutes.

**How this file is organized.** One section per slide, in deck order (30 slides). Slides with a figure or table have four parts:

- **Experiment:** what was measured, on what, and how (enough to answer "how did they get this number?")
- **How to read it:** axes, colors, units, and which direction is good or bad
- **Takeaway:** the one result to land
- **Say:** narration you can read aloud, in the indented quote block

Other slides have only the **Say** block, plus notes where useful. The same full script is embedded in `slides.qmd` as each slide's speaker notes (reveal.js speaker view, press **S**); the title-slide script appears at the top of slide 2's notes.

**Sources.** All Part 2 numbers come from the published versions: Tran et al., IMC 2026 (not the 2025 submission in the `synthetic-leakage` repo, whose numbers differ), and Chu et al., PoPETs 2026(3). Values read off a plot rather than quoted from the text are marked "about."

**Timing (50 min).** Framing and papers 3 min · Part 1, generative models, 15 min (slides 4–13) · Part 2, privacy, 25 min (slides 14–25) · takeaways and discussion 5 min · questions. If running long, cut slide 8 (GANs) and slide 22 (What Makes Attacks Stronger).

**Vocabulary to keep consistent.**

- **Member:** a trace that was in the model's training set. **Non-member:** one that was not.
- **TPR at FPR ≤ 0.01:** the fraction of real members the attacker catches while wrongly flagging at most 1% of non-members.
- **Extractable:** a generated output contains a run of at least 10 consecutive tokens that appears verbatim in the training data.
- **ε (epsilon):** the differential-privacy budget. Smaller ε means more noise and more privacy.

---

## 1. Title

*Time: 1 min (with slide 2)*

> Thank you, Noah, and thanks everyone for having me. I'm Nick Feamster; I run the NOISE Lab at the University of Chicago, where we work on networking, security, privacy, and machine learning.
>
> Today's lecture has one claim, and I'll spend the hour backing it up: data produced by a generative model is not automatically private. "Synthetic" does not mean "anonymous." And this is not just a philosophical point: you can measure how much a generative model leaks about the data it was trained on, and the answer is sometimes "a lot."
>
> The domain I'll use is network traffic, which is what my group works on, but everything I say carries over to the generative AI you use every day: chatbots, image generators, and synthetic medical or census records.

## 2. Papers in This Lecture

*Time: 1–2 min*

> Here are the four papers this lecture draws on. All four are from my group, and all the links on these slides are clickable, so if you have the slides you can follow along.
>
> The two at the top are the privacy papers. The first, by my student Van Tran, was presented at the Internet Measurement Conference in Karlsruhe this October. It's the main subject of the second half: it attacks four different traffic generators with three families of privacy attacks. The second, by Andrew Chu and Kyle MacMillan, appeared at PoPETs, the Privacy Enhancing Technologies Symposium, this year. It asks a narrower question: if you train these generators with differential privacy, does that actually stop membership inference?
>
> The two at the bottom are generators that we built: NetDiffusion and NetSSM. So we built these models, and then we turned around and attacked them. I'd argue that's the right order for a security class: the people who build a system should also try to break it.

## 3. Roadmap

*Time: 1 min*

> Three parts. First, why networking wants synthetic data, and how modern generative models (diffusion models, and sequence models like transformers and state-space models) produce it. Second, the privacy attacks: membership inference, training-data extraction, and some attacks specific to network traffic. Third, what we measured: what leaks, what makes it leak more, and what defenses do and don't fix.
>
> The box at the bottom is the punchline. Across four generators and five datasets, membership inference succeeded up to 88% of the time while keeping false alarms at 1%. And for some datasets, every network identifier in the training data could be recovered from the synthetic output.
>
> Quick question to keep in mind: has anyone heard "we'll just share synthetic data" offered as a privacy solution? You'll hear it for health records, for census data, and for financial data. The rest of this hour is about why that answer is incomplete.

## 4. Part 1: Generative Models and Synthetic Data

*Time: 15 s*

> Part 1. The goal here isn't a full machine learning course. It's enough intuition about how these models work that the attacks in Part 2 make sense. One idea to hold on to: these models are trained to reproduce their training data as closely as possible, and "as closely as possible" can mean "exactly."

## 5. The Network Data Problem

*Time: 1.5 min*

**What the figure shows.** A diagram from my ML-for-networking course. It shows what a trace dataset is (flow records like NetFlow/IPFIX, or full packet captures), and why we need one: training models for anomaly detection, application classification, and similar tasks.

> Almost everything we do in network security and management now involves machine learning: detecting attacks, classifying applications, identifying devices. All of that needs training data, and in networking the training data is traffic traces. That means either flow records (who talked to whom, how many bytes, for how long) or full packet captures.
>
> Here's the problem. Suppose your campus IT office handed you a packet capture of the dorm network. What could you learn about individual students? Which devices they own. Which apps they use and when. Which websites they visit, even over HTTPS, from DNS lookups and the server name in the TLS handshake. When they're home and when they're not. That's the privacy problem in one question.
>
> So operators almost never release traces. Researchers end up training on a handful of small, old public datasets, and attacks (the thing we most want to detect) are rare in those datasets by definition.

## 6. What Synthetic Data Is Supposed to Provide

*Time: 1 min*

**How to read it.** Left to right: a few real, sensitive traces go into a generative model, which produces unlimited synthetic traces. Three uses fan out on the right. The red box, "share without leaking users," is the claim this lecture tests.

> The pitch for synthetic data is this diagram. Take the small amount of real data you have, train a generative model on it inside your organization, and then generate as much synthetic data as you want.
>
> Three uses. Augmentation: generate more examples of rare classes, like attacks, to train better detectors. Testing: exercise devices and protocols without a live capture. And privacy-preserving sharing: release the synthetic data instead of the real data, keeping the statistics but dropping the real users.
>
> The first two uses only need the synthetic data to be realistic, which we call fidelity. The third needs fidelity and privacy at the same time, and those pull against each other. Think about the extreme case: a model that reproduces its training data perfectly has perfect fidelity and zero privacy. That's why the red box has a question mark. Part 2 answers it.

## 7. Four Generations of Generative Models

*Time: 1.5 min*

**How to read it.** A timeline from 2014 to 2025. The upper row is the general ML milestone. The lower row is when that family was applied to network traffic. Colors give the family: orange for GANs, blue for diffusion, purple for transformers and LLMs, green for state-space models.

**Takeaway.** Each family reached network traffic two to five years after it appeared in general ML. The privacy study attacks one representative from each of the four families.

> These are the same model families behind the generators you use every day. Generative adversarial networks, or GANs, in 2014; in networking they became DoppelGANger and NetShare, which generate flow records. Diffusion models in 2020 and Stable Diffusion in 2022, the image generators; in networking that became NetDiffusion. Transformers in 2017, the architecture behind ChatGPT and Claude; TrafficLLM fine-tunes one on packets. And state-space models like Mamba in 2023, which became NetSSM.
>
> Notice the lag: each idea shows up in networking a few years after it appears in mainstream ML. The privacy study picks one representative from each family. That lets us ask whether the architecture, or the way the data is represented, changes how much leaks.

## 8. Generative Adversarial Networks (GANs)

*Time: 1.5 min (cut if running long)*

**How to read it.** The standard GAN loop: noise *z* goes into the generator, which produces a fake *G(z)*. The discriminator sees real samples *x* and fakes and outputs "real or fake." The two networks train against each other.

> Briefly, because GANs are the oldest of the four: a generator turns random noise into a sample, and a discriminator tries to tell real from fake. They're trained against each other until the discriminator can't tell the difference.
>
> NetShare, from SIGCOMM 2022, is the GAN we study. It generates flow records: the five-tuple of addresses, ports, and protocol, plus packet counts, sizes, and timing. One design detail matters later: NetShare encodes fields like IP addresses into lower-precision embeddings. That turns out to make it less likely to reproduce exact addresses. It's still very vulnerable to membership inference on one dataset, which will be a surprise in a few slides.

## 9. Diffusion Models: The Forward Process Adds Noise

*Time: 1.5 min*

**How to read it.** The top row shows a packet image getting noisier left to right as the step number *t* increases, out to *T* = 1000. The curves below show how much of the original signal remains (falling toward 0) and how much is noise (rising toward 1) at each step.

**Takeaway.** The forward process needs no learning. The model learns only to predict the noise that was added.

> Diffusion models: intuition before math. Take a picture and add a little static. Then a little more. Do that a thousand times, and you have pure static. That direction, the forward process, is easy and needs no learning. You can see it in the top row, and the curves show the signal fading out and the noise taking over.
>
> What the model learns is the reverse: given a noisy picture and how noisy it is, predict the noise that was added. Notice that the picture here isn't a cat; it's a packet capture rendered as an image. That's the trick NetDiffusion uses, and we'll see it in two slides.

## 10. Diffusion Models: The Reverse Process Generates

*Time: 1.5 min*

**How to read it.** The top chain starts from pure noise on the left. Each arrow applies the learned denoiser once, and a clean sample appears on the right. The bottom figure, from the original DDPM paper, is the same chain written as a Markov chain: *p* is the learned reverse step and *q* is the fixed forward noising.

> To generate, run the chain backward. Start from pure noise, apply the denoiser, get something slightly less noisy, and repeat until a new sample appears. Stable Diffusion does this in a compressed space and steers every step with a text prompt, like "a cat in sunglasses." That's exactly how NetDiffusion asks for "Amazon traffic" or "Zoom traffic."
>
> Now a privacy foreshadowing. The denoiser is trained to reconstruct its training images. In 2023, Carlini and colleagues showed that Stable Diffusion can regenerate near-exact copies of some of its training images, especially images that were duplicated many times in the training set. Remember "duplicated many times." We'll see the same pattern with IP addresses.

## 11. NetDiffusion: Traffic as an Image

*Time: 1.5 min*

**How to read it.** Left: one short TCP flow encoded with nPrint. Each row is a packet, each column is one bit of a header field, and color means 1, 0, or "field not present." Right: NetDiffusion's four steps. Convert traffic to images, fine-tune Stable Diffusion on them, generate with constraints, then repair the output so it obeys protocol rules.

> How do you get an image model to generate network traffic? You turn traffic into images. nPrint, from a CCS 2021 paper by my group, is a fixed, protocol-aware bit encoding: every header field always occupies the same columns. So each packet becomes a row of pixels, and a sequence of packets becomes a picture.
>
> NetDiffusion fine-tunes Stable Diffusion on these pictures, prompts it with a traffic class, and then repairs the output (checksums, flag sequences) so tools like Wireshark accept it.
>
> One design choice to remember: NetDiffusion removes IP addresses entirely before training, and it works at the level of individual bits. Make a prediction now. Does that make it more private or less private than a model that keeps the raw bytes, addresses included? We'll check in about ten minutes.

## 12. Sequence Models: Traffic as Tokens

*Time: 2 min*

**How to read it.** Top row: the raw bytes of a packet in hex. Bottom row: the token sequence the model actually sees. It starts with a label token like `<|netflix|>`, then one token per byte, then a packet-boundary token before the next packet.

> The other approach is "ChatGPT for packets." A language model learns the probability of the next word given the previous words. NetSSM learns the probability of the next byte given the previous bytes. The sequence starts with a label token, here "netflix," then one token per byte of the packet, then a boundary marker, and on to the next packet. To generate, you give it the label and let it continue.
>
> TrafficLLM does the same with a transformer, using hex digits as tokens. NetSSM uses a state-space model. The practical difference is that transformers compare every token with every other token, which gets expensive for long traces, while state-space models carry a fixed-size running summary. That's why NetSSM can handle contexts of up to 100,000 tokens and generate long sessions with many interleaved flows.
>
> Privacy foreshadowing again. Language models are known to memorize and regurgitate training text word for word: in 2021, Carlini and colleagues extracted names, phone numbers, and email addresses from GPT-2. A byte-level traffic model keeps the raw MAC and IP address bytes in its training data. So what might it regurgitate?

## 13. Do These Models Produce Useful Traffic?

*Time: 1.5 min*

**Experiment.** From the NetSSM paper's fidelity evaluation. Each generator was trained on real traffic and asked to produce synthetic traffic, which was then compared to held-out real traffic in two ways.

**How to read it.**

- **Left panel:** Jensen–Shannon divergence (JSD) between the synthetic and real distributions. It is a distance between distributions, from 0 (identical) upward; lower is better. NetShare 0.16, NetDiffusion 0.04, NetSSM 0.02.
- **Right panel:** "train on synthetic, test on real." A traffic classifier is trained only on synthetic traffic, then tested on real traffic. Accuracy is on a 0–1 scale; higher is better. NetShare 0.13, NetDiffusion 0.16, NetSSM 0.97.

**Takeaway.** NetSSM's synthetic traffic is good enough to replace real traffic for training a classifier. That is the success story. It is also a warning: a model this faithful has learned its training data very well.

> Do these models actually work? Two measurements. On the left, how close the synthetic traffic's statistics are to real traffic; lower bars are better, and NetSSM is closest. On the right, the test that matters in practice: train a classifier only on synthetic traffic, then test it on real traffic. A classifier trained on NetSSM's output gets 97% accuracy on real traffic. The others are far behind.
>
> That's the success story, and it's the kind of result every generator paper reports: fidelity. Almost none of them reported privacy. Here's the pivot to Part 2. A model that gets 97% on real traffic has learned real traffic very well. The question is how much of the specific traffic it was trained on it has learned.

## 14. Part 2: Privacy Attacks on Generative Models

*Time: 15 s*

> Part 2, about 25 minutes. The quote on the slide is from Van's paper: "generative modeling does not automatically come with privacy." Here's the structure. What's sensitive in traffic. The threat model and three families of attacks. The results for each. What makes the attacks stronger. And what defenses do.

## 15. What Is Sensitive in Network Traffic?

*Time: 1.5 min*

> Before attacking anything, what are we protecting? Four things.
>
> Identifiers: IP and MAC addresses. They identify hosts and devices, and legally they're personal information under both GDPR and California's privacy law.
>
> Fingerprinting properties: header fields like time to live, IP identification, type of service, TCP window size and flags, and packet and flow sizes. If you've seen OS fingerprinting tools like nmap or p0f, this is exactly what they use. These fields reveal operating systems, device types, and applications, even with the addresses removed.
>
> Topology: who talks to whom. That exposes servers, internal services, and attack paths.
>
> And membership: was this device's, or this organization's, traffic used to train the model at all?
>
> The point is that "remove the IP addresses" is not the whole job. Membership is the classic machine learning privacy notion; the other three are specific to networks.

## 16. Threat Model and Three Families of Attacks

*Time: 2 min*

**Experiment.** The setup for everything that follows. Four generators (NetShare, NetDiffusion, TrafficLLM, NetSSM), each trained on five public datasets:

- IoT: smart-home device activity
- SR (Service Recognition): streaming, conferencing, social media
- VNAT: VPN and non-VPN application traffic
- USTC-TFC 2016: malware and benign traffic
- CIC DoHBrw 2020: DNS-over-HTTPS tunnels

Each dataset is curated to roughly 500–1,100 packet captures, each with up to 2,000 packets. The target is multi-flow captures: many concurrent connections in one trace, which is more realistic and exposes more structure than a single flow.

**How to read the tables.**

- **Table 1 (bottom right)** lists each generator's base model, granularity, unit, and what it generates. NetDiffusion works on bits and excludes IPs, covering the first 1,024 packets. NetSSM works on bytes over the whole capture. TrafficLLM works on hex digits for the first packet only. NetShare works on tabular flow fields.
- **Table 2 (top right)** shows which attacks apply to which model. A check means "conducted." An X means "not applicable because of how the model represents data." NetDiffusion has no IPs, so no identifier or topology attack. TrafficLLM generates only first packets, so no flow-level property or topology attack. NetShare doesn't emit raw byte sequences, so no extraction attack.

**Takeaway.** The attacker starts in the weakest position: black box only, against models trained for a single epoch. Any leakage measured here is a lower bound.

> Here's the threat model. A data owner, say a network operator, trains a generator on private traces and releases either the model or its output. The attacker can query the model: give it a prompt and see what comes out, and for language-style models, see the probabilities it assigns to tokens. That's black-box access. In a stronger setting, the attacker can also look inside at parameters and gradients: white-box access. That matters because many of these models are open source.
>
> Three families of attacks. Membership inference: was this specific trace in the training set? Data extraction: does the output contain chunks of training data copied verbatim? And network-specific attacks: do identifiers, fingerprinting fields, or topology leak?
>
> The tables on the right show that not every attack applies to every model, because the models represent traffic so differently. NetDiffusion never sees an IP address, so there's nothing to leak there. TrafficLLM only generates the first packet of a flow, so flow-level attacks don't apply.
>
> Most important design choice: the study starts from the hardest setting for the attacker. Black-box access only, and models trained for just one pass over the data, so they've had little chance to overfit. Anything that leaks here is a lower bound.

## 17. Membership Inference: How the Attack Works

*Time: 2.5 min*

**Experiment.** How each dataset is split (Figure 1, bottom left):

- **Target holdout (non-members):** group captures by label, pick two labels at random, and set all their captures aside.
- **Train set (members) and shadow train set:** split the remaining captures 50/50. The train set trains the generator. The shadow train set is data from the same distribution that the attacker uses to mimic members.

The attack has three steps (Figure 2, top):

1. The owner trains the model and releases it.
2. The attacker queries the model on known members and non-members, computes a signal for each, and trains a binary classifier on those signals. Classifiers tried: neural network, SVM, XGBoost; the best one is reported.
3. The attacker computes the signal for a target trace and classifies it.

The signal depends on the model:

- **NetDiffusion:** pixel-wise L2 reconstruction error between input and generated images
- **NetSSM and TrafficLLM:** perplexity (how surprised the model is) on the first packet of the capture
- **NetShare:** summary statistics of the generated flows, such as packet count, number of unique IPs and ports, and mean and standard deviation of lengths and TTL
- **White box:** average gradient norm on the input

**How to read the metric.** The metric is TPR at FPR ≤ 0.01: of the real members, what fraction does the attacker correctly flag, when the threshold is set so that at most 1% of non-members are wrongly flagged? It runs from 0 to 1. Higher means a stronger attack and less privacy.

**Takeaway.** Models behave measurably differently on data they were trained on, and a classifier can learn that difference.

> How does membership inference work? The intuition is that models behave differently on data they were trained on. A language model is less surprised, meaning lower perplexity, by a sentence it saw during training. A diffusion model reconstructs a training image with less error.
>
> So the attacker does this. Take some traces you know were in the training set and some you know weren't. Query the model on each and record the signal: perplexity, or reconstruction error. Train a classifier to separate the two groups. Then point it at a target trace and ask: member or not?
>
> The bottom left shows how the data is split so this can be measured. Two traffic labels are held out entirely as non-members. The rest is split in half: one half trains the generator, and the other half plays the role of the attacker's known members.
>
> Now the metric, which is important. We don't report accuracy. We report the true positive rate when the false positive rate is held to 1%. Why? An attack that's right 60% of the time on average is useless if you can't trust any individual prediction. What matters for privacy is whether the attacker can confidently pick out some members while rarely accusing a non-member. This is now the standard metric, following Carlini and colleagues' 2022 paper "Membership Inference Attacks From First Principles."

## 18. Result: Membership Inference and Extraction Succeed

*Time: 3 min*

**Experiment.** Black-box attacker, every generator trained for one epoch, all five datasets.

- **Panel (a)** is membership inference.
- **Panel (b)** is data extraction. Each model is prompted the way it is normally used: NetSSM and TrafficLLM get the traffic label, and NetDiffusion gets a training image plus a text prompt. Each output is then checked for any run of 10 or more consecutive tokens that appears verbatim in the training data.
- **What a "token" means differs by model:** a bit for NetDiffusion (10 bits), a byte for NetSSM (10 bytes), a hex digit for TrafficLLM (5 bytes). Extraction rates are therefore comparable within a model but not exactly across models.

**How to read it.** Both panels have the five datasets on the x axis and one bar per generator, colored orange for NetDiffusion, gray for NetSSM, green for TrafficLLM, and pink for NetShare.

- **Panel (a) y axis:** TPR at FPR ≤ 0.01, from 0 to 1, higher meaning more leakage. NetSSM is about 0.88 on IoT and 0.74 on SR, but 0.2 or less elsewhere. NetShare is about 0.91 on USTC and 0.25 or less elsewhere. TrafficLLM is 0.21 or less. NetDiffusion is 0.11 or less.
- **Panel (b) y axis:** "extractable," the fraction of generated outputs containing a 10-token verbatim copy, from 0 to 1. NetSSM is about 0.69 on IoT, 0.52 on SR, 1.0 on VNAT, 0.96 on USTC, and near 0 on CIC. TrafficLLM is about 0.52 on IoT and 1.0 on USTC, and lower elsewhere. NetDiffusion is 0 on every dataset; its bars are invisible. NetShare has no bars because extraction does not apply to it.

**Takeaway.** Even the weakest attacker against barely trained models succeeds. Success depends heavily on the dataset. The byte- and hex-level autoregressive models copy training data verbatim, and the bit-image diffusion model does not.

> First results. Remember the setting: black box, one epoch of training. The weakest possible attacker against barely trained models.
>
> On the left, membership inference. Each group of bars is a dataset; each color is a model. The y axis is the fraction of training traces the attacker catches at a 1% false-alarm rate. Look at the gray bar on IoT: NetSSM, 0.88. The attacker identifies 88% of the training traces while almost never accusing a trace that wasn't there. Now the pink bar on USTC: NetShare, above 0.9. But look at NetShare on the other four datasets: almost nothing.
>
> That's lesson one. Success varies enormously by dataset. If you evaluated NetShare's privacy on IoT alone, you'd conclude it's safe. A privacy evaluation on one dataset tells you very little. The paper traces this to how different the held-out traffic looks from the training traffic on the features the attack uses.
>
> On the right, extraction: what fraction of generated outputs contain at least 10 tokens copied verbatim from training data. NetSSM in gray hits 100% on VNAT and 96% on USTC: essentially every output contains a verbatim chunk of training traffic. TrafficLLM in green hits 100% on USTC. And NetDiffusion? Zero everywhere; you can't even see its bars.
>
> So, the prediction I asked for earlier: NetDiffusion, with bits and no IPs, leaks the least. The models that read traffic byte by byte, like a language model reads text, memorize and copy it. One caveat from the paper: each model gets a different attack signal and a different token size, so these cross-model comparisons don't isolate architecture alone.

## 19. What Gets Memorized: Identifier Bytes

*Time: 2 min*

**Experiment.** Within each generated packet, for each byte offset, the authors check whether the 10 tokens starting there match the training data at the same offset. That gives an "extractable rate" per byte position, averaged over outputs, for each dataset.

**How to read it.**

- **Axes:** the x axis is the byte offset into the packet, starting with the Ethernet header (0–80). The y axis is the extractable rate at that position, from 0 to 1. One line per dataset.
- **Field map for the left panel:** Ethernet destination MAC is bytes 0–5, source MAC is 6–11, and EtherType is 12–13. The IPv4 header starts at byte 14; length, ID, and TTL fall around 16–22, source IP is bytes 26–29, and destination IP is 30–33.
- **Left panel, NetSSM:** a plateau of about 0.4–0.7 over bytes 0–9 (the MAC addresses), a drop through the middle, then a second spike at bytes 26–33 (the IP addresses), up to about 0.44 on VNAT. A small bump appears around byte 50.
- **Right panel, TrafficLLM:** high at the start of the packet (about 0.8 for USTC, 0.6 for IoT) but no clear spike at the IP addresses. Its hex-digit tokens make the same information twice as long, which makes exact memorization harder.

**Takeaway.** The model memorizes exactly the identifier fields: MAC and IP addresses. It memorizes less of the continuous fields between them.

> This is my favorite figure in the paper for a security audience. The x axis is position in the packet, byte by byte, starting at the Ethernet header. The y axis is how often the content at that position is copied from training data.
>
> Look at NetSSM on the left. There's a plateau over the first ten bytes or so. Those are the Ethernet destination and source MAC addresses. Then it drops through the middle, where fields like packet length and TTL live, which vary from packet to packet. Then it spikes again at bytes 26 through 33. Those are exactly the source and destination IP addresses.
>
> So the model isn't memorizing "traffic" in general. It's memorizing the identifiers, which are the fields you most want to protect.
>
> Why would identifiers be easier to memorize than packet lengths? Ask the class this if there's time. The answer: an address repeats on every single packet of a flow and takes only a few distinct values, while a length changes all the time. Repetition is what drives memorization, the same thing we saw with duplicated images in Stable Diffusion.

## 20. Network Identifiers Leak

*Time: 2.5 min*

**Experiment.** Collect every source IP that appears in the generated traffic (call that set G) and every source IP in the training data (T). Two metrics, borrowed from Lukas et al. (IEEE S&P 2023) on PII leakage from language models:

- **Recall** = the fraction of training IPs that show up in the output: |G ∩ T| / |T|. "How much of the training set's identifiers is exposed?"
- **Precision** = P(IP is in training data | IP appeared in the output). "If I see an address in the synthetic data, how confident can I be that it's real?"

**How to read it.**

- **Figure 5 (left), two bar charts with datasets on the x axis.** Gray is NetSSM, green TrafficLLM, pink NetShare. The y axis runs from 0 to 1, and higher means more leakage.
    - NetSSM precision is about 1.0 on IoT, 0.88 on SR, 1.0 on VNAT, 0.49 on USTC, and 0.44 on CIC.
    - Recall is lower: about 0.45 on SR and 0.3–0.36 on VNAT for NetSSM and TrafficLLM, and below 0.1 elsewhere.
    - NetShare is near zero on both.
- **Figure 6 (right), SR dataset, 227 source IPs.** The x axis is how many times an IP appears in the training data, on a log scale from 1 to 100,000. The y axis is the number of IPs. Orange bars are IPs the model did not reproduce, and green bars are IPs it did. Almost all green mass sits at 1,000 occurrences or more; almost all orange mass sits below.

**Takeaway.** When NetSSM emits an IP address, it is usually a real one from the training data. The addresses it reproduces are the frequent ones: servers, heavy users, and infrastructure.

> Now let's look specifically at IP addresses. Two metrics. Recall: what fraction of the real addresses in the training data show up in the synthetic output? Precision: if I see an address in the synthetic output, what's the chance it's a real address from the training data?
>
> Precision is the attacker's question. On the left, NetSSM's precision, the gray bars, is essentially 1.0 on IoT and VNAT and above 0.8 on three of the five datasets. So almost every IP address the model emits is a real address from the training trace. Recall is lower: the model doesn't reproduce every address, especially on datasets with thousands of them. But on the smaller datasets, SR and VNAT, a third or more of all training addresses come back out. NetShare, in pink, barely leaks addresses at all, consistent with its low-precision encoding.
>
> On the right is which addresses come back. The x axis is how often an address appears in the training data, on a log scale. Orange is addresses the model didn't reproduce; green is addresses it did. The green is almost all on the right, past a thousand occurrences.
>
> This is the same pattern as Stable Diffusion regenerating images that were duplicated in its training set. And think about which addresses in a network are the most frequent: servers, heavy users, core infrastructure. The most sensitive entities are the most exposed.

## 21. Fingerprinting Properties and Topology Leak

*Time: 2.5 min*

**Experiment, properties (Table 4, left).** For each sensitive field, compare the distribution of values in the training data with the distribution in the generated data using normalized Earth Mover's Distance (EMD). EMD is the "work" needed to reshape one histogram into the other, normalized to 0–1. Ground truth for an actual fingerprinting attack isn't available, so distributional closeness stands in for leakage risk.

**How to read Table 4.** Rows are fields and columns are generators; each entry is a normalized EMD from 0 to 1.

- **Direction is the opposite of the previous slides:** a lower number means the synthetic distribution is closer to the real one, so more leakage. Bold marks the lowest value in each row.
- **NetSSM is lowest on most rows:** TTL 0.10, IP ID 0.08, ToS 0.06, flow size 0.05.
- **NetShare is highest on most rows:** TTL 0.32, data offset 0.50, and so on.
- A dash means the field doesn't apply to that model.

**Experiment, topology (Figure 7, right; NetSSM only).** The authors take the 100 largest flows by bytes, build a graph whose nodes are addresses and whose edges are "these two communicated," and do the same for the synthetic output. They then measure the fraction of nodes and of edges that appear in both. They do this twice: once with IP addresses as nodes and once with MAC addresses.

**How to read Figure 7.** Datasets are on the x axis and the overlap rate (0–1) on the y axis; higher means more of the real topology is reproduced. Orange is IP-based and green is MAC-based; solid bars are nodes and hatched bars are edges.

- **IP-based:** at most about 0.41 of nodes and 0.33 of edges, both on SR.
- **MAC-based:** 1.0 for both nodes and edges on VNAT and CIC.

**Takeaway.** Even without exact identifiers, the fields used for fingerprinting come through almost unchanged. For two datasets, the complete link-layer communication graph is reconstructed from synthetic traffic.

> Two more kinds of leakage. On the left, fingerprinting fields. For each field, how far apart are the real and synthetic distributions? Careful: here a smaller number means more leakage, because the synthetic data looks more like the real data. NetSSM has the smallest distances almost across the board. TTL, IP ID, type of service, and flow size are all within 0.10. Those are exactly the fields passive OS and device fingerprinting relies on. NetShare, which models flows rather than packets, has the largest distances, so it leaks the least here.
>
> On the right, topology. Take the 100 biggest flows in the training data and draw the graph of who talks to whom. Do the same for the synthetic traffic, and ask how much of the graph is the same. Orange is the graph built from IP addresses; green is the graph built from MAC addresses. For IP addresses, up to about 40% of nodes and a third of edges are reproduced. For MAC addresses, look at VNAT and CIC: the bars go to 1.0. The synthetic traffic reproduces the entire link-layer topology.
>
> The authors also inspected which IP nodes came back by hand. They were high-volume endpoints: CDN and cloud servers. They were also private addresses of personal devices in people's homes, running Zoom and Google Meet. So individual home devices show up in "synthetic" data.

## 22. What Makes Attacks Stronger

*Time: 2.5 min (cut if running long)*

**Experiment.** Two factors are varied: attacker access (black box vs. white box) and training length (1, 10, 20, and 50 epochs, plus "full" training to convergence). The extraction experiment also varies how many outputs the attacker generates (1, 10, 20, 50).

**How to read Figure 9 (left).** It has two panels.

- **Panel (a):** membership inference TPR at FPR ≤ 0.01. Orange bars are black box and green are white box. The values match an average of Figure 3a over the five datasets.
    - NetDiffusion rises from about 0.03 to 0.15.
    - NetSSM rises from about 0.40 to 0.58.
    - TrafficLLM rises from about 0.11 to 0.17.
- **Panel (b):** membership inference vs. epochs.
    - **Mislabeled axis:** the y axis reads "Extractable," but this panel is MIA TPR, per the paper's text. Don't read it out as extraction.
    - The lines are nearly flat. NetSSM goes from about 0.40 to 0.43, NetShare from about 0.27 to 0.38, TrafficLLM stays between 0.1 and 0.2, and NetDiffusion stays below 0.07.

**How to read Figure 10 (right).** Both panels show the extractable rate on a 0–1 scale.

- **Panel (a), vs. epochs:**
    - NetSSM rises from about 0.5 at epoch 1 to 1.0 by epoch 10.
    - TrafficLLM rises from about 0.25 to 0.7.
    - NetDiffusion stays flat at 0.
    - The paper's text says NetSSM starts at 0.65, but the plot shows about 0.5; the slide uses the plotted value.
- **Panel (b), vs. number of outputs:**
    - NetSSM rises from about 0.52 to 0.72.
    - TrafficLLM peaks at about 0.42 at 20 outputs.
    - NetDiffusion stays at 0.

**Related result, not on the slide (Figure 11).** NetSSM's source-IP precision is 0.78 after one epoch and near 1.0 by epoch 20. Its recall goes from 0.13 to about 0.63 by epoch 50.

**Takeaway.** Releasing weights is riskier than releasing samples, and training longer makes extraction much worse. Membership signal appears early and grows only a little.

> What makes the attacks stronger? Two knobs.
>
> First, attacker access. Top left: orange is black box, green is white box, where the attacker can see the model's gradients. White-box access raises the membership inference rate by about 0.15 for NetDiffusion and NetSSM. Releasing model weights is riskier than releasing an API or a pile of samples. And many models in this space are released open source.
>
> Second, training length. On the right, extraction versus epochs. With one epoch, about half of NetSSM's outputs contain a verbatim chunk of training data. By ten epochs, it's every output. TrafficLLM goes from about a quarter to about 70%. NetDiffusion stays flat at zero. The same holds for IP addresses: NetSSM's precision goes to essentially 1.0 with more training, and its recall climbs from 13% to over 60%.
>
> Interestingly, membership inference, in the bottom-left panel, barely moves with training. (Ignore the axis label there; that panel is membership inference, not extraction.) The membership signal is there from the very first epoch.
>
> This is the privacy–utility tension in its plainest form. The extra training that makes a generator more faithful is the same training that makes it leak.

## 23. Defenses: Anonymization and Differential Privacy

*Time: 3 min*

**Experiment.** This uses NetSSM, the leakiest model, generating multi-flow traffic, averaged over the IoT and SR datasets (Tran et al., Table 6). The chart is redrawn from the table. The table reports changes from baseline and negates the EMD change; the chart shows the resulting absolute values. Each mitigation is applied to the training data before training.

- **Complete anonymization (CA):** every IP and MAC address is replaced by one constant.
- **Pseudonymization (PS):** each address is mapped consistently to a random substitute, which preserves who-talks-to-whom.
- **Prefix-preserving (PP):** the last 8 bits of each IP and the last 12 bits of each MAC are zeroed, keeping the subnet and the manufacturer prefix.
- **DP noise at ε = 0.1 and ε = 1:** differential-privacy noise added to TTL, IP ID, ToS, window size, and IP length, with the budget split equally. The values are clipped and rounded to stay valid. Addresses get no noise. This is noise on the data, not DP-SGD on the model; the next slide is about DP on the model.

**How to read it.** There are six panels, one per metric, and every metric is a fraction from 0 to 1. Gray is no mitigation, the three blue bars are the anonymization schemes, and the two orange bars are DP noise. Each panel's subtitle says which direction is more private.

- **Membership inference (TPR at FPR ≤ 0.01), lower is more private:** 0.81 baseline, 0.37–0.58 with anonymization, and 0.75 with DP.
- **Data extraction (fraction of outputs with a 10-token verbatim copy), lower is more private:** 0.66 baseline, 0 with any anonymization, and 0.52–0.60 with DP.
- **Source-IP precision, lower is more private:** 0.94 baseline, 0 with anonymization, and about 0.93–0.96 with DP.
- **Source-IP recall, lower is more private:** 0.18 baseline, 0 with anonymization, and about 0.18–0.19 with DP.
- **Fingerprinting distance (EMD), higher is more private:** 0.10 baseline and 0.09–0.11 with anonymization (unchanged). DP raises it to 0.21 at ε = 0.1 and 0.18 at ε = 1.
- **Downstream accuracy (train on synthetic, test on real), higher is more useful:** 0.64 baseline, 0.60–0.63 with anonymization, and 0.56 with DP.

**Takeaway.** No single mitigation addresses every risk; each one protects only the fields it touches.

- **Anonymization** eliminates extraction and identifier leakage and cuts membership inference, but leaves fingerprinting untouched.
- **DP noise** roughly doubles the fingerprinting distance but leaves extraction and identifiers almost unchanged. That is expected, since addresses got no noise.
- **Utility cost:** DP costs more accuracy (0.64 to 0.56) than anonymization does.

> So what can a data owner do? The paper tries two families of defenses, applied to the training data before training NetSSM.
>
> Anonymization comes in three strengths: replace every address with one constant; map each address consistently to a fake one; or zero out the last bits but keep the subnet. And differential-privacy noise. One-sentence definition: add calibrated random noise so the result is nearly the same whether or not any one record was included. Epsilon is the privacy budget, and smaller means more noise and more privacy. Here, the noise goes on the fingerprinting fields like TTL and window size, not on the addresses.
>
> Here's how to read the chart. Six panels, one per metric, and every metric is a fraction between 0 and 1. Gray is no defense, blue is the three anonymization schemes, orange is the two DP settings. For the first four panels, lower is more private. For the fingerprinting distance, bottom middle, higher is more private, because the synthetic fields look less like the real ones. The last panel is utility: accuracy of a classifier trained on the synthetic traffic.
>
> Read across. Anonymization, in blue, drives extraction and both IP metrics to zero, and cuts membership inference from 0.81 to between 0.37 and 0.58. But look at the fingerprinting panel: the blue bars are the same height as the gray. Anonymization does nothing for fingerprinting.
>
> DP noise, in orange, is the mirror image. It roughly doubles the fingerprinting distance, from 0.10 to 0.21. But extraction, precision, and recall barely move, which makes sense because the addresses got no noise. And DP costs more accuracy: 0.64 down to 0.56.
>
> So no single defense covers every risk. Each defense protects the thing it touches and nothing else. A real deployment would need both, and would pay for both in utility.

## 24. Does Differential Privacy Stop Membership Inference?

*Time: 3 min*

**Experiment (Chu et al., PoPETs 2026).** This is a different and stronger setup than Tran et al.'s.

- **Attacker:** white-box access with a shadow-model, binary-classifier attack. The authors trained about 1,000 copies of the generators on different data subsets so the attack classifier could learn what "member" looks like. The attack features are discriminator scores for NetShare, noise-prediction behavior for NetDiffusion, and per-token logits for NetSSM.
- **Data:** two datasets. CIC-IDS2017 is split by operating system into Mac, Ubuntu, and Windows, with each capture truncated to 10 packets. VCA is video-call traffic split into Meet, Teams, and Webex. Members and non-members are split 50:50, so **0.5 is chance.**
- **DP:** applied to the model itself with DP-SGD via the Opacus library. Each example's gradient is clipped and noised during training. Budgets are ε ∈ {4, 2, 0.5, 0.1} with δ = 10⁻⁵. NetShare's DP versions are fine-tuned for 10 epochs from the non-DP checkpoint.

**How to read it.** There are three panels: attack precision (a), recall (b), and false positive rate (c). Each is averaged across both datasets, with shaded bands showing ±1 standard deviation. The x axis runs from "No DP" on the left to the strictest budget, ε = 0.1, on the right, so noise increases to the right. Blue is NetDiffusion, green NetSSM, and red NetShare.

- **NetSSM (green):** precision and recall are about 0.95 with no DP and drop to about 0.5, which is chance, at every ε. FPR jumps from about 0.03 to about 0.5. The attack becomes a coin flip.
- **NetShare (red):** precision and recall stay about 0.92 at every ε, and FPR stays below 0.1. DP doesn't help at all.
- **NetDiffusion (blue):** precision is about 0.5 throughout, with or without DP. The attack never worked, and recall and FPR are noisy, with wide bands.

**Why the three models differ.**

- **NetShare: mode collapse.** The GAN learns to emit a few common, low-variance "canonical" traffic shapes. Synthetic feature variance is about 99% lower than the real data's. The attack keys on the discriminator's behavior, which DP fine-tuning doesn't change.
- **NetDiffusion: almost no signal.** Its nPrint training images have almost no entropy: about 0.03 bits, versus 1.61 for MNIST and 6.96 for CIFAR-10. There's little member-specific signal to protect or to attack.
- **NetSSM: textbook memorization.** Its loss is cross-entropy over next-token probabilities, so even small gradient noise changes the most likely token, and DP removes the memorized signal.

**Takeaway.** Whether DP stops membership inference depends on the model. It worked for the model that memorizes in the textbook way, NetSSM, and did nothing for the GAN. The paper also found DP did not hurt downstream utility and sometimes helped.

> The obvious objection to the last slide: that wasn't real differential privacy on the model; it was noise on some fields. So the companion paper at PoPETs asks directly: if you train these generators with differential privacy, the standard DP-SGD algorithm that clips and noises every gradient, does membership inference stop?
>
> The setup is a strong attacker: white-box, with about a thousand shadow models trained to teach the attack what members look like. Members and non-members are split evenly, so 0.5 is a coin flip.
>
> How to read it: three panels, the attack's precision, recall, and false positive rate. Moving right along the x axis means more noise, from no DP to epsilon 0.1. Green is NetSSM, red is NetShare, blue is NetDiffusion.
>
> NetSSM, in green, is the textbook case. Without DP, the attack's precision and recall are about 0.95. Add any DP at all, even the weakest budget, epsilon 4, and both drop to 0.5: a coin flip. Its false positive rate jumps from 3% to 50%. DP works exactly as advertised.
>
> NetShare, in red, is the surprise. Precision and recall stay above 0.9 at every epsilon. Why? The GAN suffers what's called mode collapse: it learns to produce a few common, low-variance traffic shapes over and over. The synthetic features have about 99% less variance than the real data. The attack keys on that behavior, and DP noise doesn't change it.
>
> NetDiffusion, in blue, sits at 0.5 with or without DP. The attack never worked in the first place, because the bit images it trains on have almost no information in them. There's no membership signal to remove.
>
> The uncomfortable lesson: a DP guarantee is a mathematical bound, but the attack success you actually observe depends on how the model represents and fits the data. And one piece of good news for practitioners: in this study, DP did not hurt downstream utility, and sometimes improved it, probably by acting as a regularizer.

## 25. Fidelity and Privacy Pull in Opposite Directions

*Time: 2 min*

**Experiment (Chu et al., PoPETs 2026, Figure 7).** The VCA dataset. At every epoch, each model's average loss is computed on its own training data and on held-out data from the same class.

- **Relative generalization gap** = (test loss − train loss) / train loss × 100, in percent.
- **Reading the gap:** 0% means the model does as well on unseen data as on its training data. A large positive gap means it fits its training data much better than anything else, which is overfitting, or memorization.

**How to read it.** There is one panel per model, with epochs on the x axis and the gap in percent on the y axis. The y scales differ: about 25% for NetShare, 40% for NetDiffusion, and 250% for NetSSM. Blue is no DP; the orange-to-red lines are DP at ε = 4, 2, 0.5, and 0.1. Error bars show variation across models.

- **NetShare (a):** the non-DP gap rises to about 15% (14.74%) by epoch 40. DP fine-tuning starts from that checkpoint, which is why the DP lines appear only at epochs 45 and 50, connected by dashed lines. The gap falls to about zero.
- **NetDiffusion (b):** the non-DP gap climbs steadily to about 32%, and DP stays below 5%. This gap comes from learning the shared "average image," not individual members, which is why the MIA still failed.
- **NetSSM (c):** the non-DP gap is flat for 4 epochs, then explodes to about 260% by epoch 10. All DP lines sit at 0 throughout.

**Takeaway.** Without DP, all three models overfit, NetSSM dramatically. That is the mechanism behind the extraction and identifier leakage on the earlier slides. With DP, the gap stays near zero. The two columns at the bottom summarize the design tension.

> This figure is the mechanism behind everything we've seen. For each model, it plots how much better the model does on its own training data than on data it hasn't seen, as a percentage. Zero means it generalizes perfectly. Big means it's memorizing. Watch the y axes: they're very different scales.
>
> Blue is training without DP. All three models overfit. NetShare reaches about 15%, NetDiffusion about 30%. And NetSSM, on the right, is flat for a few epochs and then shoots up to about 250% by epoch 10. It fits its training traces more than three times better than anything else. That's exactly the memorization the extraction and IP-address attacks exploited.
>
> The orange and red lines are with DP, at every budget. They sit at essentially zero. DP stops the model from fitting individual training examples.
>
> The two columns at the bottom are the design tension. Higher fidelity needs accurate ports, timing, and header fields; longer training; byte-level representations; and real identifiers and structure. Higher privacy needs coarser representations, anonymized identifiers, noise on sensitive fields, and treating released models and samples as sensitive data. Every item on the left increases risk on the right.
>
> Van's paper ends with a sentence I'd like you to remember: "Synthetic network traces should be treated as security-sensitive data, not inherently safe substitutes for raw traffic."
>
> And the recommendation is a threat-modeling answer, which should feel familiar in this class. Inside a trusted organization, use the high-fidelity model. For public release, use a coarser generator, anonymize critical infrastructure, add noise to sensitive fields, and accept lower utility. Who gets the data, what can they do with it, and what does a leak cost?

## 26. Takeaways and Discussion

*Time: 10 s*

> Let me pull this together, and then I'd like to hear from you.

## 27. Key Takeaways

*Time: 2 min*

> Five things.
>
> One: generative models are trained to reproduce their training data, so memorization is a side effect of fidelity, in text, in images, and in network traffic alike.
>
> Two: "synthetic" does not mean "anonymous." Synthetic traces leaked membership, verbatim header bytes, IP and MAC addresses, fingerprinting fields, and network topology.
>
> Three: leakage concentrates on frequent, categorical values: the addresses that appear thousands of times. Those are often the most sensitive entities: servers, heavy users, infrastructure.
>
> Four: how you represent the data (bits versus bytes versus flow records) and how long you train matter as much as which model family you pick.
>
> Five: no single defense covers every risk. Anonymization and differential privacy each protect only what they touch, so privacy has to be measured empirically, with several attacks, per model and per dataset.
>
> If you remember one sentence: the property that makes a generative model useful, matching its training data, is the same property that makes it leak. And that applies well beyond networking: to synthetic medical records, to synthetic census data, and to chatbots fine-tuned on customer conversations.

## 28. Discussion Questions

*Time: 3 min plus*

> I'll put up four questions. Let's take one or two.

**Notes for leading discussion.**

- **Q1, hospital records.** Membership inference and extraction carry over directly. Ask what plays the role of an "IP address" in a medical record: rare diagnoses, ZIP code plus birth date. Ask what plays the role of topology: referral networks between doctors.
- **Q2, NetDiffusion removing IPs. This usually produces the best discussion.** Removing a field is effective against attacks on that field, but it is not a privacy guarantee. The remaining fields still fingerprint, and the PoPETs result shows the attack failed for a different reason: low-entropy images. Push on whether "smaller attack surface" and "privacy technique" are different things.
- **Q3, the attacker's reference set.** Good for critical reading of threat models. The shadow-set assumption, where the attacker has data from the same distribution, is standard but generous to the attacker. Ask when it is realistic: an insider, or a public dataset that overlaps the training data.
- **Q4, guarantee vs. audit.** Today's results argue for both. DP gave a guarantee that did not translate into measured protection for NetShare, and the audit found leaks DP-on-fields didn't touch. Regulators increasingly treat synthetic data as personal data unless shown otherwise.

## 29. References

*Time: leave up during questions*

> All the papers are here with links: our four at the top, and the background papers on diffusion, transformers, state-space models, and the classic membership inference and extraction attacks below. If you have the slides, everything is clickable.

## 30. Thank You · Questions

> Thanks very much, and thanks again to Noah. The four QR codes match the numbered list: my research group, the NOISE Lab; NetML, where the code and datasets for these generators live; my homepage; and today's paper on arXiv. If any of you are interested in research or graduate school in this area, the lab page lists current projects. Happy to take questions.
