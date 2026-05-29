# 🎲 Bayesian Learning & Inference — Complete Slide-by-Slide Study Guide

> **Course:** Machine Learning (CS F464) — BITS Pilani Dubai
> **Syllabus topic:** *Bayesian learning and inference: Bayesian Probability, Bayesian Linear Regression, Bayes Optimal Classifier, Naïve Bayes Learning*
> **PPTs covered:**
> - **ML_BBN.pdf** (23 slides) — Bayes Theorem, ML/MAP, Bayes Optimal Classifier, Gibbs, Bayesian Belief Networks
> - **ML_Bayes_Decision_Tree.pdf** (slides 1–14, 32–35) — Bayesian/Naïve Bayes Classifier, Gaussian Naïve Bayes, Accuracy Metrics
> **Reference for formulas/gaps:** CS229 Stanford Notes (Ch. 4 Generative Learning / Naive Bayes, Ch. 9.4 Bayesian statistics)
> **Goal:** Explain *every* slide, *every* equation, *why* it works — plain-English (15-year-old level), with solved examples and exam tips.

---

## 📋 How to use this guide

This covers your full syllabus line. The two PPTs overlap and complement each other, so I've organized it by **topic** (matching your syllabus), and inside each topic I go **slide by slide** with the slide number labelled (e.g. `🟦 BBN Slide 4` = slide 4 of ML_BBN.pdf; `🟩 BDT Slide 8` = slide 8 of ML_Bayes_Decision_Tree.pdf).

**Reading order (recommended):**
1. PART 1 — Bayesian Probability (the foundation: Bayes theorem, prior/likelihood/posterior, ML vs MAP)
2. PART 2 — Naïve Bayes Learning (the main classifier + full worked example)
3. PART 3 — Bayes Optimal Classifier & Gibbs Algorithm
4. PART 4 — Bayesian Belief Networks (BBN) — with the famous burglar-alarm example
5. PART 5 — **Bayesian Linear Regression** (from CS229 — not in the PPT but on your syllabus!)
6. PART 6 — Accuracy Metrics (Jaccard, Precision/Recall/F1, Log-Loss) — likely a numerical exam question
7. The **Exam Cheat-Sheet** at the end

> 🎯 **Highest-yield for exams:** (a) Naïve Bayes worked example (PlayTennis), (b) MAP cancer example, (c) Bayes Optimal worked example, (d) Bayesian Belief Network probability calculations, (e) Precision/Recall/F1 from a confusion matrix. I've solved all of these fully.

---

# 🧠 THE ONE BIG IDEA (read this first)

All of Bayesian learning rests on a single sentence:

> **"Update what you believe (prior) using new evidence (data) to get a better belief (posterior)."**

The math tool that does this is **Bayes' Theorem**. Everything else — Naïve Bayes, MAP, Bayes Optimal, Belief Networks — is just Bayes' Theorem applied in clever ways. If you understand Bayes' theorem deeply, the rest is variations on a theme.

The "duck test" sums up the philosophy (BDT Slide 5):
> *"If it walks like a duck and quacks like a duck, then it is **probably** a duck."*

Notice the word **probably**. Bayesian classifiers never say "this IS a duck" — they say "the probability this is a duck is 0.93, vs 0.07 for goose, so I'll guess duck." That's **probabilistic prediction**.

---

# PART 1 — BAYESIAN PROBABILITY (the foundation)

## 🟩 BDT Slides 3–4 — Discriminative vs Generative Models

There are **two ways** to build a probabilistic classifier. Know the difference — it's a classic exam question.

### Discriminative model (BDT Slide 3)
- Directly learns **P(C | X)** = "given the features X, what's the probability of each class C?"
- Reads as: *"They showed me a fruit (X). What's the probability it's an apple (C)?"*
- It draws a boundary between classes directly. Example: Logistic Regression.
- Diagram: features $x_1 \dots x_n$ go IN → one box → out come $P(c_1|x), P(c_2|x), \dots$

### Generative model (BDT Slide 4)
- Learns **P(X | C)** = "given the class C, what do its features look like?" — and also P(C).
- Reads as: *"If this fruit is an apple (C), what's the probability it has these features (X)?"*
- It builds a separate model **per class** (one for apples, one for oranges...), each describing what that class's data looks like. Then uses Bayes' theorem to flip it into P(C|X).
- Diagram: there's a separate "Generative Probabilistic Model" box for each class.

> 💡 **Analogy:** A *discriminative* model is a bouncer who learned the single rule "tall people get in." A *generative* model is a person who studied what regulars look like AND what gatecrashers look like, then for each new arrival asks "do they look more like a regular or a gatecrasher?" Naïve Bayes is **generative**.

| | Discriminative | Generative |
|---|---|---|
| Learns | $P(C\mid X)$ directly | $P(X\mid C)$ and $P(C)$ |
| Example | Logistic Regression | **Naïve Bayes**, GDA |
| Question it answers | "Which class, given features?" | "What features, given each class?" then flips via Bayes |

---

## 🟩 BDT Slide 5 — What is a Bayesian Classifier? (Properties)

A **Bayesian Classifier** is:
- A **statistical classifier** that does **probabilistic prediction** (predicts class-membership *probabilities*, not just a hard label).

**Assumptions (memorize — examiners love these):**
1. **Classes are mutually exclusive and exhaustive** = every example belongs to exactly one class, and the classes cover all possibilities.
2. **Attributes are independent given the class** = once you know the class, knowing one feature tells you nothing extra about another feature. *(This is the famous "Naïve" assumption.)*

Other properties:
- **Incremental:** each new training example can nudge the probability of a hypothesis up or down. You can combine **prior knowledge** with **observed data**.
- Called **"Naïve"** because of assumption #2 (which is usually false in reality but works anyway!).
- **Empirically proven useful** and **scales very well** (fast, handles lots of features).

---

## 🟩 BDT Slide 6 — The Basis: Probability Definitions + Bayes Rule

This slide defines the probability vocabulary you need.

| Term | Symbol | Plain meaning |
|---|---|---|
| **Prior probability** | $P(X)$ | Probability of $X$ *before* seeing any other info |
| **Conditional probability** | $P(X_1 \mid X_2)$ | Probability of $X_1$ *given that* $X_2$ happened |
| **Joint probability** | $P(X_1, X_2)$ | Probability of $X_1$ **AND** $X_2$ both happening |

**Relationship (the product rule):**
$$P(X_1, X_2) = P(X_2 \mid X_1)\,P(X_1) = P(X_1 \mid X_2)\,P(X_2)$$
*(Joint = conditional × prior. Two ways to split it.)*

**Independence:** if $X_1$ and $X_2$ are independent, then knowing one tells you nothing about the other:
$$P(X_2 \mid X_1) = P(X_2), \qquad P(X_1, X_2) = P(X_1)\,P(X_2)$$

### ⭐ Bayes' Rule (THE central formula)
$$\boxed{P(C \mid X) = \frac{P(X \mid C)\,P(C)}{P(X)}} \qquad\Longrightarrow\qquad \text{Posterior} = \frac{\text{Likelihood} \times \text{Prior}}{\text{Evidence}}$$

**Where Bayes' Rule comes from:** start with the product rule written two ways:
$$P(X,C) = P(X\mid C)P(C) \quad\text{and}\quad P(X,C)=P(C\mid X)P(X)$$
Set them equal and divide by $P(X)$ → you get Bayes' Rule. (One-line derivation — good to know.)

### The 4 pieces (learn these names — every Bayesian question uses them)
| Name | Term | What it means |
|---|---|---|
| **Posterior** | $P(C\mid X)$ | What we WANT: prob. of class $C$ after seeing features $X$ |
| **Likelihood** | $P(X\mid C)$ | How well class $C$ "explains" the features $X$ |
| **Prior** | $P(C)$ | Belief in class $C$ before seeing features |
| **Evidence** | $P(X)$ | Total prob. of the features (a normalizing constant) |

> 💡 **Why we often ignore the Evidence $P(X)$:** when comparing classes for the *same* input $X$, the denominator $P(X)$ is identical for every class. So to find the *winning* class we only need the top: **Posterior ∝ Likelihood × Prior**. (∝ means "proportional to".)

---

## 🟦 BBN Slide 3 — Bayes Theorem (hypothesis version)

Same theorem, written with **h** (hypothesis) and **D** (data) instead of C and X:
$$P(h \mid D) = \frac{P(D \mid h)\,P(h)}{P(D)}$$

| Term | Meaning |
|---|---|
| $P(D)$ | Prior probability of the training data $D$ |
| $P(h)$ | Prior probability of hypothesis $h$ (before seeing data) |
| $P(D\mid h)$ | Likelihood: probability of data $D$ if $h$ were true |
| $P(h\mid D)$ | **Posterior:** probability of $h$ after seeing data $D$ |

> A "hypothesis" $h$ just means a candidate model/explanation (e.g. "the patient has cancer", or "this email is spam"). Bayes lets us score each hypothesis given the evidence.

---

## 🟦 BBN Slide 4 — ML vs MAP Hypotheses (very important)

Two ways to pick the "best" hypothesis from a set $H$:

### Maximum Likelihood (ML) hypothesis
> *"The hypothesis that best explains the training data."*
$$h_{ML} = \underset{h_i \in H}{\arg\max}\; P(D \mid h_i)$$
- Only looks at the **likelihood**. Picks whichever hypothesis makes the observed data most probable.
- Ignores the prior (treats all hypotheses as equally likely beforehand).

### Maximum A Posteriori (MAP) hypothesis
> *"The most probable hypothesis GIVEN the training data."*
$$h_{MAP} = \underset{h\in H}{\arg\max}\; P(h\mid D) = \underset{h\in H}{\arg\max}\;\frac{P(D\mid h)P(h)}{P(D)} = \underset{h\in H}{\arg\max}\; P(D\mid h)P(h)$$
- Uses **likelihood × prior**. (We dropped $P(D)$ because it's the same for all $h$.)
- Accounts for how plausible each hypothesis was *to begin with*.

### ⭐ The key relationship (exam favorite)
$$\text{If } P(h_i) = P(h_j) \;\forall i,j \;\;(\text{all priors equal}), \text{ then } h_{MAP} = h_{ML}$$

> 💡 **The difference in one line:** **ML** asks "which hypothesis best explains the data?" **MAP** asks "which hypothesis is most believable, considering both the data AND my prior beliefs?" MAP = ML + prior. When all priors are equal, the prior doesn't matter and they give the same answer. The "argmax" notation means "the value (here, the hypothesis) that makes the following expression biggest."

---

## 🟦 BBN Slide 5 — Solved Example: MAP (Cancer Test) ⭐⭐⭐

> This is a **classic exam question**. Learn it cold. It teaches the famous "base rate" lesson.

### Given data
- $P(cancer) = 0.008$, $P(\neg cancer) = 0.992$  *(cancer is rare!)*
- Test correctly detects cancer: $P(+\mid cancer) = 0.98$, $\;P(-\mid cancer) = 0.02$
- Test on healthy people: $P(+\mid \neg cancer) = 0.03$ (false alarm), $\;P(-\mid \neg cancer) = 0.97$

Two hypotheses: $h_1 = cancer$, $h_2 = \neg cancer$. Data $D = \{+\}$ (test came back **positive**).

### Question
A patient's lab result is **positive**. Should we diagnose them with cancer?

### Solution — use MAP: $h_{MAP} = \arg\max\; P(+\mid h)\,P(h)$
We compute the (unnormalized) posterior for each hypothesis:
$$P(+\mid cancer)\,P(cancer) = 0.98 \times 0.008 = \mathbf{0.0078}$$
$$P(+\mid \neg cancer)\,P(\neg cancer) = 0.03 \times 0.992 = \mathbf{0.0298}$$

### Decision
$0.0298 > 0.0078$, so $h_{MAP} = \neg cancer$.

### ⭐ Answer: **NO — do not diagnose cancer**, even though the test was positive!

> 💡 **Why this surprising result?** Cancer is *so rare* (0.8%) that the few false positives from the huge healthy population (3% of 99.2%) actually outnumber the true positives from the tiny sick population. The **prior** (base rate) dominates. This is the famous "base-rate fallacy." Moral: a positive test for a rare disease often still means you probably don't have it.
>
> *(If you want the actual probability: normalize → $P(cancer\mid +) = \frac{0.0078}{0.0078+0.0298} = 0.0078/0.0376 \approx 0.21$, i.e. only 21%.)*

---

## 🟦 BBN Slide 6 — Learning using the MAP Hypothesis

- **Training:** choose the hypothesis with the highest posterior:
$$h_{MAP} = \underset{h\in H}{\arg\max}\; P(h\mid D) = \underset{h\in H}{\arg\max}\; P(D\mid h)P(h)$$
- **Testing:** given a new input $x$, predict using $h_{MAP}(x)$.
- **Drawback:** you must compute $P(D\mid h)$ and $P(h)$ for **every** hypothesis — expensive if $H$ is large.

---

## 🟦 BBN Slides 3–7 of BDT — MAP Classification Rule (the decision rule)

### 🟩 BDT Slide 7 — MAP Classification Rule
**MAP = Maximum A Posteriori.** The rule for classifying an input $\mathbf{x}$:
> Assign $\mathbf{x}$ to class $c^{*}$ if $\;P(C=c^{*}\mid X=\mathbf{x}) > P(C=c\mid X=\mathbf{x})$ for all other classes $c \neq c^{*}$.

In words: **pick the class with the highest posterior probability.**

**Method (generative classification with MAP):**
1. Apply Bayes' theorem to get the posterior (or just the proportional version):
$$P(C=c_i \mid X=\mathbf{x}) = \frac{P(X=\mathbf{x}\mid C=c_i)\,P(C=c_i)}{P(X=\mathbf{x})} \;\propto\; P(X=\mathbf{x}\mid C=c_i)\,P(C=c_i)$$
2. Then apply the MAP rule (pick the biggest).

> The $\propto$ trick again: we drop $P(X=\mathbf{x})$ since it's the same for every class.

---

# PART 2 — NAÏVE BAYES LEARNING ⭐⭐⭐ (the main event)

## 🟩 BDT Slide 8 — From Bayes to Naïve Bayes (the key trick)

### The problem
Bayes classification needs:
$$P(C\mid \mathbf{X}) \propto P(\mathbf{X}\mid C)\,P(C) = P(X_1, X_2, \dots, X_n \mid C)\,P(C)$$
The hard part is the **joint likelihood** $P(X_1, \dots, X_n \mid C)$ — modelling how *all features together* behave for a class. With many features this needs a gigantic table (exponentially many numbers). **Too hard.**

### The Naïve Bayes fix: assume conditional independence
> **Assume all input attributes are conditionally independent given the class.**

This lets us break the scary joint probability into a simple **product of individual probabilities**:
$$
\begin{aligned}
P(X_1, X_2, \dots, X_n \mid C)
&= P(X_1 \mid X_2,\dots,X_n, C)\,P(X_2,\dots,X_n\mid C) \\
&= P(X_1 \mid C)\,P(X_2,\dots,X_n\mid C) \qquad\text{(independence kicks in)}\\
&= P(X_1\mid C)\,P(X_2\mid C)\cdots P(X_n\mid C) \\
&= \prod_{j=1}^{n} P(X_j \mid C)
\end{aligned}
$$

### ⭐ The Naïve Bayes classification rule
Assign $\mathbf{x}=(x_1,\dots,x_n)$ to class $c^{*}$ if:
$$[\,P(x_1\mid c^{*})\cdots P(x_n\mid c^{*})\,]\,P(c^{*}) \;>\; [\,P(x_1\mid c)\cdots P(x_n\mid c)\,]\,P(c) \quad \forall\, c\neq c^{*}$$

In words: **for each class, multiply together the prior and all the per-feature likelihoods; pick the class with the biggest product.**

> 💡 **Why "naïve"?** Because assuming features are independent given the class is usually *wrong* in real life (e.g. "buy" and "discount" tend to appear together in spam). But pretending they're independent makes the math trivially easy, and — surprisingly — it still classifies very well. It's a "naïve" simplification that works.

---

## 🟩 BDT Slide 9 — The Two Phases of Naïve Bayes

### Phase 1 — Learning Phase (build the probability tables from training set $S$)
For each class $c_i$:
- **Estimate the prior:** $\hat P(C=c_i)$ = (number of examples in class $c_i$) ÷ (total examples).
- **Estimate the likelihoods:** for every attribute value $x_{jk}$ of every attribute $X_j$:
$$\hat P(X_j = x_{jk}\mid C=c_i) = \frac{\text{# examples with } X_j=x_{jk}\text{ AND class }c_i}{\text{# examples with class } c_i}$$
- **Output:** **conditional probability tables (CPTs)** — one lookup table per attribute.

### Phase 2 — Test Phase (classify a new instance $\mathbf{X}' = (a_1', \dots, a_n')$)
Look up the tables and assign label $c^{*}$ if:
$$[\hat P(a_1'\mid c^{*})\cdots \hat P(a_n'\mid c^{*})]\,\hat P(c^{*}) > [\hat P(a_1'\mid c)\cdots \hat P(a_n'\mid c)]\,\hat P(c)\quad\forall c\neq c^{*}$$

> 💡 **The whole algorithm:** *Learning* = count things and turn counts into probabilities (make tables). *Testing* = look up the tables, multiply, pick the biggest. That's it. No iteration, no gradient descent — just counting and multiplying. That's why it "scales very well."

---

## 🟩 BDT Slides 10–12 — FULL WORKED EXAMPLE: PlayTennis ⭐⭐⭐

> **THE most likely exam question.** Memorize this whole worked example.

### 🟩 BDT Slide 10 — The training data (14 days)
| Day | Outlook | Temp | Humidity | Wind | PlayTennis |
|---|---|---|---|---|---|
| D1 | Sunny | Hot | High | Weak | **No** |
| D2 | Sunny | Hot | High | Strong | **No** |
| D3 | Overcast | Hot | High | Weak | **Yes** |
| D4 | Rain | Mild | High | Weak | **Yes** |
| D5 | Rain | Cool | Normal | Weak | **Yes** |
| D6 | Rain | Cool | Normal | Strong | **No** |
| D7 | Overcast | Cool | Normal | Strong | **Yes** |
| D8 | Sunny | Mild | High | Weak | **No** |
| D9 | Sunny | Cool | Normal | Weak | **Yes** |
| D10 | Rain | Mild | Normal | Weak | **Yes** |
| D11 | Sunny | Mild | Normal | Strong | **Yes** |
| D12 | Overcast | Mild | High | Strong | **Yes** |
| D13 | Overcast | Hot | Normal | Weak | **Yes** |
| D14 | Rain | Mild | High | Strong | **No** |

Out of 14 days: **9 Yes, 5 No.**

### 🟩 BDT Slide 11 — Learning Phase (build all the tables)

**Priors:**
$$P(\text{Play}=Yes) = 9/14, \qquad P(\text{Play}=No) = 5/14$$

**Likelihood tables** (count, then divide by 9 for Yes / by 5 for No):

| Outlook | Play=Yes | Play=No |
|---|---|---|
| Sunny | 2/9 | 3/5 |
| Overcast | 4/9 | 0/5 |
| Rain | 3/9 | 2/5 |

| Temperature | Play=Yes | Play=No |
|---|---|---|
| Hot | 2/9 | 2/5 |
| Mild | 4/9 | 2/5 |
| Cool | 3/9 | 1/5 |

| Humidity | Play=Yes | Play=No |
|---|---|---|
| High | 3/9 | 4/5 |
| Normal | 6/9 | 1/5 |

| Wind | Play=Yes | Play=No |
|---|---|---|
| Strong | 3/9 | 3/5 |
| Weak | 6/9 | 2/5 |

*(How to read one cell: "Outlook=Sunny, Play=Yes → 2/9" means of the 9 Yes-days, 2 were Sunny.)*

### 🟩 BDT Slide 12 — Testing Phase (classify a new day)

**New day:** $\mathbf{x}' = $ (Outlook=Sunny, Temperature=Cool, Humidity=High, Wind=Strong). Will they play?

**Look up the needed probabilities:**

| For Play=**Yes** | For Play=**No** |
|---|---|
| $P(\text{Sunny}\mid Yes) = 2/9$ | $P(\text{Sunny}\mid No) = 3/5$ |
| $P(\text{Cool}\mid Yes) = 3/9$ | $P(\text{Cool}\mid No) = 1/5$ |
| $P(\text{High}\mid Yes) = 3/9$ | $P(\text{High}\mid No) = 4/5$ |
| $P(\text{Strong}\mid Yes) = 3/9$ | $P(\text{Strong}\mid No) = 3/5$ |
| $P(Yes) = 9/14$ | $P(No) = 5/14$ |

**Multiply everything (likelihoods × prior):**
$$P(Yes\mid \mathbf{x}') \propto \tfrac{2}{9}\cdot\tfrac{3}{9}\cdot\tfrac{3}{9}\cdot\tfrac{3}{9}\cdot\tfrac{9}{14} = \mathbf{0.0053}$$
$$P(No\mid \mathbf{x}') \propto \tfrac{3}{5}\cdot\tfrac{1}{5}\cdot\tfrac{4}{5}\cdot\tfrac{3}{5}\cdot\tfrac{5}{14} = \mathbf{0.0206}$$

### ⭐ Decision
$0.0206 > 0.0053$, so $P(Yes\mid\mathbf{x}') < P(No\mid\mathbf{x}')$.
**→ Label $\mathbf{x}'$ as "No" (won't play tennis).** ✅

> 💡 **Exam technique:** (1) Write the priors. (2) For each class, multiply the prior by each feature's likelihood. (3) Compare the two products. (4) Bigger wins. You do NOT need to normalize (divide by evidence) unless the question asks for the actual probability. These are "scores," not true probabilities, but the bigger score wins either way.

---

## 🟩 BDT Slide 13 — Issue 1 & 2: Independence violation + Zero-Probability Problem

### Issue 1: Violation of the Independence Assumption
- In the real world, features are often correlated: $P(X_1,\dots,X_n\mid C) \neq P(X_1\mid C)\cdots P(X_n\mid C)$.
- **But** Naïve Bayes works surprisingly well anyway! (Because for *classification* we only need the right *ranking* of classes, not exact probabilities.)

### Issue 2: The Zero-Conditional-Probability Problem ⭐
**The problem:** if a particular attribute value *never appeared* with a class in training, its estimated probability is **0**. Since we **multiply** all the probabilities, one zero makes the *entire product zero* — wiping out all other evidence!
$$\hat P(x_1\mid c_i)\cdots \hat P(a_{jk}\mid c_i)\cdots \hat P(x_n\mid c_i) = 0 \quad\text{(if any one term is 0)}$$
*(Example: in the PlayTennis table, $P(\text{Overcast}\mid No) = 0/5 = 0$. Any "No" prediction involving Overcast would be killed to 0.)*

### The fix: Laplace / m-estimate smoothing
Add a small "virtual" count so nothing is ever exactly zero:
$$\boxed{\hat P(X_j = a_{jk}\mid C=c_i) = \frac{n_c + m p}{n + m}}$$
| Symbol | Meaning |
|---|---|
| $n_c$ | # training examples with $X_j=a_{jk}$ **and** class $c_i$ |
| $n$ | # training examples with class $c_i$ |
| $p$ | prior estimate (usually $p = 1/t$ for $t$ possible values of $X_j$) |
| $m$ | weight given to the prior (number of "virtual" examples), $m \ge 1$ |

> 💡 **Intuition:** smoothing pretends you saw $m$ extra "fake" examples spread evenly across all values. So even an unseen value gets a tiny non-zero probability instead of a catastrophic zero. (Simple **Laplace smoothing** = add 1 to every count; it's the special case where $mp=1$. CS229 §4.2.1 writes it as $\frac{1 + \text{count}}{k + n}$ for $k$ possible values.)

---

## 🟩 BDT Slide 14 — Issue 3: Continuous (Numeric) Inputs → Gaussian Naïve Bayes

### The problem
What if a feature is a **continuous number** (e.g. height = 172.4 cm), not a category? You can't make a count table for infinitely many values.

### The fix: model each feature's likelihood with a Normal (Gaussian) distribution
$$\boxed{\hat P(X_j \mid C=c_i) = \frac{1}{\sqrt{2\pi}\,\sigma_{ji}}\exp\!\left(-\frac{(X_j - \mu_{ji})^2}{2\sigma_{ji}^2}\right)}$$
| Symbol | Meaning |
|---|---|
| $\mu_{ji}$ | **mean** of attribute $X_j$ over the training examples in class $c_i$ |
| $\sigma_{ji}$ | **standard deviation** of attribute $X_j$ over the examples in class $c_i$ |

### How it works
- **Learning phase:** for each (attribute, class) pair, compute the mean $\mu$ and std-dev $\sigma$ from the training data. Output: $n\times L$ Gaussian distributions plus the priors $P(C=c_i)$.
- **Test phase:** for a new value, plug it into the Gaussian formula to get its likelihood, then apply the MAP rule as usual.

> 💡 **Intuition:** instead of "how many times did height=172 occur with class Yes?" (impossible for continuous data), we ask "given the bell curve of heights for class Yes (centered at $\mu$, spread $\sigma$), how likely is a height of 172?" The Gaussian formula gives that likelihood. This is called **Gaussian Naïve Bayes**. (This same Gaussian density appears in GDA — CS229 §4.1.)

---

# PART 3 — BAYES OPTIMAL CLASSIFIER & GIBBS ALGORITHM

## 🟦 BBN Slide 7 — Bayes Optimal Classifier (the theoretical best)

### The idea
MAP picks the single best *hypothesis* and uses only that one to classify. But what if we **combine the votes of ALL hypotheses**, each weighted by how believable it is? That's the **Bayes Optimal Classifier** — provably the *best possible* classifier on average (no other method has lower error).

### The formulas
Probability that the new instance's class is $v_j$, combining all hypotheses:
$$P(v_j \mid D) = \sum_{h_i \in H} P(v_j \mid h_i)\,P(h_i \mid D)$$
The Bayes optimal classification = pick the class value with the biggest combined vote:
$$\boxed{\underset{v_j \in V}{\arg\max}\; \sum_{h_i \in H} P(v_j \mid h_i)\,P(h_i \mid D)}$$

> 💡 **MAP vs Bayes Optimal — the crucial difference:** MAP asks *"what does my single best hypothesis say?"* Bayes Optimal asks *"what do ALL hypotheses say, weighted by their believability?"* Because it polls everyone, Bayes Optimal can give a *different* (and better) answer than MAP — see the example below.

---

## 🟦 BBN Slides 8–9 — Solved Example: Bayes Optimal Classifier ⭐⭐⭐

> Another classic exam question. Shows MAP and Bayes Optimal **disagreeing**.

### Given: three hypotheses with posteriors
$$P(h_1\mid D) = 0.4, \quad P(h_2\mid D) = 0.3, \quad P(h_3\mid D) = 0.3$$
So the MAP hypothesis is $h_1$ (highest posterior). ← *If we used MAP only.*

### How each hypothesis classifies the new instance $x$
$$h_1(x) = + \;\;(\oplus), \qquad h_2(x) = - \;\;(\ominus), \qquad h_3(x) = - \;\;(\ominus)$$

These give the per-hypothesis predictions:
| | $P(\oplus\mid h_i)$ | $P(\ominus\mid h_i)$ |
|---|---|---|
| $h_1$ | 1 | 0 |
| $h_2$ | 0 | 1 |
| $h_3$ | 0 | 1 |

### Combine the votes (the Bayes Optimal sum)
**Vote for "+" ($\oplus$):**
$$\sum_i P(\oplus\mid h_i)P(h_i\mid D) = (1)(0.4) + (0)(0.3) + (0)(0.3) = \mathbf{0.4}$$
**Vote for "−" ($\ominus$):**
$$\sum_i P(\ominus\mid h_i)P(h_i\mid D) = (0)(0.4) + (1)(0.3) + (1)(0.3) = \mathbf{0.6}$$

### ⭐ Decision
$0.6 > 0.4$, so the Bayes Optimal classification is **"−" ($\ominus$)**.

> 💡 **The punchline:** The single best hypothesis ($h_1$, the MAP) says **"+"**. But when you let *all three* hypotheses vote (weighted by believability), the two weaker hypotheses ($h_2, h_3$) **gang up** and outvote $h_1$, so the answer flips to **"−"**. **MAP and Bayes Optimal can disagree!** Bayes Optimal is more reliable because it uses *all* the information.

---

## 🟦 BBN Slide 10 — Gibbs Algorithm (the cheap shortcut)

### The problem with Bayes Optimal
It's **expensive**: you must compute the posterior for *every* hypothesis in $H$ and combine all their predictions. If $H$ is huge, that's impractical.

### The Gibbs Algorithm (a lazy approximation)
1. **Pick ONE hypothesis at random**, with probability proportional to its posterior $P(h\mid D)$. *(More believable hypotheses are more likely to be chosen.)*
2. **Use just that one** to classify the new instance.

### The surprising guarantee
> Under certain conditions (e.g. a uniform prior over $H$), the **expected error of Gibbs is at most twice the expected error of the Bayes Optimal classifier.**

> 💡 **Intuition:** Instead of polling everyone (Bayes Optimal, accurate but slow), Gibbs polls *one random person* — but a person chosen smartly (more likely to ask the believable ones). Astonishingly, this lazy method is never worse than 2× the optimal error. A great speed/accuracy trade-off.

| Method | What it does | Cost | Accuracy |
|---|---|---|---|
| **MAP** | Use 1 best hypothesis | Cheap-ish | Good |
| **Bayes Optimal** | Combine ALL hypotheses (weighted vote) | Expensive | Best possible |
| **Gibbs** | Use 1 random hypothesis (drawn by posterior) | Cheapest | ≤ 2× Bayes-optimal error |

---

# PART 4 — BAYESIAN BELIEF NETWORKS (BBN)

## 🟦 BBN Slide 11 — What is a Bayesian Belief Network?

### The motivation
Naïve Bayes assumes **ALL** features are independent (too strong, often wrong). The full joint distribution makes **no** independence assumptions (too expensive). A **Bayesian Belief Network (BBN)** is the smart middle ground: it lets you specify *exactly which* variables depend on which others — capturing *some* dependencies without needing the full giant table.

### Definition
A BBN (a.k.a. **belief network / Bayes net**) is a **Directed Acyclic Graph (DAG)**, written as a pair $\langle V, E\rangle$:
- **$V$ = vertices (nodes):** each is a random variable.
- **$E$ = directed edges (arrows):** each arrow shows **direct dependence** (cause → effect). **No loops/cycles allowed** ("acyclic").

Each node stores:
1. The **name** of its random variable.
2. A **Conditional Probability Table (CPT)** — the probability of this variable's values for every combination of its **parents'** values.

### Two components of a BBN (memorize):
1. **The graph structure** = the conditional independence assumptions (who depends on whom).
2. **The numerical probabilities** = the CPTs (for each variable given its parents).

> 💡 **Analogy:** A BBN is a "cause-and-effect map." Arrows point from causes to effects. "Burglary → Alarm" means a burglary can *cause* the alarm. The CPT at "Alarm" says how likely the alarm is for each combination of its causes (Burglary, Earthquake).

---

## 🟦 BBN Slide 12 — Conditional Independence (formal definition)

> $X$ is **conditionally independent** of $Y$ given $Z$ if, *once you know $Z$*, the value of $Y$ tells you nothing more about $X$:
$$P(X = x_i \mid Y=y_j, Z=z_k) = P(X=x_i\mid Z=z_k) \quad\forall\, x_i, y_j, z_k$$
Compactly:
$$\boxed{P(X\mid Y, Z) = P(X\mid Z)}$$

> 💡 **Example:** Your "wet grass" ($X$) and "carrying an umbrella" ($Y$) seem related — but only because both depend on "rain" ($Z$). **Once you know it rained**, knowing whether someone has an umbrella tells you nothing extra about whether the grass is wet. So grass ⊥ umbrella **given** rain. That's conditional independence.

---

## 🟦 BBN Slide 13 — The Chain Rule for Bayes Nets + Simple Structures

### ⭐ The master formula (factorization)
A Bayes net says: the full joint probability = product of each variable given **only its parents**:
$$\boxed{P(X_1, X_2, \dots, X_N) = \prod_{i} P(X_i \mid \text{parents}(X_i))}$$
This is the whole power of BBNs: it turns a giant joint distribution into a product of small, manageable tables.

### Structure 1: "Common effect" (A → C ← B)
Graph: A and B both point into C.
$$P(A,B,C) = P(C\mid A,B)\,P(A)\,P(B)$$
A and B are independent causes; C depends on both. *(C has no value of its own without A,B.)*

### Structure 2: Absolute independence (A, B, C with no edges)
No arrows at all → everything independent:
$$P(A,B,C) = P(A)\,P(B)\,P(C)$$

---

## 🟦 BBN Slide 14 — "Common cause" structure (A → B, A → C)

Graph: A points to both B and C.
$$P(A,B,C) = P(B\mid A)\,P(C\mid A)\,P(A)$$
- **B and C are conditionally independent given A.**
- Example: A = a disease; B and C = two symptoms. The symptoms are correlated in general, but **given that you have the disease**, the two symptoms occur independently.

> 💡 **The three basic shapes to recognize:**
> - **Common effect** (A→C←B): two causes, one effect ("explaining away").
> - **Common cause** (B←A→C): one cause, two effects (effects independent given cause).
> - **Chain** (A→B→C): a causal sequence.

---

## 🟦 BBN Slides 15–20 — The Burglar Alarm Example ⭐⭐⭐

> THE canonical Bayes net exam problem. Learn the network and both calculations.

### 🟦 BBN Slides 15–16 — The story & variables
You install a burglar alarm. It detects burglaries but also reacts to earthquakes. Two neighbours, John and Mary, call you if they hear it (John sometimes calls for other reasons; Mary sometimes misses it). Goal: estimate the probability of a burglary given who called.

**5 binary variables:**
- **B** = Burglary, **E** = Earthquake, **A** = Alarm, **J** = John calls, **M** = Mary calls.

**Why a Bayes net?** The full joint distribution needs $2^5 = 32$ probabilities. The Bayes net needs far fewer by exploiting independence.

### 🟦 BBN Slide 17 — The network structure
Causal ordering: {Earthquake, Burglary} → {Alarm} → {John, Mary}.
```
   Burglary        Earthquake
        \             /
         ↘           ↙
            Alarm
          ↙        ↘
   JohnCalls      MaryCalls
```
- Burglary & Earthquake both cause the Alarm.
- The Alarm causes John and Mary to call.
- **Key independence:** John and Mary call based only on the **Alarm** — they don't care directly about burglaries/earthquakes. And John/Mary are independent of each other given the Alarm.

### 🟦 BBN Slide 18 — The Conditional Probability Tables (CPTs)
Each node has a CPT with $2^p$ entries ($p$ = number of parents). Probabilities come from expert knowledge, data, or both.

| $P(B)$ | $P(E)$ |
|---|---|
| 0.001 | 0.002 |

**Alarm** (2 parents → 4 rows):
| B | E | $P(A\mid B,E)$ |
|---|---|---|
| T | T | 0.95 |
| T | F | 0.94 |
| F | T | 0.29 |
| F | F | 0.001 |

| A | $P(J\mid A)$ | | A | $P(M\mid A)$ |
|---|---|---|---|---|
| T | 0.90 | | T | 0.70 |
| F | 0.05 | | F | 0.01 |

### 🟦 BBN Slide 19 — Calculation 1: a full joint probability ⭐
**Q:** Probability that the alarm sounded, but NO burglary and NO earthquake, and both John and Mary call?
i.e. find $P(j \wedge m \wedge a \wedge \neg b \wedge \neg e)$.

Use the chain rule (each variable given its parents):
$$P(j, m, a, \neg b, \neg e) = P(j\mid a)\,P(m\mid a)\,P(a\mid \neg b, \neg e)\,P(\neg b)\,P(\neg e)$$
Plug in the CPT numbers:
$$= 0.90 \times 0.70 \times 0.001 \times (1 - 0.001) \times (1 - 0.002)$$
$$= 0.90 \times 0.70 \times 0.001 \times 0.999 \times 0.998 = \boxed{0.00062}$$

> 💡 **The recipe for "find the probability of this exact combination of all variables":** multiply each variable's CPT entry (using its parents' values). For a value that's "true" use the table value; for "false" ($\neg$) use $1 - $ (table value). Here $P(\neg b) = 1 - 0.001 = 0.999$ and $P(\neg e)=1-0.002=0.998$.

### 🟦 BBN Slide 20 — Calculation 2: marginal probability $P(J)$ (John calls)
**Q:** What's the overall probability John calls (regardless of everything else)?

Logic: John calls based on the Alarm, so first we need $P(\text{alarm is true})$, then combine.
$$P(j) = P(j\mid a)P(a) + P(j\mid \neg a)P(\neg a)$$
where $P(a)$ = total probability the alarm goes off, found by summing over all B,E combinations:
$$P(a) = \sum_{B,E} P(a\mid B,E)P(B)P(E) \approx 0.00252$$
Then:
$$P(j) = 0.90 \times 0.00252 + 0.05 \times (1 - 0.00252) \approx 0.90(0.00252) + 0.05(0.9974) = \boxed{0.0521}$$

> 💡 This is **marginalization** = "summing out" the variables you don't care about (here B, E, A) to get the probability of just the one you want (J). It answers "how often does John call in general?"

---

## 🟦 BBN Slide 21 — Why Bayes Nets Save So Much (the payoff)

- **Unconstrained joint distribution** of $n$ binary variables needs $O(2^n)$ probabilities (exponential — explodes fast).
- **A Bayes net** where each node has at most $k$ parents needs only $O(n\,2^k)$ probabilities (linear in $n$!).

> 💡 **The big win:** For the alarm example, the full joint needs $2^5 = 32$ numbers. The Bayes net needs only $1+1+4+2+2 = 10$ numbers. By declaring which variables are independent, we replace one giant table with a few small ones. **This is the entire reason Bayes nets exist.**

---

# PART 5 — BAYESIAN LINEAR REGRESSION ⭐
*(On your syllabus, but NOT in the PPTs — filled in from CS229 §9.4)*

## The idea (Frequentist vs Bayesian view of parameters)

In ordinary (frequentist) regression, we treat the parameters $\theta$ as **fixed but unknown** numbers, and we find one best value via Maximum Likelihood:
$$\theta_{MLE} = \underset{\theta}{\arg\max} \prod_{i=1}^{n} p(y^{(i)} \mid x^{(i)}; \theta)$$

In the **Bayesian view**, we treat $\theta$ itself as a **random variable** with a **prior distribution** $p(\theta)$ that encodes our beliefs *before* seeing data. After seeing data $S = \{(x^{(i)}, y^{(i)})\}$, we update to the **posterior** using Bayes' theorem:

$$\boxed{p(\theta \mid S) = \frac{\left(\prod_{i=1}^{n} p(y^{(i)}\mid x^{(i)}, \theta)\right) p(\theta)}{\int_\theta \left(\prod_{i=1}^{n} p(y^{(i)}\mid x^{(i)}, \theta)\right) p(\theta)\, d\theta}}$$

(Same Bayes pattern: posterior ∝ likelihood × prior. The bottom integral is just the normalizing "evidence".)

## Making a prediction (fully Bayesian)
For a new input $x$, instead of using one $\theta$, we **average over all possible $\theta$**, weighted by the posterior:
$$p(y\mid x, S) = \int_\theta p(y\mid x, \theta)\,p(\theta\mid S)\, d\theta$$
And the predicted value is the expectation $\mathbb{E}[y\mid x, S] = \int_y y\, p(y\mid x, S)\, dy$.

> 💡 **Why this is nice:** instead of betting everything on one parameter estimate, Bayesian regression hedges across *all* plausible parameter values, so it naturally expresses **uncertainty** in its predictions. The downside: the integral is usually **impossible to compute exactly** (high-dimensional).

## The practical shortcut: MAP estimate
Since the full integral is intractable, in practice we approximate the posterior with a single point — its peak — the **MAP estimate**:
$$\boxed{\theta_{MAP} = \underset{\theta}{\arg\max} \prod_{i=1}^{n} p(y^{(i)}\mid x^{(i)}, \theta)\, p(\theta)}$$

This is **identical to the MLE formula except for the extra prior term $p(\theta)$ at the end.**

## ⭐ The beautiful connection: Bayesian prior = Regularization
A common choice of prior is a Gaussian centered at zero: $\theta \sim \mathcal{N}(0, \tau^2 I)$ (i.e. "I believe the weights are probably small"). With this prior, the MAP estimate gives parameters with **smaller norm** than the MLE.

> 💡 **The key insight (often asked):** Doing **MAP with a Gaussian prior is mathematically the same as MLE with $\ell_2$ (ridge) regularization!** The prior "the weights should be small" plays exactly the role of the regularization penalty $\lambda\|\theta\|^2$. This makes the Bayesian MAP estimate **less prone to overfitting** than plain MLE. (E.g. Bayesian logistic regression works well for text classification even when features $d \gg$ examples $n$.)

| Approach | Estimate | Effect |
|---|---|---|
| **MLE** (frequentist) | $\arg\max \prod p(y\mid x,\theta)$ | Can overfit |
| **MAP** (Bayesian point estimate) | $\arg\max \prod p(y\mid x,\theta)\,p(\theta)$ | Prior shrinks weights = regularization |
| **Fully Bayesian** | average over all $\theta$ via posterior | Best uncertainty estimates, but intractable |

---

# PART 6 — CLASSIFICATION ACCURACY METRICS
*(BDT Slides 32–35 — likely a numerical exam question, also matches your PYQ Q2 confusion matrix!)*

## 🟩 BDT Slide 32 — The setup
Train a model on the **train set**, then test on a held-out **test set**. Compare:
- **Actual labels** $y$ (the truth) vs **Predicted labels** $\hat y$ (the model's guesses).
Accuracy metrics measure how close $\hat y$ is to $y$.

## 🟩 BDT Slide 33 — Jaccard Index
Measures overlap between actual set $y$ and predicted set $\hat y$:
$$J(y, \hat y) = \frac{|y \cap \hat y|}{|y \cup \hat y|} = \frac{|y \cap \hat y|}{|y| + |\hat y| - |y \cap \hat y|}$$
**Worked example from slide:** if 8 labels match out of 10 actual + 10 predicted:
$$J = \frac{8}{10 + 10 - 8} = \frac{8}{12} = 0.66$$
- $J = 1.0$ → perfect (sets identical). $J = 0.0$ → no overlap. **Higher = better.**

## 🟩 BDT Slide 34 — Confusion Matrix, Precision, Recall, F1 ⭐⭐⭐
> **This is your PYQ Q2!** Learn these four formulas.

### The four cells of a confusion matrix
| | | **Predicted** | |
|---|---|---|---|
| | | Positive | Negative |
| **Actual** | Positive | **TP** (true positive) | **FN** (false negative) |
| | Negative | **FP** (false positive) | **TN** (true negative) |

- **TP** = correctly predicted positive ("said yes, was yes")
- **TN** = correctly predicted negative ("said no, was no")
- **FP** = wrongly predicted positive ("said yes, was no") — *false alarm*
- **FN** = wrongly predicted negative ("said no, was yes") — *miss*

### The formulas (MEMORIZE)
$$\boxed{\text{Precision} = \frac{TP}{TP + FP}} \qquad \boxed{\text{Recall (Sensitivity)} = \frac{TP}{TP + FN}}$$
$$\boxed{\text{F1-score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}}$$

### Plain meanings
- **Precision** = "of all the times I *predicted* positive, how often was I right?" (Avoids false alarms.)
- **Recall (Sensitivity)** = "of all the *actual* positives, how many did I catch?" (Avoids misses.)
- **F1-score** = the **harmonic mean** of precision and recall — a single balanced score. High only when *both* are high. Ranges 0 (bad) → 1 (perfect).

### Worked example (from the slide's confusion matrix)
Churn=1 is positive. TP=6, FN=9, FP=1, TN=24.
- For Churn=1: Precision $= 6/(6+1) = 0.86$, Recall $= 6/(6+9) = 0.40$, F1 $= 2(0.86\times0.40)/(0.86+0.40) = 0.55$
- For Churn=0: Precision $0.73$, Recall $0.96$, F1 $0.83$
- **Average accuracy ≈ 0.72**

> ⭐ **Multi-class tip (your PYQ Q2 has 3 fruits):** For each class, treat it as "positive" and everything else as "negative." Then TP = that class's diagonal cell; FP = sum of its column minus TP; FN = sum of its row minus TP. Compute precision/recall/F1 per class, then average. Do this once per class.

## 🟩 BDT Slide 35 — Log Loss (for probability outputs)
Used when the classifier outputs a **probability** (between 0 and 1), not a hard label:
$$\text{LogLoss} = -\frac{1}{n}\sum \big(y\,\log(\hat y) + (1-y)\log(1-\hat y)\big)$$
- $y$ = actual label (0 or 1), $\hat y$ = predicted probability.
- **LOWER is better** (0 = perfect). It heavily punishes confident-but-wrong predictions (e.g. predicting 0.99 when truth is 0).

> 💡 This is the same **cross-entropy** formula from logistic regression / neural networks! "Log loss" and "binary cross-entropy" are two names for the same thing.

---

# 📝 EXAM CHEAT-SHEET (last-minute revision)

## The formulas you MUST know
| Concept | Formula |
|---|---|
| **Bayes' Rule** | $P(C\mid X) = \dfrac{P(X\mid C)P(C)}{P(X)}$, i.e. Posterior = Likelihood × Prior / Evidence |
| **ML hypothesis** | $h_{ML} = \arg\max_h P(D\mid h)$ |
| **MAP hypothesis** | $h_{MAP} = \arg\max_h P(D\mid h)P(h)$ |
| **ML = MAP when** | all priors $P(h_i)$ are equal |
| **Naïve Bayes rule** | pick class maximizing $P(c)\prod_j P(x_j\mid c)$ |
| **Laplace/m-smoothing** | $\hat P = \dfrac{n_c + mp}{n + m}$ (avoids zero probabilities) |
| **Gaussian NB likelihood** | $\dfrac{1}{\sqrt{2\pi}\sigma}\exp\!\big(-\frac{(x-\mu)^2}{2\sigma^2}\big)$ |
| **Bayes Optimal** | $\arg\max_{v_j}\sum_{h_i} P(v_j\mid h_i)P(h_i\mid D)$ |
| **Bayes net factorization** | $P(X_1,\dots,X_N) = \prod_i P(X_i\mid \text{parents}(X_i))$ |
| **MAP regression** | $\arg\max_\theta \prod_i p(y^{(i)}\mid x^{(i)},\theta)\,p(\theta)$ = MLE + prior = regularization |
| **Precision** | $TP/(TP+FP)$ |
| **Recall** | $TP/(TP+FN)$ |
| **F1** | $2\,PR/(P+R)$ |
| **Jaccard** | $\lvert y\cap\hat y\rvert / \lvert y\cup\hat y\rvert$ |
| **Log Loss** | $-\frac1n\sum [y\log\hat y + (1-y)\log(1-\hat y)]$ |

## Concept one-liners
- **Discriminative** learns $P(C\mid X)$ directly; **Generative** learns $P(X\mid C)$ & $P(C)$ then flips via Bayes. Naïve Bayes is generative.
- **"Naïve"** = assumes features are conditionally independent given the class (lets us multiply per-feature probabilities).
- **MAP** = ML + prior. They agree when priors are uniform.
- **Zero-probability problem:** one unseen value → whole product = 0. Fix with **smoothing**.
- **Bayes Optimal** = weighted vote of ALL hypotheses (theoretical best, expensive). **Gibbs** = pick one random hypothesis (cheap, ≤ 2× optimal error).
- **Bayes net** = DAG capturing *some* dependencies; cuts probabilities from $O(2^n)$ to $O(n2^k)$.
- **Conditional independence** $P(X\mid Y,Z)=P(X\mid Z)$: given $Z$, $Y$ adds nothing about $X$.
- **Bayesian regression:** $\theta$ is random; Gaussian prior on $\theta$ = $\ell_2$ regularization = less overfitting.
- **Precision** = don't cry wolf; **Recall** = don't miss the wolf; **F1** = balance both.

## Likely exam questions (based on slides + your PYQ)
1. **Naïve Bayes on PlayTennis** (or similar table) — classify a new instance. ⭐ (BDT 10–12)
2. **MAP cancer-test calculation** — apply Bayes, explain base-rate. ⭐ (BBN 5)
3. **Bayes Optimal Classifier** — combine hypothesis votes, show it can differ from MAP. ⭐ (BBN 8–9)
4. **Bayesian Belief Network** — draw/interpret the graph, compute a joint or marginal probability (burglar alarm style). ⭐ (BBN 17–20)
5. **Confusion matrix** — compute Precision, Recall, F1 (your PYQ Q2!). ⭐ (BDT 34)
6. **Explain Naïve assumption / why it works / zero-probability fix.** (BDT 8, 13)
7. **Difference: ML vs MAP, Discriminative vs Generative, Bayes Optimal vs Gibbs.** (definitions)
8. **Derive/explain Bayes' theorem** and name posterior/likelihood/prior/evidence. (BBN 3, BDT 6)
9. **Gaussian Naïve Bayes** for continuous features. (BDT 14)

---

*Good luck! 🍀 Master the 5 worked examples (PlayTennis, Cancer MAP, Bayes Optimal vote, Burglar Alarm, Confusion Matrix) and you've covered the bulk of the marks.*

---
---

# 🧮 SOLVED TUTORIAL QUESTIONS (Bayesian) — cross-verified by computation ✅

> These are the official Practice Tutorial questions with **full step-by-step solutions**. Every number below was checked by direct calculation. These are the closest thing to the real exam — learn them cold.

---

## ⭐⭐⭐ Tutorial 3, Q1 — Naïve Bayes: "Buys_computer" (THE classic)

**Dataset:** 14 examples, attributes = Age, Income, Student, Credit_rating; target = Buys_computer.
**Classify:** X = (Age ≤30, Income = medium, Student = yes, Credit_rating = fair).

### TRAINING PHASE — compute priors and likelihoods

**Priors** $P(C_i)$ (out of 14 examples: 9 Yes, 5 No):
$$P(\text{Yes}) = 9/14 = 0.643, \qquad P(\text{No}) = 5/14 = 0.357$$

**Likelihoods** $P(\text{attribute} \mid C_i)$ — count and divide (by 9 for Yes, by 5 for No):
| Attribute value | P( · \| Yes) | P( · \| No) |
|---|---|---|
| Age ≤30 | 2/9 = 0.222 | 3/5 = 0.6 |
| Income = medium | 4/9 = 0.444 | 2/5 = 0.4 |
| Student = yes | 6/9 = 0.667 | 1/5 = 0.2 |
| Credit = fair | 6/9 = 0.667 | 2/5 = 0.4 |

### TESTING PHASE — multiply likelihoods, then × prior

**Likelihood of X for each class:**
$$P(X \mid \text{Yes}) = 0.222 \times 0.444 \times 0.667 \times 0.667 = \mathbf{0.044}$$
$$P(X \mid \text{No}) = 0.6 \times 0.4 \times 0.2 \times 0.4 = \mathbf{0.019}$$

**Multiply by prior:**
$$P(X\mid\text{Yes})\,P(\text{Yes}) = 0.044 \times 0.643 = \mathbf{0.028}$$
$$P(X\mid\text{No})\,P(\text{No}) = 0.019 \times 0.357 = \mathbf{0.007}$$

### ⭐ Decision: $0.028 > 0.007$ → **X belongs to class "Buys_computer = YES"** ✅

---

## ⭐⭐⭐ Tutorial 3, Q3 — Gaussian Naïve Bayes (continuous features)

**Data:** Class A = {10, 11, 8, 10}, Class B = {14, 11, 9, 13}. Priors: P(A)=0.4, P(B)=0.6.
**Classify:** (i) X1 = 5, (ii) X2 = 12. Use the Gaussian likelihood.

### Step 1 — Mean and variance of each class
$$\mu_A = \frac{10+11+8+10}{4} = 9.75, \qquad \mu_B = \frac{14+11+9+13}{4} = 11.75$$
Using sample variance $\sigma^2 = \frac{1}{n-1}\sum(x-\mu)^2$:
$$\sigma_A^2 = \tfrac{1}{3}[(0.25)^2+(1.25)^2+(-1.75)^2+(0.25)^2] = \tfrac{1}{3}(4.75) = 1.583$$
$$\sigma_B^2 = \tfrac{1}{3}[(2.25)^2+(-0.75)^2+(-2.75)^2+(1.25)^2] = \tfrac{1}{3}(14.75) = 4.917$$

### Step 2 — Gaussian likelihood formula
$$P(x\mid C) = \frac{1}{\sqrt{2\pi\sigma_C^2}}\exp\!\left(-\frac{(x-\mu_C)^2}{2\sigma_C^2}\right)$$

### Step 3 — For X1 = 5: compute likelihood × prior for each class
$$P(5\mid A)\,P(A): \;\frac{1}{\sqrt{2\pi(1.583)}}\exp\!\left(-\frac{(5-9.75)^2}{2(1.583)}\right)\times 0.4 \approx 1.02\times10^{-4}$$
$$P(5\mid B)\,P(B): \;\frac{1}{\sqrt{2\pi(4.917)}}\exp\!\left(-\frac{(5-11.75)^2}{2(4.917)}\right)\times 0.6 \approx 1.05\times10^{-3}$$
B-score $>$ A-score → **X1 = 5 belongs to class B** ✅

### Step 4 — For X2 = 12:
$$P(12\mid A)\,P(A) \approx 0.0256, \qquad P(12\mid B)\,P(B) \approx 0.1073$$
B-score $>$ A-score → **X2 = 12 belongs to class B** ✅

> 💡 **Why B both times?** X1=5 is far below both means but *relatively* closer (in std-dev terms) to B's wide spread; X2=12 sits almost exactly on B's mean (11.75). Plus B has the higher prior (0.6). So B wins both. *(Note: even with population variance $\frac1n$ the answer is still B both times — the conclusion is robust.)*

---

## ⭐⭐ Tutorial 5, Q2 — Bayesian Belief Network (E → S ← M → B)

**Network:** E and M both point to S; M also points to B. (So S has parents {E, M}; B has parent {M}.)
**CPTs:** P(+e)=0.4; P(+m)=0.1; P(+b\|+m)=1.0, P(+b\|−m)=0.1; and a full P(S\|E,M) table.

### (a) Compute P(−e, −s, −m, −b)
Use the chain rule (each variable given its parents):
$$P(-e,-s,-m,-b) = P(-e)\,P(-m)\,P(-s\mid -e,-m)\,P(-b\mid -m)$$
Plug in: P(−e)=0.6, P(−m)=0.9, P(−s\|−e,−m)=0.9 (from the table row −e,−m,−s), P(−b\|−m)=0.9:
$$= 0.6 \times 0.9 \times 0.9 \times 0.9 = \boxed{0.4374}$$ ✅

### (b) Compute P(+m | +b) — uses Bayes' theorem
$$P(+m\mid +b) = \frac{P(+b\mid +m)\,P(+m)}{P(+b)}$$
First find the evidence P(+b) by summing over M:
$$P(+b) = P(+b\mid +m)P(+m) + P(+b\mid -m)P(-m) = (1.0)(0.1) + (0.1)(0.9) = 0.19$$
Then:
$$P(+m\mid +b) = \frac{(1.0)(0.1)}{0.19} = \boxed{0.5263}$$ ✅

> 💡 **The two patterns to recognize:** (a) "find the probability of a full specific combination" → multiply each node's CPT entry using its parents (chain rule). (b) "find P(cause \| effect)" → Bayes' theorem, and compute the denominator P(effect) by summing over the hidden parent.

---

## ⭐⭐ Tutorial 5, Q3 / PYQ Q3(a)-style — Markov Chain (share purchasing)

> *(Markov chains aren't in your 5 official topics, but this exact question appears on your PYQ and Tutorial 5, so here it is.)*

**Problem:** Mr. X buys share A today. Transition probabilities given. Find P(buys A two days from now).

### Step 1 — Build the transition matrix P (columns = today, rows = tomorrow)
$$P = \begin{bmatrix} 0.6 & 0.4 & 0.2 \\ 0.3 & 0.3 & 0.5 \\ 0.1 & 0.3 & 0.3 \end{bmatrix}$$
*(Column 1 = "if A today": 0.6 A, 0.3 B, 0.1 C; etc. Each column sums to 1.)*

### Step 2 — Initial state vector (A today)
$$x^{(0)} = \begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix}$$

### Step 3 — One day forward: $x^{(1)} = P x^{(0)}$
$$x^{(1)} = \begin{bmatrix} 0.6 \\ 0.3 \\ 0.1 \end{bmatrix}$$

### Step 4 — Two days forward: $x^{(2)} = P x^{(1)}$
$$x^{(2)} = \begin{bmatrix} 0.6(0.6)+0.4(0.3)+0.2(0.1) \\ 0.3(0.6)+0.3(0.3)+0.5(0.1) \\ 0.1(0.6)+0.3(0.3)+0.3(0.1) \end{bmatrix} = \begin{bmatrix} 0.5 \\ 0.32 \\ 0.18 \end{bmatrix}$$

### ⭐ Answer: P(buys share A in 2 days) = **0.5 (50%)** ✅

> 💡 **The recipe:** start with a one-hot vector for today's state, then multiply by the transition matrix **once per day**. After $t$ multiplications, read off the probability of the state you want. (This is the same "matrix × vector, repeated" idea as Markov decision processes and PageRank.)

---

## 📌 Bonus — PYQ Q3(a) "Tesla/Apple/Amazon" (same Markov method)
The PYQ has a 3-stock version: Ms. Y invests in Tesla today; you're given the day-to-day switching probabilities between Tesla, Apple, Amazon, and asked for P(invests in Apple **two days from now**). **Identical method:** build the 3×3 transition matrix from the percentages, set $x^{(0)}$ = (Tesla=1, Apple=0, Amazon=0), compute $x^{(2)} = P\,P\,x^{(0)}$, and read off the Apple entry. Just be careful to put each "from→to" probability in the right cell (columns = the state you're coming from).
