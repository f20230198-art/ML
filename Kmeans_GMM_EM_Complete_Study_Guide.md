# 🎯 Unsupervised Learning: K-means, Gaussian Mixtures & EM — Complete Slide-by-Slide Study Guide

> **Course:** Machine Learning (CS F464) — BITS Pilani Dubai (Week 12)
> **PPT:** ML_K-means_GM.pdf (29 slides)
> **Reference for gaps/formulas:** CS229 Stanford Notes (Ch. 10 K-means, Ch. 11 EM & Mixture of Gaussians)
> **Goal:** Explain *every* slide, *every* equation, *why* it works — plain-English (15-year-old level), with the K-means numerical fully solved and exam tips.

---

## 📋 How to use this guide

I go **slide by slide** (slide number in the heading like `🟦 Slide 8`). For each: plain-English meaning, equations broken down, intuition/analogies, solved working, and ⭐ exam tips.

> 🎯 **Highest-yield for the exam:**
> 1. ⭐⭐⭐ **The K-means worked example (Slides 6–11)** — a guaranteed numerical question. I've solved every iteration with all the distance arithmetic.
> 2. ⭐ **The K-means algorithm (5 steps) + convergence criteria (Slide 5).**
> 3. ⭐ **Distance measures (Slides 12–13)** — Manhattan, Euclidean, Chebyshev — with the worked $x=[7,3,5], y=[3,2,6]$ examples.
> 4. ⭐ **EM algorithm (E-step / M-step) for GMM (Slides 19–27)** and the **K-means vs GMM (hard vs soft)** comparison (Slide 18).

---

# PART 0 — The Big Picture (read this first)

Everything before this topic was **supervised learning** — you had labelled data (inputs *and* the correct answers) and learned to predict the answer. **Unsupervised learning is different: there are NO labels.** You just have a pile of data points and you must find structure in it *yourself*.

This PPT covers two unsupervised tasks:
1. **Clustering** — group similar points together into "clusters" (no labels given).
   - **K-means** = the simple, fast "hard" clustering method.
   - **Gaussian Mixture Models (GMM) + EM** = the smarter, probabilistic "soft" clustering method.
2. **Dimensionality reduction** — squeeze many features into fewer (the slide mentions **PCA**, but the PPT body doesn't develop it — see the note at the end).

```
Supervised:    data + labels  →  predict labels
Unsupervised:  data only      →  discover structure (clusters / lower dimensions)
```

> 💡 **One-line difference:** *Classification* puts data into **known** boxes (labels given in advance). *Clustering* **invents the boxes itself** by grouping similar points — then you can name them afterwards.

---

# 🟦 Slide 1 — Title
*Machine Learning CS F464, Week 12, Dr. Pranav M. Pawar.* Nothing to learn.

# 🟦 Slide 2 — Contents (roadmap)
- **Unsupervised Learning**
  - **Clustering** → K-means → Mixture of Gaussians + Expectation Maximization (EM)
  - **Dimensionality reduction** → PCA

---

# 🟦 Slide 3 — Clustering: Supervised vs Unsupervised Classification

### The key distinction
- **Classification** = assigning a class label to unclassified cases.
- **Supervised classification:** the set of possible classes is **known in advance** (you're told "these are cats, those are dogs").
- **Unsupervised classification:** the set of possible classes is **NOT known**. You group the data first, *then* (optionally) give each group a name afterwards.
- **Unsupervised classification = CLUSTERING.**

The slide contrasts two cat pictures: one where every cat is pre-labelled (supervised — "The Grumpy One", "The Shy One"...) vs a big pile of unlabelled cats you must group yourself (unsupervised).

> 💡 **Analogy:** Supervised = sorting laundry into labelled drawers ("socks", "shirts"). Unsupervised/clustering = someone dumps a mixed pile and says "make sensible groups" — you decide the groups by what looks similar, then label them later.

---

# 🟦 Slide 4 — K-means Clustering: Definition

### What K-means is
- An **unsupervised, iterative** clustering technique.
- It **partitions** the dataset into **$k$ predefined distinct clusters** (you choose $k$ beforehand).
- A **cluster** = a collection of data points that are similar to each other.

### The goal — it partitions data so that:
1. **Each data point belongs to the cluster with the nearest mean (centroid).**
2. Points in the **same** cluster are **very similar** (high similarity).
3. Points in **different** clusters are **very dissimilar** (high dissimilarity).

> 💡 **Intuition:** K-means tries to draw $k$ "team flags" (centroids) on the map, and assigns every point to its nearest flag. Then it moves each flag to the middle of its team, and repeats — until the flags stop moving. The result: tight, well-separated groups. **"K"** = how many groups; **"means"** = each group is represented by its average (mean) point.

---

# 🟦 Slide 5 — The K-means Algorithm (5 steps) ⭐⭐

> **Memorize these steps — guaranteed exam question ("Write/explain the K-means algorithm").**

**Input:** Dataset $D$ with $n$ objects, and $k$ = number of clusters.
**Output:** A set of $k$ clusters.

**Steps:**
1. **Randomly choose $k$ objects** from $D$ as the **initial cluster centroids**.
2. **For each object in $D$:**
   - Compute the **distance** between the object and all $k$ centroids.
   - **Assign** the object to the **closest** centroid's cluster.
3. **Recompute** the "cluster centers" (the mean of each cluster) → these become the **new centroids**.
4. **Repeat steps 2–3** until the **convergence criterion** is satisfied.
5. **Stop.**

### ⭐ Convergence criteria (when to stop — common exam point)
Stop when **any** of these happens:
- The **maximum number of iterations** is reached.
- **No change** in centroid values in any cluster.
- **No (or insignificant) movement** of objects from one cluster to another.
- **Cluster quality** reaches an acceptable level.

> 💡 **The loop in one sentence:** *Assign each point to its nearest centroid → move each centroid to the average of its points → repeat until nothing changes.* The two repeating actions (assign, then update) are the heart of K-means (and, as Slide 19 shows, exactly the "E-step" and "M-step" of EM!).

---

# 🟦 Slides 6–11 — FULL WORKED K-MEANS EXAMPLE ⭐⭐⭐

> **THE numerical you must master.** I solve every step with all arithmetic. The dataset has 7 points, $k=2$, Euclidean distance.

### 🟦 Slide 6 — The data
Cluster these 7 individuals into **2 clusters ($k=2$)**:

| Individual | Variable 1 (x) | Variable 2 (y) |
|---|---|---|
| 1 | 1.0 | 1.0 |
| 2 | 1.5 | 2.0 |
| 3 | 3.0 | 4.0 |
| 4 | 5.0 | 7.0 |
| 5 | 3.5 | 5.0 |
| 6 | 4.5 | 5.0 |
| 7 | 3.5 | 4.5 |

### 🟦 Slide 7 — Step 1: Initialization (pick starting centroids)
Randomly pick 2 starting centroids:
- **$m_1 = (1.0, 1.0)$** ← Individual 1 (this is Group 1)
- **$m_2 = (5.0, 7.0)$** ← Individual 4 (this is Group 2)

### 🟦 Slide 8 — Step 2: Assign each point + recompute centroids (Iteration 1)

**Distance formula (Euclidean):** $d = \sqrt{(x_1-x_2)^2 + (y_1-y_2)^2}$

Example calculations for Individual 2 (1.5, 2.0):
$$d(m_1, 2) = \sqrt{|1.0-1.5|^2 + |1.0-2.0|^2} = \sqrt{0.25 + 1} = \sqrt{1.25} = \mathbf{1.12}$$
$$d(m_2, 2) = \sqrt{|5.0-1.5|^2 + |7.0-2.0|^2} = \sqrt{12.25 + 25} = \sqrt{37.25} = \mathbf{6.10}$$
Since $1.12 < 6.10$, Individual 2 goes to **Cluster 1**.

**The full distance table (each point to each centroid):**
| Individual | Dist to Centroid 1 (1,1) | Dist to Centroid 2 (5,7) | Assigned to |
|---|---|---|---|
| 1 | **0** | 7.21 | Cluster 1 |
| 2 | **1.12** | 6.10 | Cluster 1 |
| 3 | **3.61** | 3.61 | Cluster 1 (tie → goes to 1) |
| 4 | 7.21 | **0** | Cluster 2 |
| 5 | 4.72 | **2.5** | Cluster 2 |
| 6 | 5.31 | **2.06** | Cluster 2 |
| 7 | 4.30 | **2.92** | Cluster 2 |

**Result:** Cluster 1 = {1, 2, 3}, Cluster 2 = {4, 5, 6, 7}.

**Recompute new centroids** (average the points in each cluster):
$$m_1 = \left(\tfrac{1.0+1.5+3.0}{3}, \tfrac{1.0+2.0+4.0}{3}\right) = (1.83, 2.33)$$
$$m_2 = \left(\tfrac{5.0+3.5+4.5+3.5}{4}, \tfrac{7.0+5.0+5.0+4.5}{4}\right) = (4.12, 5.38)$$

### 🟦 Slide 9 — Step 3: Reassign with new centroids (Iteration 2)
Using $m_1 = (1.83, 2.33)$ and $m_2 = (4.12, 5.38)$, recompute all distances:

| Individual | Dist to Centroid 1 | Dist to Centroid 2 | Assigned to |
|---|---|---|---|
| 1 | **1.57** | 5.38 | Cluster 1 |
| 2 | **0.47** | 4.28 | Cluster 1 |
| 3 | 2.04 | **1.78** | Cluster 2 ← **moved!** |
| 4 | 5.64 | **1.84** | Cluster 2 |
| 5 | 3.15 | **0.73** | Cluster 2 |
| 6 | 3.78 | **0.54** | Cluster 2 |
| 7 | 2.74 | **1.08** | Cluster 2 |

**Result:** Cluster 1 = {1, 2}, Cluster 2 = {3, 4, 5, 6, 7}. (Individual 3 switched clusters!)

**Recompute new centroids:**
$$m_1 = \left(\tfrac{1.0+1.5}{2}, \tfrac{1.0+2.0}{2}\right) = (1.25, 1.5)$$
$$m_2 = \left(\tfrac{3.0+5.0+3.5+4.5+3.5}{5}, \tfrac{4.0+7.0+5.0+5.0+4.5}{5}\right) = (3.9, 5.1)$$

### 🟦 Slide 10 — Step 4: Check convergence (Iteration 3)
Using $m_1 = (1.25, 1.5)$ and $m_2 = (3.9, 5.1)$, recompute distances:

| Individual | Dist to Centroid 1 | Dist to Centroid 2 | Assigned to |
|---|---|---|---|
| 1 | **0.56** | 5.02 | Cluster 1 |
| 2 | **0.56** | 3.92 | Cluster 1 |
| 3 | 3.05 | **1.42** | Cluster 2 |
| 4 | 6.66 | **2.20** | Cluster 2 |
| 5 | 4.16 | **0.41** | Cluster 2 |
| 6 | 4.78 | **0.61** | Cluster 2 |
| 7 | 3.75 | **0.72** | Cluster 2 |

**Result:** Cluster 1 = {1, 2}, Cluster 2 = {3, 4, 5, 6, 7}.

### ⭐ This is the SAME as the previous iteration → **no change** → CONVERGED! Stop.

**Final answer: 2 clusters → {1, 2} and {3, 4, 5, 6, 7}.**

### 🟦 Slide 11 — The Plot
The final plot shows the two clusters circled:
- **Cluster 1 (bottom-left):** points (1,1) and (1.5,2) — the two "small" points.
- **Cluster 2 (top-right):** points (3,4), (5,7), (3.5,5), (4.5,5), (3.5,4.5) — the five "big" points.

> ⭐ **Exam technique for K-means numericals:**
> 1. **State** the initial centroids and the distance metric.
> 2. For **each iteration**: build a table of every point's distance to every centroid; assign each point to its nearest; **recompute** centroids as the mean of each cluster.
> 3. **Repeat** until the cluster assignments stop changing.
> 4. **State** the final clusters.
> *Show your distance arithmetic for at least one or two points (e.g. write $\sqrt{0.25+1}=1.12$). The squaring/√/averaging is where the marks are.*

---

# 🟦 Slides 12–13 — Distance Measures ⭐⭐

> Memorize all three. The PPT gives the same vector example $x=[7,3,5]$, $y=[3,2,6]$ for each.

### 🟦 Slide 12 — Manhattan & Euclidean

**1. Manhattan Distance (L1 Norm)** — a.k.a. "taxicab" / "city-block":
$$d = \sum_{i=1}^{n}|x_i - y_i|$$
Sum of **absolute** differences. No squaring.
**Example:** $|7-3| + |3-2| + |5-6| = 4 + 1 + 1 = \mathbf{6}$.

**2. Euclidean Distance (L2 Norm)** — the straight-line distance (default):
$$d(x,y) = \sqrt{\sum_{i=1}^{n}(x_i - y_i)^2}$$
**Example:** $\sqrt{(7-3)^2 + (3-2)^2 + (5-6)^2} = \sqrt{16+1+1} = \sqrt{18} \approx \mathbf{2.426}$.

### 🟦 Slide 13 — Chebyshev Distance (L∞ Norm)
$$d(x,y) = \max_{\forall i}\{|x_i - y_i|\}$$
Take the **single biggest** absolute difference (instead of summing them).
**Example:** $\max\{|7-3|, |3-2|, |5-6|\} = \max\{4, 1, 1\} = \mathbf{4}$.

> 💡 **How to remember the three:**
> - **Manhattan (L1):** *add up* the absolute differences (walking along a grid).
> - **Euclidean (L2):** *square, sum, square-root* (straight line, crow flies).
> - **Chebyshev (L∞):** take the *maximum* single difference (like a king moving on a chessboard).
> Note from the slide: $L_\infty < L_1$ (the max of differences is always ≤ the sum of differences).

| Distance | Formula | Example ($x=[7,3,5],y=[3,2,6]$) |
|---|---|---|
| Manhattan (L1) | $\sum\lvert x_i-y_i\rvert$ | 6 |
| Euclidean (L2) | $\sqrt{\sum(x_i-y_i)^2}$ | 2.426 |
| Chebyshev (L∞) | $\max\lvert x_i-y_i\rvert$ | 4 |

---

# 🟦 Slide 13b — K-means Objective Function $J$ ⭐

K-means formally tries to **minimise the total squared distance** between each data point and the centroid of the cluster it belongs to:

$$J = \sum_{i=1}^{K}\ \sum_{x \in C_i}\ \lVert x - \mu_i \rVert^2$$

- $K$ = number of clusters
- $C_i$ = the $i$-th cluster (set of points assigned to it)
- $x$ = a data point in cluster $C_i$
- $\mu_i$ = centroid of cluster $i$

> 💡 Every "assign → update" iteration drives $J$ **down**; the algorithm stops when $J$ can't decrease any further (centroids stop moving). This $J$ is also called the **within-cluster sum of squares (WCSS)**.

---

# 🟦 Slide 14 — K-means: Advantages & Disadvantages ⭐

> Common exam question. Learn both lists.

### Advantages
- **Efficient and fast.** Time complexity is **$O(t \cdot k \cdot n)$** where $n$ = number of points, $k$ = number of clusters, $t$ = number of iterations.

### Disadvantages
- With **few data points**, the **initial grouping strongly determines** the final clusters.
- **$k$ must be chosen in advance** (you have to know/guess the number of clusters).
- **Doesn't give the same result every run** — results depend on the **random initial centroids.**
- The result can change if data is **input in a different order** (when data is scarce).
- **Sensitive to the initial conditions** — different starting centroids → different final clusters.
- **Each point belongs to only ONE cluster** ("hard" assignment). ❗ Problem: what about points that genuinely lie between two groups (common/overlapping points)? → *This is exactly the limitation that Gaussian Mixtures + EM fix (next section).*

> 💡 **The key weakness that motivates GMM:** K-means forces every point into exactly one cluster — a **hard** decision. But a point sitting halfway between two clusters *should* be allowed to say "I'm 60% cluster A, 40% cluster B." K-means can't do that. **Gaussian Mixture Models can** (soft assignment). That's the whole reason the lecture moves on to GMM.

---

# 🟦 Slide 15 — Mixture of Gaussians: What is a Gaussian?

### Recap of the Gaussian (Normal) distribution
A **Gaussian** is the classic "bell curve." A random variable $x$ in class $C$ with mean $\mu_c$ and variance $\sigma_c^2$ has the probability density:
$$\mathcal{N}(x; \mu_c, \sigma_c^2) = \frac{1}{\sqrt{2\pi\sigma_c^2}}\exp\!\left(\frac{-(x-\mu_c)^2}{2\sigma_c^2}\right)$$

Using Bayes' theorem (links back to your Bayesian topic):
$$P(C\mid x) \propto p(x\mid C)P(C) \propto \mathcal{N}(x; \mu_c, \sigma_c^2)\,P(C)$$
where $p(x\mid C)$ is the **likelihood** of class $C$ given observation $x$.

### Estimating the Gaussian's parameters from data
$$\mu_c = \frac{\sum_{i=1}^{n} x_i}{n} \qquad\text{(the mean = average of the points)}$$
$$\sigma_c^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i - \mu_c)^2 \qquad\text{(the variance = average squared distance from the mean)}$$

The multivariate version (for vectors) is written $p(X) = \mathcal{N}(X \mid \mu, \Sigma)$, where $\mu$ = **mean** (center) and $\Sigma$ = **covariance** (spread/shape).

> 💡 **Plain meaning:** A Gaussian is a "blob" of probability. The **mean $\mu$** says *where* the blob is centered; the **variance $\sigma^2$ / covariance $\Sigma$** says *how wide/stretched* the blob is. A small variance = tight blob; large variance = spread-out blob.

---

# 🟦 Slides 16–17 — Building up the Gaussian Mixture ⭐

A **Gaussian Mixture Model (GMM)** = **adding several Gaussian blobs together** to describe data that has multiple clusters.

### 🟦 Slide 16 — Mixtures with same vs different variance
- **Same variance:** $p(X) = \mathcal{N}(X\mid\mu,\Sigma) + \mathcal{N}(X\mid\mu,\Sigma)$ → two identical-width blobs.
- **Different variance:** $p(X) = \mathcal{N}(X\mid\mu_1,\Sigma_1) + \mathcal{N}(X\mid\mu_2,\Sigma_2)$ → two blobs of different widths/shapes.

### 🟦 Slide 17 — Adding mixing coefficients (the full definition)
Real mixtures also weight each blob by how "big"/important it is. The weight is the **mixing coefficient $\pi_k$**:
$$p(X) = \pi_1 \mathcal{N}(X\mid\mu_1,\Sigma_1) + \pi_2 \mathcal{N}(X\mid\mu_2,\Sigma_2)$$
with the constraint that the weights sum to 1:
$$\sum_{k=1}^{K}\pi_k = 1$$
*(Example in slide: $\pi_1 = 0.7$, $\pi_2 = 0.3$ — the first blob accounts for 70% of the data, the second 30%.)*

### ⭐ The general definition of a Gaussian Mixture ($K$ components):
$$\boxed{p(X) = \sum_{k=1}^{K}\pi_k\, \mathcal{N}(X\mid\mu_k, \Sigma_k)}$$

Each component $k$ has 3 things: a **mean $\mu_k$**, a **covariance $\Sigma_k$**, and a **mixing coefficient $\pi_k$**.

> 💡 **Intuition:** Imagine the data was made by a machine that, for each point, first *rolls a weighted die* (the $\pi_k$'s decide which Gaussian to use), then *draws the point from that Gaussian's blob*. GMM tries to reverse-engineer this: find the blobs ($\mu_k, \Sigma_k$) and the die weights ($\pi_k$) that best explain the data. The **mixing coefficient $\pi_k$** is just "the prior probability that a random point came from blob $k$."

### How does a GMM *generate* new data? (2 steps — exam-ready)
GMM is a **generative model**, so it can produce brand-new points:
1. **Choose one Gaussian component** $k$ at random, according to the mixing coefficients $\pi_k$ (roll the weighted die).
2. **Draw a data point from that Gaussian:** $\;x \sim \mathcal{N}(\mu_k, \Sigma_k)$.

> 💡 This is exactly why Naïve Bayes and GMM are called **generative** — they learn a probability distribution over the data and can then sample *new* examples similar to the training data (e.g. generating new handwriting-style digits).

---

# 🟦 Slide 18 — K-means → Gaussian Mixture (Hard vs Soft) ⭐⭐

> A favourite exam question: "Compare K-means and GMM" / "hard vs soft clustering."

| K-means | Gaussian Mixture Model (GMM) |
|---|---|
| Is a **classifier** | Is a **probability model** |
| **Hard classifier** (hard boundaries — a point is 100% in one cluster) | Can be used as a **soft classifier** (a point can be partly in several clusters) |
| Parameter to fit: just the **mean $\mu_k$** | Parameters to fit: **mean $\mu_k$**, **covariance $\Sigma_k$**, **mixing coefficient $\pi_k$** |

> 💡 **Hard vs Soft in one line:**
> - **K-means (hard):** "Point 7 belongs to Cluster 2." (A definite yes/no.)
> - **GMM (soft):** "Point 7 is 80% Cluster 2, 20% Cluster 1." (A probability — called a *responsibility*.)
> GMM is the "grown-up" K-means: it not only finds where clusters are (means), but also their **shape** (covariance) and **size** (mixing coefficient), and it gives **probabilistic** memberships instead of forcing a hard choice.

---

# 🟦 Slide 19 — EM form of K-means (the bridge to EM) ⭐

K-means itself can be written in the **Expectation-Maximization (EM)** pattern of "alternate between two steps":

1. **Initialize** the means $\mu_k$.
2. **E-Step (Expectation):** Assign each point to a cluster (the nearest mean).
3. **M-Step (Maximization):** Given the clusters, **refine** the mean $\mu_k$ of each cluster (recompute as the average).
4. **Stop** when the change in means is small.

> 💡 **This is the same loop as Slide 5!** "Assign points" = E-step, "update means" = M-step. K-means is actually a simple special case of the EM algorithm (a "hard" version where each point is 100% assigned to one cluster, instead of a soft probability). EM for GMM (next slides) is the "soft" version of this exact same loop.

---

# 🟦 Slide 20 — EM for Gaussian Mixture (overview) ⭐

The 4 steps of EM applied to a GMM (there are $k$ Gaussians):

1. **Initialize** the Gaussian parameters: means $\mu_k$, covariances $\Sigma_k$, and mixing coefficients $\pi_k$.
2. **E-Step:** For each point $X_n$, compute an **assignment score** $\gamma(z_{nk})$ for each cluster $k$ (how much that cluster is "responsible" for the point).
3. **M-Step:** Given those scores, **adjust** $\mu_k, \pi_k, \Sigma_k$ for each cluster.
4. **Evaluate the likelihood.** If the likelihood or parameters **converge** (stop changing), stop. Otherwise repeat from the E-step.

> 💡 **The 0/1 vs 0.5/0.5 hint in the slides:** In K-means the assignment is **hard** (a point is "1" for one cluster, "0" for others). In EM/GMM the assignment is **soft** (e.g. "0.5 / 0.5" — a point can be half-responsible to each). That soft score is the "responsibility" $\gamma(z_{nk})$.

---

# 🟦 Slide 21 — EM Step 1: Initialization (use K-means to start!)

Initialize $\mu_k$, $\Sigma_k$, $\pi_k$ — one set per Gaussian $k$.

**Tip from the slide:** use the **K-means result** to initialize EM:
$$\mu_k \leftarrow \mu_k \;(\text{the K-means centroids})$$
$$\Sigma_k \leftarrow \text{cov}(\text{cluster}(k)) \;(\text{covariance of the points K-means put in cluster } k)$$
$$\pi_k \leftarrow \frac{\text{number of points in cluster } k}{\text{total number of points}}$$

> 💡 **Why start from K-means?** EM can get stuck in bad solutions if you start randomly. Running fast K-means first gives EM a sensible starting guess (rough centers, shapes, and sizes), so EM converges faster and to a better answer.

---

# 🟦 Slide 22 — EM Step 2: The E-Step (compute "responsibilities") ⭐

**For each point $X_n$, compute its assignment score (responsibility) to each Gaussian $k$:**
$$\boxed{\gamma(z_{nk}) = \frac{\pi_k\, \mathcal{N}(\mathbf{x}_n \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K}\pi_j\, \mathcal{N}(\mathbf{x}_n \mid \mu_j, \Sigma_j)}}$$

### What this means term by term
- **Numerator** $\pi_k \mathcal{N}(x_n\mid\mu_k,\Sigma_k)$ = "how well Gaussian $k$ explains point $x_n$" (weighted by how big Gaussian $k$ is).
- **Denominator** = the same thing summed over ALL Gaussians (so the responsibilities add up to 1).
- **$\gamma(z_{nk})$ is called a "responsibility":** *how much is Gaussian $k$ responsible for point $x_n$?*

The slide's picture shows a point near the top getting a **0.7 / 0.3** split — it's 70% explained by the blue Gaussian, 30% by the red one. ($z_{nk}$ is a **latent/hidden variable** — we never observe which Gaussian "really" made each point; EM infers it probabilistically.)

> 💡 **Plain meaning:** The E-step asks each Gaussian, *"How likely is it that YOU produced this point?"* and turns the answers into percentages that sum to 100%. A point sitting inside blob A's region gets high responsibility from A; a point between A and B splits its responsibility. This **soft** split is the whole advantage over K-means' hard 0/1.

---

# 🟦 Slides 23–25 — EM Step 3: The M-Step (update the parameters) ⭐

Given the responsibilities from the E-step, update all three parameters of each Gaussian. First define the **effective number of points** assigned to cluster $k$:
$$N_k = \sum_{n=1}^{N}\gamma(z_{nk}) \quad\text{(sum of all responsibilities for cluster } k)$$

### 🟦 Slide 23 — Update the MEAN
$$\boxed{\mu_k^{\text{new}} = \frac{1}{N_k}\sum_{n=1}^{N}\gamma(z_{nk})\,\mathbf{x}_n}$$
This is a **weighted average** of all points, where each point's weight is how responsible cluster $k$ is for it. *"Find the mean that fits the assignment scores best."*

### 🟦 Slide 24 — Update the COVARIANCE
$$\boxed{\Sigma_k^{\text{new}} = \frac{1}{N_k}\sum_{n=1}^{N}\gamma(z_{nk})(\mathbf{x}_n - \mu_k^{\text{new}})(\mathbf{x}_n - \mu_k^{\text{new}})^T}$$
A **weighted** version of the usual covariance formula — it measures the spread/shape of cluster $k$, weighting each point by its responsibility. *("Just calculated this!" = it reuses the new mean from Slide 23.)*

### 🟦 Slide 25 — Update the MIXING COEFFICIENT
$$\boxed{\pi_k^{\text{new}} = \frac{N_k}{N}}$$
The fraction of the total "responsibility mass" that went to cluster $k$. *(Slide example: $105.6/200$ — cluster $k$ effectively owns 105.6 of the 200 points, so $\pi_k = 0.528$.)*

> 💡 **Plain meaning of the M-step:** Now that each point has voted (with fractions) for which cluster it belongs to, each cluster **recomputes itself** based on those votes:
> - new **center** = weighted average of its points (Slide 23),
> - new **shape** = weighted spread of its points (Slide 24),
> - new **size** = total fraction of points it owns (Slide 25).
> It's K-means' "move the centroid" step, but **soft** (weighted by responsibilities) and it also updates shape and size, not just center.

---

# 🟦 Slide 26 — EM Step 4: Evaluate the Log-Likelihood (convergence check) ⭐

After each M-step, check whether we're done by computing the **log-likelihood**:
$$\ln p(\mathbf{X}\mid\mu,\Sigma,\pi) = \sum_{n=1}^{N}\ln\left\{\sum_{k=1}^{K}\pi_k\, \mathcal{N}(\mathbf{x}_n\mid\mu_k,\Sigma_k)\right\}$$

- **Likelihood = the probability that the data X was generated by the parameters you found** → i.e. a measure of **how correct/good** your current fit is.
- If the likelihood (or the parameters) **converge** (stop improving), **stop**. Otherwise, go back to the **E-step** and repeat.

The slide shows the ellipses (Gaussian blobs) getting tighter and better-fitting as iterations $L$ increase ($L=5$ → $L=20$).

> 💡 **Why log-likelihood?** It's a single number that says "how well do my current blobs explain all the data?" Higher = better fit. EM is **guaranteed to increase this number every iteration** (a key property — it never gets worse), so when it stops increasing, you've converged.

---

# 🟦 Slide 27 — EM Algorithm: The General Form ⭐

EM works for *any* model with **hidden (latent) variables**, not just GMM:

1. **Initialize** parameters $\theta^{\text{old}}$.
2. **E-Step:** Evaluate $p(Z\mid X, \theta^{\text{old}})$ — the distribution of the **hidden variables $Z$** given the **observed data $X$** and current parameters.
3. **M-Step:** Find new parameters that maximize the expected log-likelihood:
$$\theta^{\text{new}} = \underset{\theta}{\arg\max}\; \mathcal{Q}(\theta, \theta^{\text{old}}), \qquad \mathcal{Q}(\theta, \theta^{\text{old}}) = \sum_Z p(Z\mid X, \theta^{\text{old}})\ln p(X, Z\mid\theta)$$
4. **Evaluate the log-likelihood.** If converged, stop. Otherwise set $\theta^{\text{old}} \leftarrow \theta^{\text{new}}$ and go back to the E-step.

> 💡 **The grand idea of EM (worth a sentence in any answer):** When some variables are **hidden** (like "which Gaussian made this point?"), you can't directly maximize the likelihood. EM cleverly alternates: **E-step** guesses the hidden values (using current parameters), then **M-step** updates the parameters (pretending those guesses are right). Repeat → it climbs steadily to a (local) best fit. *"Guess the hidden labels → update the model → repeat."*

---

# 🟦 Slide 28 — Sources
Reference material: Bishop (PRML Ch. 9), Marsland (Ch. 6, 14), Alpaydin (Ch. 6, 7), plus IIT-KGP / UNR / IIT-KGP DA course notes and an LDA tutorial.

# 🟦 Slide 29 — Thank You! 🎓

---

# ⚠️ Note on PCA (mentioned in Contents but NOT in the PPT body)

The Contents slide (Slide 2) lists **Dimensionality Reduction → PCA**, but the actual slides stop after EM — **PCA is not developed in this deck.** If PCA is on your syllabus/exam (your PYQ Q4 is a PCA question!), here is the essential summary from the CS229 notes (Ch. 12):

**Principal Component Analysis (PCA)** finds the directions of **maximum variance** in the data and projects onto them to reduce dimensions.
1. **Normalize** the data (subtract the mean; optionally divide by std-dev so all features are on the same scale).
2. **Compute the covariance matrix:** $\Sigma = \frac{1}{n}\sum_{i=1}^{n} x^{(i)}(x^{(i)})^T$.
3. **Find the eigenvectors and eigenvalues** of $\Sigma$.
4. The **principal components** = the top $k$ eigenvectors (those with the largest eigenvalues) — they are the directions of greatest variance.
5. **Project** each point onto these $k$ eigenvectors to get the reduced representation $y^{(i)} = (u_1^T x^{(i)}, \dots, u_k^T x^{(i)})$.

*(If you want, I can make a separate full PCA study guide solving the PYQ Q4 step by step — just ask.)*

---

# 📝 EXAM CHEAT-SHEET (last-minute revision)

## The formulas you MUST know
| Concept | Formula |
|---|---|
| **Euclidean distance** | $d = \sqrt{\sum_i (x_i - y_i)^2}$ (used in K-means) |
| **Manhattan distance** | $d = \sum_i \lvert x_i - y_i\rvert$ |
| **Chebyshev distance** | $d = \max_i \lvert x_i - y_i\rvert$ |
| **New centroid (K-means)** | mean of all points in the cluster |
| **K-means complexity** | $O(t\,k\,n)$ |
| **Gaussian (1D)** | $\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\big(\frac{-(x-\mu)^2}{2\sigma^2}\big)$ |
| **GMM definition** | $p(X) = \sum_{k=1}^{K}\pi_k\,\mathcal{N}(X\mid\mu_k,\Sigma_k)$, with $\sum_k\pi_k=1$ |
| **EM E-step (responsibility)** | $\gamma(z_{nk}) = \dfrac{\pi_k\mathcal{N}(x_n\mid\mu_k,\Sigma_k)}{\sum_j \pi_j\mathcal{N}(x_n\mid\mu_j,\Sigma_j)}$ |
| **EM M-step mean** | $\mu_k = \frac{1}{N_k}\sum_n \gamma(z_{nk})x_n$, where $N_k=\sum_n\gamma(z_{nk})$ |
| **EM M-step covariance** | $\Sigma_k = \frac{1}{N_k}\sum_n \gamma(z_{nk})(x_n-\mu_k)(x_n-\mu_k)^T$ |
| **EM M-step mixing coeff** | $\pi_k = N_k/N$ |
| **EM log-likelihood** | $\ln p(X) = \sum_n \ln\{\sum_k \pi_k \mathcal{N}(x_n\mid\mu_k,\Sigma_k)\}$ |

## Concept one-liners
- **Clustering** = unsupervised classification (no labels; find the groups yourself).
- **K-means** = iterative hard clustering: assign points to nearest centroid → recompute centroids → repeat.
- **Convergence** = centroids/assignments stop changing (or max iterations).
- **K-means is hard** (one point → one cluster); **GMM is soft** (one point → probabilities over clusters).
- **GMM** = weighted sum of Gaussian blobs; each has a mean (center), covariance (shape), mixing coefficient (size).
- **EM** = alternate **E-step** (guess hidden responsibilities) and **M-step** (update parameters); guaranteed to increase likelihood each round.
- **Responsibility $\gamma(z_{nk})$** = how much Gaussian $k$ is responsible for point $n$ (a soft assignment).
- **K-means is a special hard case of EM** (E = assign, M = update mean).
- K-means **drawbacks:** must pick $k$, sensitive to initialization, different runs give different results, only hard assignments.

## Likely exam questions (based on the slides)
1. **Solve a K-means numerical** (cluster the points, show iterations). ⭐⭐⭐ (Slides 6–11)
2. **Write/explain the K-means algorithm + convergence criteria.** ⭐ (Slide 5)
3. **Write the 3 distance measures** (Manhattan, Euclidean, Chebyshev) with examples. ⭐ (Slides 12–13)
4. **Advantages & disadvantages of K-means** / why we need GMM. (Slide 14)
5. **Compare K-means vs GMM (hard vs soft).** ⭐ (Slide 18)
6. **Explain the EM algorithm (E-step & M-step) for GMM.** ⭐ (Slides 20–27)
7. **What is a responsibility $\gamma(z_{nk})$?** (Slide 22)
8. **What is a Gaussian Mixture Model?** write its equation. (Slide 17)
9. **Explain clustering = unsupervised learning.** (Slide 3)

---

## ✍️ K-means mini-template (use this in the exam)
1. **Write** initial centroids $m_1, m_2$ and "distance = Euclidean."
2. **Iteration table:** for every point, compute distance to each centroid (show one full calc), assign to the nearest.
3. **Recompute** each centroid = average of its assigned points.
4. **Repeat** until assignments don't change.
5. **State** the final clusters (and optionally sketch the plot).

---

*Good luck! 🎯 The K-means numerical (Slides 6–11) is pure, repeatable arithmetic — practice one full run-through and you'll nail any clustering question. For EM, remember the story: E-step = soft-assign points (responsibilities), M-step = update mean/covariance/mixing, repeat until likelihood converges.*
