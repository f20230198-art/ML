# 📉 Principal Component Analysis (PCA) — Complete Slide-by-Slide Study Guide

> **Course:** Machine Learning (CS F464) — BITS Pilani Dubai
> **PPT:** ML_PCA.pdf (26 slides)
> **Reference for gaps/formulas:** CS229 Stanford Notes (Ch. 12 Principal Components Analysis)
> **Goal:** Explain *every* slide, *every* equation, *why* it works — plain-English (15-year-old level), with the full PCA numerical solved end-to-end and exam tips.

---

## 📋 How to use this guide

I go **slide by slide** (slide number in the heading like `🟦 Slide 9`). For each: plain-English meaning, equations broken down, intuition/analogies, and ⭐ exam tips.

> 🎯 **Highest-yield for the exam:** Slides 13–24 are a **complete worked PCA numerical (2D → 1D)** — and your **PYQ Q4 is exactly this kind of question** ("Apply PCA to reduce dimensionality from 2 to 1, compute mean vector, covariance matrix, eigenvalues, normalized eigenvectors, find PC1, project the data"). I've solved **every single step** with full arithmetic. This is the single most important thing in this guide. Master it.

---

# PART 0 — The Big Picture (read this first)

Imagine you have data with **lots of features** (columns) — say 100 measurements per person. That's "high-dimensional" data. It's:
- hard to visualize (you can't plot 100 axes),
- slow to compute with,
- often **redundant** (many features secretly carry the same information — e.g. "height in cm" and "height in inches").

**Dimensionality reduction** squeezes those many features down to just a few, while **keeping as much useful information as possible.** PCA is the most famous way to do it.

**PCA's one-sentence idea:**
> *Find the few new directions along which the data spreads out the most (has the most variance), and describe each point by just its position along those directions.*

The directions of maximum spread are called **principal components**. The first one captures the most variation, the second captures the next most (at right angles to the first), and so on.

```
High-dimensional data (N features)  →  PCA  →  Low-dimensional data (K features, K ≪ N)
                                          (keep the directions of maximum variance)
```

> 💡 **Analogy:** Think of a flat-ish pancake of data floating in 3D. Even though it lives in 3D, the pancake is *mostly* a 2D thing — it barely has any thickness. PCA notices this and says "I can describe almost every point using just 2 coordinates (along the pancake), and throw away the thin 3rd direction with hardly any loss." That's dimensionality reduction.

---

# 🟦 Slide 1 — Title
*Machine Learning CS F464, Dr. Pranav M. Pawar.* Nothing to learn.

# 🟦 Slide 2 — Contents
- **Unsupervised Learning → Dimensionality Reduction → PCA.**

(PCA is *unsupervised* — it uses no labels, just the feature values.)

---

# 🟦 Slide 3 — Dimensionality Reduction: The Objective

### What is the objective?
> **Choose an optimum set of features of lower dimensionality to *improve* classification accuracy.**

### Wait — reducing features *improves* accuracy? (the key insight)
The slide shows a **performance vs dimensionality** curve: as you add features, performance first **rises**, peaks, then **falls**. Too many features actually *hurt*! This is the **"curse of dimensionality."** Reasons:
- More features = more noise and redundancy.
- More features need exponentially more data to learn well.
- Models overfit when there are too many features for the amount of data.

So there's a **sweet spot** — an optimum number of features — and dimensionality reduction helps you find it.

### Two families of methods to reduce dimensionality:
1. **Feature extraction** (make *new* combined features)
2. **Feature selection** (keep a *subset* of the *original* features)

> 💡 **Intuition:** More ingredients don't always make a better dish. Past a point, extra features just add confusion. PCA trims the data down to the few "directions" that actually matter.

---

# 🟦 Slide 4 — Feature Extraction vs Feature Selection ⭐

> Common exam question: "Distinguish feature extraction from feature selection."

### Feature Extraction
- Finds a set of **NEW** features by combining/transforming the existing ones, via some mapping $f()$.
- The mapping $f$ can be **linear or non-linear.**
- Original $\mathbf{x} = (x_1, x_2, \dots, x_N)$ → new $\mathbf{y} = (y_1, y_2, \dots, y_K)$ with $K \ll N$.
- **PCA is feature extraction** — its new features (principal components) are *combinations* of the originals.

### Feature Selection
- Simply **picks a SUBSET of the ORIGINAL** features (keeps some, throws away the rest).
- Original $\mathbf{x} = (x_1, \dots, x_N)$ → new $\mathbf{y} = (x_{i_1}, x_{i_2}, \dots, x_{i_K})$ with $K \ll N$.
- The chosen features are unchanged — just fewer of them.

| | Feature Extraction | Feature Selection |
|---|---|---|
| Creates | **New** features (combinations) | A **subset** of original features |
| Example | **PCA**, LDA | Pick "Age, Income" and drop the rest |
| Features changed? | Yes (transformed) | No (kept as-is) |

> 💡 **Analogy:** You have 10 photos. **Feature selection** = keep your 3 favourite photos, delete 7. **Feature extraction** = make 3 new *collages* that each blend several photos together. PCA makes collages.

---

# 🟦 Slide 5 — Linear Feature Extraction (the projection idea) ⭐

### Why linear?
**Linear combinations** are attractive because they're **simple to compute and analytically tractable** (easy to do the math with).

### The setup
Given a point $\mathbf{x} \in \mathbb{R}^N$ (N features), find a **$K \times N$ matrix $T$** such that:
$$\boxed{\mathbf{y} = T\mathbf{x} \in \mathbb{R}^K, \quad\text{where } K \ll N}$$

This is a **projection** from the N-dimensional space down to a K-dimensional space. The matrix $T$ does the squeezing.

> 💡 **Plain meaning:** "Projection" = casting a shadow. Just as a 3D object casts a 2D shadow on the wall, $T$ casts your N-dimensional data onto a smaller K-dimensional "wall." PCA's job is to find the *best wall* — the one whose shadow keeps the most detail.

---

# 🟦 Slide 6 — Two Popular Linear Methods: PCA vs LDA ⭐

> Common exam question: "Compare PCA and LDA."

| Method | What it seeks |
|---|---|
| **PCA** (Principal Components Analysis) | A projection that **preserves as much information (variance)** in the data as possible. **Unsupervised** (ignores class labels). |
| **LDA** (Linear Discriminant Analysis) | A projection that **best discriminates** (separates) the classes. **Supervised** (uses class labels). |

> 💡 **The key difference:** **PCA** just asks "where does the data spread out most?" — it doesn't care about classes. **LDA** asks "which direction best *separates* the classes?" — it uses the labels. PCA = preserve variance; LDA = preserve class separation.

---

# 🟦 Slide 7 — What is PCA? + the visual idea ⭐

### Definition (memorize)
- PCA is a **well-known dimension reduction technique.**
- It **seeks a projection that preserves as much information in the data as possible.**
- It **transforms the variables into a new set of variables called principal components.**

### The pictures
- **2D → 1D:** points scattered in a 2D plane get projected onto a single line $u^{(1)}$ (the direction of maximum spread). Each point becomes one number $z^{(i)}$ (its position along that line).
- **3D → 2D:** a 3D cloud gets projected onto the best-fitting 2D plane spanned by $u^{(1)}$ and $u^{(2)}$.

> 💡 **Intuition:** PCA rotates your viewpoint to look at the data from the angle where it looks "widest," then flattens it onto that view. The "widest" directions keep the most information.

---

# 🟦 Slide 8 — How to find the principal components (the recipe) ⭐⭐

### The "optimal" set of basis vectors $\langle u_1, u_2, \dots, u_K\rangle$ is found by:

**(1) Find the eigenvectors $u_i$ of the covariance matrix $\Sigma_x$ of the data:**
$$\Sigma_x\, u_i = \lambda_i\, u_i$$
*(This is the definition of an eigenvector/eigenvalue: a special vector $u_i$ that the matrix only stretches by a factor $\lambda_i$, without rotating it.)*

**(2) Choose the $K$ "largest" eigenvectors** — i.e. those corresponding to the $K$ **largest eigenvalues $\lambda_i$**.

These $\langle u_1, \dots, u_K\rangle$ are the **"optimal" basis** = the **principal components**.

> 💡 **Why eigenvectors of the covariance matrix?** The covariance matrix describes how the data spreads in every direction. Its **eigenvectors point along the directions of spread**, and the matching **eigenvalues tell you HOW MUCH spread** is along each. The biggest eigenvalue = the direction of maximum variance = the 1st principal component. (Don't panic about *why* mathematically — for the exam you just need to know: **covariance matrix → eigenvectors = directions, eigenvalues = amount of variance, pick the biggest ones.**)

---

# 🟦 Slides 9–12 — The PCA Algorithm in detail (the 5 steps) ⭐⭐

> These slides lay out the formal procedure. This is the theory behind the numerical you'll solve.

### 🟦 Slide 9 — Steps 1–3 (mean, center, covariance)
Given data points $\mathbf{x}_1, \dots, \mathbf{x}_M$ (each an $N\times 1$ vector). *(N = # features, M = # data points.)*

**Step 1 — Compute the sample mean** (the average point):
$$\bar{\mathbf{x}} = \frac{1}{M}\sum_{i=1}^{M}\mathbf{x}_i$$

**Step 2 — Subtract the mean (center the data at zero):**
$$\Phi_i = \mathbf{x}_i - \bar{\mathbf{x}}$$
*(Every point now measures its distance from the average. This is essential — PCA needs zero-centered data.)*

**Step 3 — Compute the sample covariance matrix $\Sigma_x$:**
$$\Sigma_x = \frac{1}{M}\sum_{i=1}^{M}(\mathbf{x}_i - \bar{\mathbf{x}})(\mathbf{x}_i - \bar{\mathbf{x}})^T = \frac{1}{M}\sum_{i=1}^{M}\Phi_i\Phi_i^T = \frac{1}{M}AA^T$$
where $A = [\Phi_1\;\Phi_2\;\dots\;\Phi_M]$ (the columns are the centered points; an $N\times M$ matrix).

*(Note: the numerical example later divides by $N-1$ instead of $M$ — this is the "sample covariance" version. Both are valid; use whatever your question/instructor uses. It doesn't change which eigenvectors are biggest.)*

### 🟦 Slide 10 — Step 4 (eigenvalues/eigenvectors)
**Step 4 — Compute the eigenvalues/eigenvectors of $\Sigma_x$:**
$$\Sigma_x u_i = \lambda_i u_i, \quad\text{assume } \lambda_1 > \lambda_2 > \dots > \lambda_N$$
(Order the eigenvalues from biggest to smallest.)

Since $\Sigma_x$ is **symmetric**, the eigenvectors $\langle u_1, \dots, u_N\rangle$ form an **orthogonal basis** (all at right angles). So *any* point $\mathbf{x}$ can be rewritten using them — this is just a **"change of basis":**
$$\mathbf{x} - \bar{\mathbf{x}} = \sum_{i=1}^{N} y_i u_i = y_1 u_1 + y_2 u_2 + \dots + y_N u_N$$
where the new coordinate along each eigenvector is found by projecting:
$$y_i = \frac{(\mathbf{x}-\bar{\mathbf{x}})^T u_i}{u_i^T u_i} = (\mathbf{x}-\bar{\mathbf{x}})^T u_i \quad\text{(if } \|u_i\| = 1\text{, i.e. normalized)}$$

> 💡 **"Change of basis" in plain English:** It's like re-describing a location using new axes. Instead of "3 km East, 4 km North" you might say "5 km along the highway." Same point, different (better-suited) coordinate system. PCA's new axes are the eigenvectors.

### 🟦 Slide 11 — Step 5 (the actual reduction)
**Step 5 — Dimensionality reduction:** approximate $\mathbf{x}$ using only the **first $K$ eigenvectors** ($K \ll N$, the ones with the largest eigenvalues):
$$\hat{\mathbf{x}} - \bar{\mathbf{x}} = \sum_{i=1}^{K} y_i u_i = y_1 u_1 + y_2 u_2 + \dots + y_K u_K \quad\text{(reconstruction)}$$

So each point, originally $N$ numbers, is now described by just $K$ numbers $(y_1, \dots, y_K)$.

**Key note:** if $K = N$ (keep all eigenvectors), then $\hat{\mathbf{x}} = \mathbf{x}$ exactly → **zero reconstruction error.** The fewer you keep, the more you compress (and the more tiny detail you lose).

### 🟦 Slide 12 — Why it works (variance = information)
- PCA chooses the eigenvectors of the covariance matrix with the **largest eigenvalues.**
- The **eigenvalues = the variance of the data along each eigenvector direction.**
- So PCA **projects data along the directions where the data varies most.**
- PCA **preserves information by preserving variance.**

The picture: $u_1$ points along the long axis of the data cloud (max variance); $u_2$ is at right angles (orthogonal) to $u_1$.

> 💡 **The whole philosophy in one line:** *variance = information.* The direction where data spreads out the most is the direction that tells you the most about how points differ. Keep those directions, discard the flat ones.

---

# 🟦 Slides 13–24 — FULL WORKED PCA EXAMPLE (2D → 1D) ⭐⭐⭐

> **THE exam question** (your PYQ Q4 is this exact type). I solve every step with full arithmetic. Follow along and you can do ANY PCA numerical.

## 🟦 Slide 13 — The problem
Given the following data, use PCA to **reduce the dimension from 2 to 1**:

| Feature | Ex1 | Ex2 | Ex3 | Ex4 |
|---|---|---|---|---|
| **x** | 4 | 8 | 13 | 7 |
| **y** | 11 | 4 | 5 | 14 |

So we have 4 data points: (4,11), (8,4), (13,5), (7,14). Goal: turn each 2D point into a single number (its position along PC1).

## 🟦 Slide 14 — Step 1 & 2: Count + Compute the means
**Step 1:** Number of features $n = 2$ (x and y); number of samples $N = 4$.

**Step 2 — Mean of each variable:**
$$\bar{x} = \frac{4 + 8 + 13 + 7}{4} = \frac{32}{4} = \mathbf{8}$$
$$\bar{y} = \frac{11 + 4 + 5 + 14}{4} = \frac{34}{4} = \mathbf{8.5}$$

So the mean (center) of the data is $(\bar{x}, \bar{y}) = (8, 8.5)$.

## 🟦 Slides 15–16 — Step 3: Compute the Covariance Matrix ⭐

For 2 variables there are $n^2 = 4$ ordered pairs: (x,x), (x,y), (y,x), (y,y).

**Covariance formulas** (this example uses the $\frac{1}{N-1}$ "sample" version):
$$\text{Cov}(x, y) = \frac{1}{N-1}\sum_{k=1}^{N}(x_k - \bar{x})(y_k - \bar{y})$$
$$\text{Cov}(x, x) = \frac{1}{N-1}\sum_{k=1}^{N}(x_k - \bar{x})^2 \quad\text{(variance, when both variables are the same)}$$

### Cov(x, x) — the variance of x: (Slide 15)
$$\text{Cov}(x,x) = \frac{1}{4-1}\big[(4-8)^2 + (8-8)^2 + (13-8)^2 + (7-8)^2\big]$$
$$= \frac{1}{3}[16 + 0 + 25 + 1] = \frac{42}{3} = \mathbf{14}$$

### Cov(x, y) — how x and y vary together: (Slide 16)
$$\text{Cov}(x,y) = \frac{1}{3}\big[(4-8)(11-8.5) + (8-8)(4-8.5) + (13-8)(5-8.5) + (7-8)(14-8.5)\big]$$
$$= \frac{1}{3}\big[(-4)(2.5) + (0)(-4.5) + (5)(-3.5) + (-1)(5.5)\big]$$
$$= \frac{1}{3}[-10 + 0 - 17.5 - 5.5] = \frac{-33}{3} = \mathbf{-11}$$

### Cov(y, x) = Cov(x, y) = **−11** (covariance is symmetric).

### Cov(y, y) — the variance of y:
$$\text{Cov}(y,y) = \frac{1}{3}\big[(11-8.5)^2 + (4-8.5)^2 + (5-8.5)^2 + (14-8.5)^2\big]$$
$$= \frac{1}{3}[6.25 + 20.25 + 12.25 + 30.25] = \frac{69}{3} = \mathbf{23}$$

### ⭐ The Covariance Matrix S (2×2):
$$S = \begin{bmatrix} \text{Cov}(x,x) & \text{Cov}(x,y) \\ \text{Cov}(y,x) & \text{Cov}(y,y) \end{bmatrix} = \boxed{\begin{bmatrix} 14 & -11 \\ -11 & 23 \end{bmatrix}}$$

> 💡 **Reading the covariance matrix:** the diagonal (14, 23) = how much each variable varies on its own. The off-diagonal (−11) = how they move *together*. Negative means when x goes up, y tends to go down. The matrix is always symmetric.

## 🟦 Slides 17–18 — Step 4(i): Find the Eigenvalues ⭐⭐

**Eigenvalues solve the characteristic equation:**
$$|S - \lambda I| = 0$$
where $S$ = covariance matrix, $\lambda$ = eigenvalue, $I$ = identity matrix.

$$\left|\begin{bmatrix} 14 & -11 \\ -11 & 23 \end{bmatrix} - \lambda\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}\right| = \left|\begin{matrix} 14-\lambda & -11 \\ -11 & 23-\lambda \end{matrix}\right| = 0$$

**Expand the 2×2 determinant** (rule: $\begin{vmatrix} a & b \\ c & d\end{vmatrix} = ad - bc$):
$$(14-\lambda)(23-\lambda) - (-11)(-11) = 0$$
$$(14-\lambda)(23-\lambda) - 121 = 0$$

Multiply out $(14-\lambda)(23-\lambda) = 322 - 14\lambda - 23\lambda + \lambda^2 = \lambda^2 - 37\lambda + 322$:
$$\lambda^2 - 37\lambda + 322 - 121 = 0$$
$$\boxed{\lambda^2 - 37\lambda + 201 = 0}$$

**Solve the quadratic** (using $\lambda = \frac{37 \pm \sqrt{37^2 - 4(201)}}{2} = \frac{37 \pm \sqrt{1369 - 804}}{2} = \frac{37 \pm \sqrt{565}}{2} = \frac{37 \pm 23.77}{2}$):
$$\boxed{\lambda_1 = 30.3849, \qquad \lambda_2 = 6.6151}$$

### ⭐ Since $\lambda_1 > \lambda_2$, **$\lambda_1$ is the FIRST principal component.** We proceed with $\lambda_1$.

> 💡 **Why pick the bigger eigenvalue?** Eigenvalue = variance along that direction. $\lambda_1 = 30.38$ means that direction holds way more "spread"/information than $\lambda_2 = 6.62$. Since we're reducing 2D→1D (keep only 1 direction), we keep the one with the most information: $\lambda_1$.

## 🟦 Slides 19–20 — Step 4(ii): Find the Eigenvector for $\lambda_1$ ⭐⭐

The eigenvector $V_1 = \begin{bmatrix} v_1 \\ v_2\end{bmatrix}$ satisfies $(S - \lambda_1 I)V_1 = 0$:
$$\begin{bmatrix} 14-\lambda_1 & -11 \\ -11 & 23-\lambda_1 \end{bmatrix}\begin{bmatrix} v_1 \\ v_2 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$

This gives two equations:
$$(14 - \lambda_1)v_1 - 11v_2 = 0 \quad\text{...(I)}$$
$$-11v_1 + (23 - \lambda_1)v_2 = 0 \quad\text{...(II)}$$

### Solving using equation (I): (Slide 20)
Rearrange (I): $\dfrac{v_1}{11} = \dfrac{v_2}{14 - \lambda_1} = t$ (a free parameter).

**Set $t = 1$** (we can pick any scale; we'll normalize later):
$$v_1 = 11$$
$$v_2 = 14 - \lambda_1 = 14 - 30.3849 = -16.3849$$

### ⭐ The eigenvector for $\lambda_1$:
$$V_1 = \begin{bmatrix} v_1 \\ v_2 \end{bmatrix} = \boxed{\begin{bmatrix} 11 \\ -16.3849 \end{bmatrix}}$$

> 💡 **Why is the eigenvector not unique?** An eigenvector only specifies a *direction*, not a length — so any scaling of it is still valid. That's why we set $t=1$ to get one specific version, then normalize it (next step) to a standard length of 1.

## 🟦 Slide 21 — Step 4(iii): Normalize the Eigenvectors ⭐

To normalize, divide each component by the vector's length $\sqrt{v_1^2 + v_2^2}$ (so the result has length 1):
$$V_{1(\text{norm})} = \begin{bmatrix} \dfrac{v_1}{\sqrt{v_1^2 + v_2^2}} \\[2mm] \dfrac{v_2}{\sqrt{v_1^2 + v_2^2}} \end{bmatrix}$$

Compute the length: $\sqrt{11^2 + (-16.3849)^2} = \sqrt{121 + 268.46} = \sqrt{389.46} = 19.73$.
$$V_{1(\text{norm})} = \begin{bmatrix} 11/19.73 \\ -16.3849/19.73 \end{bmatrix} = \boxed{\begin{bmatrix} 0.5574 \\ -0.8303 \end{bmatrix}}$$

**Similarly**, the normalized eigenvector for $\lambda_2$ comes out as:
$$V_{2(\text{norm})} = \begin{bmatrix} 0.8303 \\ 0.5574 \end{bmatrix}$$

*(Notice they're orthogonal — the components swap and one sign flips, a hallmark of perpendicular 2D unit vectors.)*

> 💡 **Why normalize?** We want our new axis to be a pure "direction" of length 1, so projecting a point onto it gives a clean coordinate. A unit-length eigenvector makes the projection formula simple: just a dot product.

## 🟦 Slides 22–23 — Step 5: Project the data onto PC1 (the new dataset) ⭐⭐

Now transform each original point into its **single coordinate along PC1** using:
$$P_{1i} = e_1^T \begin{bmatrix} x_i - \bar{x} \\ y_i - \bar{y} \end{bmatrix}$$
where $e_1 = V_{1(\text{norm})} = [0.5574, -0.8303]$ is the first principal component, and we subtract the means $(\bar{x}, \bar{y}) = (8, 8.5)$ to center each point.

### Point 1 (4, 11): (Slide 22)
$$P_{11} = [0.5574, -0.8303]\begin{bmatrix} 4-8 \\ 11-8.5 \end{bmatrix} = [0.5574, -0.8303]\begin{bmatrix} -4 \\ 2.5 \end{bmatrix}$$
$$= (0.5574)(-4) + (-0.8303)(2.5) = -2.2296 - 2.0758 = \mathbf{-4.3052}$$

### Point 2 (8, 4): (Slide 23)
$$P_{12} = [0.5574, -0.8303]\begin{bmatrix} 8-8 \\ 4-8.5 \end{bmatrix} = [0.5574, -0.8303]\begin{bmatrix} 0 \\ -4.5 \end{bmatrix}$$
$$= (0.5574)(0) + (-0.8303)(-4.5) = 0 + 3.7361 = \mathbf{3.7361}$$

### Point 3 (13, 5):
$$P_{13} = [0.5574, -0.8303]\begin{bmatrix} 13-8 \\ 5-8.5 \end{bmatrix} = [0.5574, -0.8303]\begin{bmatrix} 5 \\ -3.5 \end{bmatrix}$$
$$= (0.5574)(5) + (-0.8303)(-3.5) = 2.787 + 2.906 = \mathbf{5.6928}$$

### Point 4 (7, 14):
$$P_{14} = [0.5574, -0.8303]\begin{bmatrix} 7-8 \\ 14-8.5 \end{bmatrix} = [0.5574, -0.8303]\begin{bmatrix} -1 \\ 5.5 \end{bmatrix}$$
$$= (0.5574)(-1) + (-0.8303)(5.5) = -0.5574 - 4.5666 = \mathbf{-5.1238}$$

### ⭐ The final reduced (1D) dataset along PC1:
| | Ex1 | Ex2 | Ex3 | Ex4 |
|---|---|---|---|---|
| **PC1** | −4.3052 | 3.7361 | 5.6928 | −5.1238 |

**We've successfully turned each 2D point into a single number!** That's 2D → 1D reduction. ✅

## 🟦 Slide 24 — The Plot (coordinate system of the principal components)
The slide plots the original data with the two new axes drawn through the mean point $(\bar{x}, \bar{y}) = (8, 8.5)$:
- $V_{1(\text{norm})}$ = the PC1 axis (the direction of maximum spread — the data lies mostly along this line).
- $V_{2(\text{norm})}$ = the PC2 axis (perpendicular to PC1, the direction of least spread).

Each original point's position along the $V_1$ axis is exactly the PC1 number we computed (−4.3, +3.7, +5.7, −5.1).

> 💡 **What the plot shows:** PCA found the slanted line that the data hugs most closely (PC1), then measured each point's position along that line. Those positions are the 1D representation. The perpendicular direction (PC2) had little spread, so we threw it away with minimal loss.

---

# 🟦 Slide 25 — Sources
Bishop (PRML Ch. 9), Marsland, Alpaydin, plus IIT-KGP / UNR course notes and an LDA tutorial.

# 🟦 Slide 26 — Thank You! 🎓

---

# 📝 EXAM CHEAT-SHEET (last-minute revision)

## The PCA algorithm — 6 steps (memorize this order!)
1. **Mean** of each feature: $\bar{x} = \frac{1}{N}\sum x_i$.
2. **Center** the data: subtract the mean from each point.
3. **Covariance matrix** $S$ (2×2 for 2 features).
4. **Eigenvalues:** solve $|S - \lambda I| = 0$. Pick the largest = principal component.
5. **Eigenvectors:** solve $(S - \lambda I)V = 0$, then **normalize** to unit length.
6. **Project:** new coordinate $P = e^T(\text{point} - \text{mean})$ for each point.

## The formulas you MUST know
| Concept | Formula |
|---|---|
| Mean | $\bar{x} = \frac{1}{N}\sum_{i} x_i$ |
| Variance | $\text{Cov}(x,x) = \frac{1}{N-1}\sum_k (x_k - \bar{x})^2$ |
| Covariance | $\text{Cov}(x,y) = \frac{1}{N-1}\sum_k (x_k-\bar{x})(y_k-\bar{y})$ |
| Covariance matrix | $S = \begin{bmatrix} \text{Cov}(x,x) & \text{Cov}(x,y) \\ \text{Cov}(y,x) & \text{Cov}(y,y)\end{bmatrix}$ |
| Eigenvalue equation | $\lvert S - \lambda I\rvert = 0$ |
| 2×2 determinant | $\begin{vmatrix} a & b \\ c & d\end{vmatrix} = ad - bc$ |
| Eigenvector | $(S - \lambda I)V = 0$ |
| Normalize | $V_{\text{norm}} = V / \sqrt{v_1^2 + v_2^2}$ |
| Projection onto PC | $P = e^T(\mathbf{x} - \bar{\mathbf{x}})$ |
| Eigenvalue meaning | $\lambda_i$ = variance along eigenvector $u_i$ |

## Concept one-liners
- **Dimensionality reduction** = squeeze N features into K ≪ N, keeping the most information.
- **Curse of dimensionality:** too many features hurt accuracy → there's an optimum number.
- **Feature extraction** = make new combined features (PCA); **feature selection** = keep a subset of originals.
- **PCA** = unsupervised; preserves **variance** (information). **LDA** = supervised; preserves class **separation**.
- **Principal components** = eigenvectors of the covariance matrix, ordered by eigenvalue (largest first).
- **Eigenvalue = variance** captured along that direction; bigger eigenvalue = more important component.
- **Eigenvectors of a symmetric covariance matrix are orthogonal** (perpendicular) → they form a new coordinate system.
- **If K = N**, reconstruction is exact (zero error); fewer K = more compression, more lost detail.

## Likely exam questions (based on the slides + your PYQ Q4)
1. **Solve a full PCA numerical** (2D→1D): mean → covariance matrix → eigenvalues → normalized eigenvectors → PC1 → project data. ⭐⭐⭐ (Slides 13–24)
2. **Compute the covariance matrix** from a small dataset. ⭐ (Slides 15–16)
3. **Find eigenvalues** via $|S - \lambda I| = 0$ (solve the quadratic). ⭐ (Slides 17–18)
4. **Distinguish feature extraction vs feature selection.** (Slide 4)
5. **Compare PCA vs LDA.** (Slide 6)
6. **What is the curse of dimensionality / why reduce dimensions?** (Slide 3)
7. **Why does PCA use eigenvectors of the covariance matrix?** (variance = information). (Slides 8, 12)
8. **What are principal components?** (Slide 7)

---

## ✍️ PCA mini-template (use this for any 2D→1D numerical in the exam)
1. **Means:** $\bar{x} = $ avg of x's, $\bar{y} = $ avg of y's.
2. **Covariance matrix** $S$: compute Cov(x,x), Cov(x,y), Cov(y,y); it's symmetric so Cov(y,x)=Cov(x,y).
3. **Eigenvalues:** write $\begin{vmatrix} \text{Cxx}-\lambda & \text{Cxy} \\ \text{Cxy} & \text{Cyy}-\lambda\end{vmatrix}=0$ → expand → quadratic in λ → solve → pick the **larger** root.
4. **Eigenvector** for the larger λ: plug into $(S-\lambda I)V=0$, use one equation, set a free variable = 1, solve for the other.
5. **Normalize:** divide by $\sqrt{v_1^2+v_2^2}$.
6. **Project each point:** $P_i = [\text{norm eigvec}]\cdot[\text{point} - \text{mean}]$ (a dot product) → that's your 1D value.

---

## 📌 Quick check: matching this to your PYQ Q4
Your PYQ Q4 gives: $x_1=(1,2), x_2=(2,4), x_3=(3,3), x_4=(4,5), x_5=(5,6), x_6=(6,7)$ and asks you to:
- compute the **mean vector** → Step 1 here,
- form the **covariance matrix** of mean-centered data → Steps 2–3 here,
- find **eigenvalues + normalized eigenvectors** → Steps 4–5 here,
- identify **PC1** (largest eigenvalue) → Step 4 here,
- **project** the data onto PC1 → Step 6 here.

**It is the EXACT same procedure as Slides 13–24** — just 6 points instead of 4, and 2 features. Use the mini-template above, plug in those numbers, and you've solved it. (Tip: there, x and y are strongly positively correlated, so PC1 will point roughly along the (+,+) diagonal and capture almost all the variance.)

---

*Good luck! 📉 The PCA numerical looks scary but it's just: average → covariance → solve a quadratic for λ → solve a tiny system for the eigenvector → normalize → dot-product to project. Practice the Slide 13–24 example once fully by hand and your PYQ Q4 becomes routine.*

---
---

# 🧮 SOLVED TUTORIAL / PYQ PCA QUESTIONS — cross-verified ✅

## ⭐⭐ Tutorial 4 Q5 — "Calculate the principal components"

**Data (6 points, PCA ignores the class labels — just use all the coordinates):**
$$(1,4),\,(3,7),\,(2,4),\,(11,10),\,(9,11),\,(8,9)$$

### Step 1 — Means
$$\bar{x} = \frac{1+3+2+11+9+8}{6} = \frac{34}{6} = 5.667, \qquad \bar{y} = \frac{4+7+4+10+11+9}{6} = \frac{45}{6} = 7.5$$

### Step 2 — Covariance matrix (sample, $\frac{1}{n-1}$ with $n=6$)
$$\text{Cov}(x,x)=17.467,\quad \text{Cov}(x,y)=11.8,\quad \text{Cov}(y,y)=9.1$$
$$S = \begin{bmatrix} 17.467 & 11.8 \\ 11.8 & 9.1 \end{bmatrix}$$

### Step 3 — Eigenvalues: solve $|S - \lambda I| = 0$
$$(17.467-\lambda)(9.1-\lambda) - 11.8^2 = 0 \;\Rightarrow\; \lambda^2 - 26.567\lambda + 19.71 = 0$$
$$\boxed{\lambda_1 = 25.803 \;(\text{PC1}), \qquad \lambda_2 = 0.764}$$

### Step 4 — Normalized eigenvectors
$$e_1 (\text{PC1}) = \begin{bmatrix} 0.8167 \\ 0.5770 \end{bmatrix}, \qquad e_2 (\text{PC2}) = \begin{bmatrix} 0.5770 \\ -0.8167 \end{bmatrix}$$

### Step 5 — Project each point onto PC1 ($P = e_1^T(\text{point}-\text{mean})$)
| Point | PC1 value |
|---|---|
| (1,4) | −5.831 |
| (3,7) | −2.467 |
| (2,4) | −5.014 |
| (11,10) | +5.799 |
| (9,11) | +4.742 |
| (8,9) | +2.771 |

> 💡 Notice PC1 captures $\frac{25.8}{25.8+0.76} = 97\%$ of the variance — so reducing to 1D loses almost nothing. The three "small" points get negative PC1 values, the three "big" points get positive — PC1 perfectly separates the two natural groups.

---

## ⭐⭐⭐ PYQ Q4 — FULL SOLUTION (this is on your actual past paper!)

**Data:** $x_1=(1,2),\,x_2=(2,4),\,x_3=(3,3),\,x_4=(4,5),\,x_5=(5,6),\,x_6=(6,7)$. **Reduce 2D → 1D.**

### Step 1 — Mean vector
$$\bar{x} = \frac{1+2+3+4+5+6}{6} = 3.5, \qquad \bar{y} = \frac{2+4+3+5+6+7}{6} = 4.5$$
$$\boxed{\text{Mean vector} = (3.5,\; 4.5)}$$

### Step 2 — Mean-centered data (subtract the mean)
| Point | $x-\bar{x}$ | $y-\bar{y}$ |
|---|---|---|
| (1,2) | −2.5 | −2.5 |
| (2,4) | −1.5 | −0.5 |
| (3,3) | −0.5 | −1.5 |
| (4,5) | 0.5 | 0.5 |
| (5,6) | 1.5 | 1.5 |
| (6,7) | 2.5 | 2.5 |

### Step 3 — Covariance matrix (sample, $\frac{1}{n-1}=\frac{1}{5}$)
$$\text{Cov}(x,x) = \tfrac{1}{5}[(-2.5)^2+(-1.5)^2+(-0.5)^2+0.5^2+1.5^2+2.5^2] = \tfrac{1}{5}(17.5) = 3.5$$
$$\text{Cov}(y,y) = \tfrac{1}{5}[(-2.5)^2+(-0.5)^2+(-1.5)^2+0.5^2+1.5^2+2.5^2] = \tfrac{1}{5}(17.5) = 3.5$$
$$\text{Cov}(x,y) = \tfrac{1}{5}[(-2.5)(-2.5)+(-1.5)(-0.5)+(-0.5)(-1.5)+(0.5)(0.5)+(1.5)(1.5)+(2.5)(2.5)] = \tfrac{1}{5}(16.5) = 3.3$$
$$\boxed{S = \begin{bmatrix} 3.5 & 3.3 \\ 3.3 & 3.5 \end{bmatrix}}$$

### Step 4 — Eigenvalues: $|S - \lambda I| = 0$
$$(3.5-\lambda)^2 - 3.3^2 = 0 \;\Rightarrow\; (3.5-\lambda)^2 = 3.3^2 \;\Rightarrow\; 3.5-\lambda = \pm 3.3$$
$$\boxed{\lambda_1 = 6.8 \;(\text{PC1}), \qquad \lambda_2 = 0.2}$$
*(Nice shortcut: for a matrix $\begin{bmatrix}a&b\\b&a\end{bmatrix}$ the eigenvalues are simply $a+b$ and $a-b$. Here $3.5+3.3=6.8$ and $3.5-3.3=0.2$.)*

### Step 5 — Normalized eigenvector for PC1 ($\lambda_1 = 6.8$)
$(S-6.8I)V=0$: $(3.5-6.8)v_1 + 3.3v_2 = 0 \Rightarrow -3.3v_1 + 3.3v_2 = 0 \Rightarrow v_1 = v_2$.
So $V_1 = [1, 1]$; normalize by $\sqrt{1^2+1^2}=\sqrt2$:
$$\boxed{e_1 = \begin{bmatrix} 0.7071 \\ 0.7071 \end{bmatrix} = \tfrac{1}{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix}}$$
*(PC1 points along the 45° diagonal — makes sense, the data lies almost perfectly on a line going up-right.)* Similarly $e_2 = \frac{1}{\sqrt2}[1,-1]$.

### Step 6 — Project each point onto PC1 ($P = e_1^T(\text{point}-\text{mean})$)
$P = 0.7071(x-3.5) + 0.7071(y-4.5)$:
| Point | PC1 value |
|---|---|
| (1,2) | 0.7071(−2.5−2.5) = **−3.5355** |
| (2,4) | 0.7071(−1.5−0.5) = **−1.4142** |
| (3,3) | 0.7071(−0.5−1.5) = **−1.4142** |
| (4,5) | 0.7071(0.5+0.5) = **+0.7071** |
| (5,6) | 0.7071(1.5+1.5) = **+2.1213** |
| (6,7) | 0.7071(2.5+2.5) = **+3.5355** |

### ⭐ Final 1-D dataset (PC1): {−3.54, −1.41, −1.41, +0.71, +2.12, +3.54}
**PC1 captures $\frac{6.8}{6.8+0.2} = 97\%$ of the variance** — so this 2D→1D reduction is almost lossless. ✅

> 💡 **This is the cleanest possible PCA problem** — symmetric covariance matrix, eigenvalues by inspection ($a\pm b$), eigenvector exactly along the diagonal. If this is the exam question, it's free marks. Just follow the 6 steps.
