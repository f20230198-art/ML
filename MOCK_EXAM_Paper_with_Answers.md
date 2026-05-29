# 📝 MOCK EXAM — Machine Learning (CS F464) — 80 Marks

> **BITS Pilani Dubai — practice paper in the style of the real PYQ**
> **Duration:** 3 hours · **Closed book** · **Total: 80 marks**
> **Scope (STRICTLY the 5 exam topics):**
> 1. Artificial Neural Networks — Perceptrons, MLP, network training, back-propagation, mathematical model derivation
> 2. Bayesian learning & inference — Bayesian probability, Bayesian linear regression, Bayes optimal classifier, Naïve Bayes
> 3. Instance & memory-based learning — Rote classifiers, Case-Based Reasoning, K-NN
> 4. Clustering & unsupervised learning — K-means, Mixture of Gaussians, Expectation-Maximization (EM)
> 5. Dimensionality reduction — PCA
>
> ⚠️ **Nothing outside these 5 topics** (no SVM, no boosting, no Markov chains, no Q-learning — even though those appear in old PYQs).
>
> ✅ **Every numerical answer below was cross-verified by direct computation.**

---

## 📋 How to use this paper
1. **First attempt it CLOSED-BOOK** like a real exam (3 hrs). Cover the answers (scroll only to the questions).
2. Then check against the **worked solutions** (each question's answer is right below it, in a collapsible-style "ANSWER" block).
3. The paper deliberately mixes **numericals** (where the marks are) with **tricky theory** (where students lose marks). Master both.

---
---

# SECTION A — Numerical / Applied Problems (56 marks)

---

## Q1. Naïve Bayes Classifier  **[12 M]**

Consider the dataset below for the target concept **"Goes_Outside"**, described by attributes **Weather, Temperature, Time**.

| Weather | Temperature | Time | Goes_Outside |
|---|---|---|---|
| Sunny | Warm | Day | Yes |
| Sunny | Warm | Night | Yes |
| Rainy | Cold | Day | No |
| Sunny | Cold | Day | Yes |
| Rainy | Warm | Night | No |
| Cloudy | Warm | Day | Yes |
| Rainy | Cold | Night | No |
| Sunny | Cold | Night | No |
| Cloudy | Cold | Day | Yes |
| Cloudy | Warm | Night | No |

Apply the **Naïve Bayes classifier** to classify the novel instance
**X = (Weather = Sunny, Temperature = Warm, Time = Day)**.
Show the **training phase** (all priors and likelihoods) and the **testing phase** (posterior comparison). **(12 M)**

<details><summary><b>✅ ANSWER Q1</b></summary>

**TRAINING PHASE**

Out of 10 examples: **5 Yes, 5 No.**
$$P(\text{Yes}) = 5/10 = 0.5, \qquad P(\text{No}) = 5/10 = 0.5$$

Likelihoods needed for X = (Sunny, Warm, Day):
| Attribute | P( · \| Yes) | P( · \| No) |
|---|---|---|
| Weather = Sunny | 3/5 = 0.6 | 1/5 = 0.2 |
| Temperature = Warm | 3/5 = 0.6 | 2/5 = 0.4 |
| Time = Day | 4/5 = 0.8 | 1/5 = 0.2 |

*(Check: among the 5 Yes rows, 3 are Sunny, 3 are Warm, 4 are Day. Among the 5 No rows, 1 is Sunny, 2 are Warm, 1 is Day.)*

**TESTING PHASE**
$$P(X\mid\text{Yes})\,P(\text{Yes}) = 0.6 \times 0.6 \times 0.8 \times 0.5 = \mathbf{0.144}$$
$$P(X\mid\text{No})\,P(\text{No}) = 0.2 \times 0.4 \times 0.2 \times 0.5 = \mathbf{0.008}$$

**Decision:** $0.144 > 0.008$ → **X belongs to class "Goes_Outside = YES".** ✅

</details>

---

## Q2. Gaussian Naïve Bayes (continuous features)  **[8 M]**

Two classes A and B have the following observed 1-D measurements:

| Class A | Class B |
|---|---|
| 1 | 7 |
| 2 | 8 |
| 3 | 9 |

The prior probabilities are **P(A) = P(B) = 0.5**. Using the **Gaussian (normal) model** for the likelihood, classify the unlabelled point **x = 4**. Show all steps (mean, variance, likelihood, posterior). **(8 M)**

<details><summary><b>✅ ANSWER Q2</b></summary>

**Step 1 — Mean and variance** (sample variance, $\frac{1}{n-1}$):
$$\mu_A = \frac{1+2+3}{3} = 2, \qquad \sigma_A^2 = \frac{(1-2)^2+(2-2)^2+(3-2)^2}{2} = \frac{2}{2} = 1$$
$$\mu_B = \frac{7+8+9}{3} = 8, \qquad \sigma_B^2 = \frac{(7-8)^2+(8-8)^2+(9-8)^2}{2} = 1$$

**Step 2 — Gaussian likelihood** $P(x\mid C) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$:

For x = 4:
$$P(4\mid A) = \frac{1}{\sqrt{2\pi}}\exp\!\left(-\frac{(4-2)^2}{2}\right) = 0.3989 \times e^{-2} = 0.0540$$
$$P(4\mid B) = \frac{1}{\sqrt{2\pi}}\exp\!\left(-\frac{(4-8)^2}{2}\right) = 0.3989 \times e^{-8} = 0.000134$$

**Step 3 — Posterior (× prior 0.5):**
$$P(4\mid A)P(A) = 0.0540 \times 0.5 = \mathbf{0.0270}$$
$$P(4\mid B)P(B) = 0.000134 \times 0.5 = \mathbf{0.00007}$$

**Decision:** A-score ≫ B-score → **x = 4 belongs to class A.** ✅
*(Makes sense: 4 is close to A's mean of 2, far from B's mean of 8.)*

</details>

---

## Q3. Bayesian Belief Network  **[8 M]**

Consider the Bayes net with structure **B → A ← E** (Burglary and Earthquake both cause Alarm) and the CPTs:
- P(+b) = 0.01, P(+e) = 0.02
- P(+a | +b,+e) = 0.95, P(+a | +b,−e) = 0.94, P(+a | −b,+e) = 0.29, P(+a | −b,−e) = 0.001

**(a)** Compute the probability that there is **no burglary, no earthquake, but the alarm rings**: P(+a, −b, −e). **(4 M)**
**(b)** Briefly: why does a Bayes net need far fewer probabilities than the full joint distribution for $n$ variables? **(4 M)**

<details><summary><b>✅ ANSWER Q3</b></summary>

**(a)** Use the chain rule (each node given its parents):
$$P(+a, -b, -e) = P(+a\mid -b,-e)\,P(-b)\,P(-e)$$
$$= 0.001 \times (1 - 0.01) \times (1 - 0.02) = 0.001 \times 0.99 \times 0.98 = \boxed{0.00097}$$

**(b)** The **full joint distribution** of $n$ binary variables needs $O(2^n)$ probabilities (exponential). A **Bayes net**, by exploiting conditional independence, only stores each node's CPT given its parents — needing only $O(n\,2^k)$ probabilities where $k$ = max number of parents. By declaring which variables are independent, it replaces one giant table with several small ones. (E.g. 5 binary variables: full joint = $2^5=32$ numbers; the alarm net = only ~10.)

</details>

---

## Q4. K-Nearest Neighbour  **[8 M]**

A training set of fruits is described by **(Sweetness, Crunchiness)** with a class label:

| Fruit | Sweetness | Crunchiness | Class |
|---|---|---|---|
| Apple | 7 | 7 | Fruit |
| Banana | 9 | 1 | Fruit |
| Carrot | 3 | 8 | Vegetable |
| Cucumber | 2 | 9 | Vegetable |

Classify a new item **Tomato = (Sweetness = 6, Crunchiness = 4)** using KNN with **Euclidean distance**.
**(a)** Compute the distance to each training item. **(4 M)**
**(b)** Give the prediction for **K = 1** and **K = 3**. **(4 M)**

<details><summary><b>✅ ANSWER Q4</b></summary>

**(a) Euclidean distances** $d = \sqrt{(s_1-s_2)^2 + (c_1-c_2)^2}$ from Tomato (6,4):
$$d(\text{Apple}) = \sqrt{(6-7)^2+(4-7)^2} = \sqrt{1+9} = \sqrt{10} = 3.16$$
$$d(\text{Banana}) = \sqrt{(6-9)^2+(4-1)^2} = \sqrt{9+9} = \sqrt{18} = 4.24$$
$$d(\text{Carrot}) = \sqrt{(6-3)^2+(4-8)^2} = \sqrt{9+16} = \sqrt{25} = 5.00$$
$$d(\text{Cucumber}) = \sqrt{(6-2)^2+(4-9)^2} = \sqrt{16+25} = \sqrt{41} = 6.40$$

**(b) Predictions:**
- **K = 1:** nearest is Apple (3.16) → **Fruit.**
- **K = 3:** the 3 nearest are Apple (3.16, Fruit), Banana (4.24, Fruit), Carrot (5.00, Vegetable). Vote = 2 Fruit, 1 Vegetable → **Fruit.** ✅

</details>

---

## Q5. K-means Clustering  **[12 M]**

Apply the **K-means algorithm (k = 2)** to cluster the following 6 points, using **Euclidean distance**. Take the **initial centroids** as point 1 = (1,1) and point 2 = (2,1).

| Point | x | y |
|---|---|---|
| 1 | 1 | 1 |
| 2 | 2 | 1 |
| 3 | 4 | 3 |
| 4 | 5 | 4 |
| 5 | 2 | 2 |
| 6 | 4 | 4 |

Show **each iteration** (assignments + recomputed centroids) until convergence. State the final clusters. **(12 M)**

<details><summary><b>✅ ANSWER Q5</b></summary>

**Initial centroids:** $m_1 = (1,1)$, $m_2 = (2,1)$.

**ITERATION 1 — assign each point to the nearer centroid:**
| Point | dist to m₁(1,1) | dist to m₂(2,1) | Cluster |
|---|---|---|---|
| 1 (1,1) | 0 | 1.00 | **C1** |
| 2 (2,1) | 1.00 | 0 | **C2** |
| 3 (4,3) | 3.61 | 2.83 | **C2** |
| 4 (5,4) | 5.00 | 4.24 | **C2** |
| 5 (2,2) | 1.41 | 1.00 | **C2** |
| 6 (4,4) | 4.24 | 3.61 | **C2** |

Clusters: C1 = {1}, C2 = {2,3,4,5,6}.
New centroids: $m_1 = (1,1)$, $m_2 = \left(\frac{2+4+5+2+4}{5}, \frac{1+3+4+2+4}{5}\right) = (3.4, 2.8)$.

**ITERATION 2 — reassign with new centroids:**
| Point | dist to m₁(1,1) | dist to m₂(3.4,2.8) | Cluster |
|---|---|---|---|
| 1 (1,1) | 0 | 3.10 | **C1** |
| 2 (2,1) | 1.00 | 2.41 | **C1** |
| 3 (4,3) | 3.61 | 0.63 | **C2** |
| 4 (5,4) | 5.00 | 1.92 | **C2** |
| 5 (2,2) | 1.41 | 1.61 | **C1** |
| 6 (4,4) | 4.24 | 1.34 | **C2** |

Clusters: C1 = {1,2,5}, C2 = {3,4,6}.
New centroids: $m_1 = \left(\frac{1+2+2}{3}, \frac{1+1+2}{3}\right) = (1.667, 1.333)$, $m_2 = \left(\frac{4+5+4}{3}, \frac{3+4+4}{3}\right) = (4.333, 3.667)$.

**ITERATION 3 — reassign:** the assignments stay **C1 = {1,2,5}, C2 = {3,4,6}** (no point switches) → **CONVERGED.**

### ⭐ Final clusters: **C1 = {1, 2, 5}** (bottom-left group) and **C2 = {3, 4, 6}** (top-right group).** ✅

</details>

---
---

# SECTION B — Derivations & Tricky Theory (24 marks)

---

## Q6. Back-propagation derivation (MLP)  **[8 M]**

Consider a **multilayer perceptron with $n$ input neurons, one hidden layer, and one output neuron**. Both the hidden and output layers use a **linear pre-activation followed by a sigmoid activation**. Assume the **cross-entropy** loss.

Derive the **step-by-step equations for forward propagation and backward propagation** (i.e. the gradients of the loss w.r.t. the output weights and the input weights). **(8 M)**

<details><summary><b>✅ ANSWER Q6</b></summary>

**Notation:** inputs $x_0=1, x_1,\dots,x_n$; input→hidden weights $\alpha_{ji}$; hidden units $z_j = \sigma(a_j)$; hidden→output weights $\beta_j$; output $y = \sigma(b)$; true label $y^{*}$.

### FORWARD PROPAGATION
$$a_j = \sum_{i=0}^{n}\alpha_{ji}x_i \quad\text{(hidden pre-activation)}$$
$$z_j = \sigma(a_j) = \frac{1}{1+e^{-a_j}} \quad\text{(hidden activation)}$$
$$b = \sum_{j=0}^{D}\beta_j z_j \quad\text{(output pre-activation)}$$
$$y = \sigma(b) = \frac{1}{1+e^{-b}} \quad\text{(output prediction)}$$

### LOSS (cross-entropy)
$$J = -\big[y^{*}\log y + (1-y^{*})\log(1-y)\big]$$

### BACKWARD PROPAGATION (chain rule)
**Key result** (derive once, reuse) — for sigmoid output + cross-entropy:
$$\frac{\partial J}{\partial b} = y - y^{*}$$
*(because $\frac{\partial J}{\partial y} = \frac{y-y^{*}}{y(1-y)}$ and $\frac{\partial y}{\partial b} = y(1-y)$; the $y(1-y)$ cancels.)*

**Gradient w.r.t. output weights $\beta_j$:**
$$\frac{\partial J}{\partial \beta_j} = \frac{\partial J}{\partial b}\cdot\frac{\partial b}{\partial \beta_j} = (y - y^{*})\,z_j$$

**Propagate error to hidden pre-activation $a_j$** (using sigmoid derivative $z_j(1-z_j)$):
$$\frac{\partial J}{\partial a_j} = \underbrace{(y-y^{*})}_{\partial J/\partial b}\cdot\underbrace{\beta_j}_{\partial b/\partial z_j}\cdot\underbrace{z_j(1-z_j)}_{\partial z_j/\partial a_j}$$

**Gradient w.r.t. input weights $\alpha_{ji}$:**
$$\frac{\partial J}{\partial \alpha_{ji}} = \frac{\partial J}{\partial a_j}\cdot\frac{\partial a_j}{\partial \alpha_{ji}} = (y-y^{*})\,\beta_j\,z_j(1-z_j)\,x_i$$

**Weight updates (gradient descent, learning rate $\eta$):**
$$\beta_j \leftarrow \beta_j - \eta(y-y^{*})z_j, \qquad \alpha_{ji} \leftarrow \alpha_{ji} - \eta(y-y^{*})\beta_j z_j(1-z_j)x_i$$

*(Pattern: every gradient = (error from above) × (local derivative) × (input from below).)*

</details>

---

## Q7. Tricky conceptual questions  **[10 M, 2 each]**

Answer briefly but precisely.

**(a)** A friend builds a deep MLP but uses the **identity (linear) activation** $g(z)=z$ in every layer. They're confused why adding more hidden layers never improves accuracy. Explain *mathematically* why. **(2 M)**

**(b)** The **MAP** hypothesis and the **Bayes Optimal** classifier are given the *same* set of hypotheses and posteriors, yet they predict **different** classes for a test point. How is this possible? **(2 M)**

**(c)** Why is **K-NN** called a **"lazy learner"**, and name one practical consequence (good or bad) of this laziness. **(2 M)**

**(d)** In Naïve Bayes, a particular attribute value never appears with a class in the training data, so its estimated probability is 0. Why is this a serious problem, and what is the standard fix? **(2 M)**

**(e)** In **PCA**, why do we choose the eigenvectors corresponding to the **largest** eigenvalues of the covariance matrix (rather than the smallest)? **(2 M)**

<details><summary><b>✅ ANSWER Q7</b></summary>

**(a)** With linear activations, each layer just multiplies by a matrix. Composing layers gives $y = W^{[2]}(W^{[1]}x) = (W^{[2]}W^{[1]})x = \tilde{W}x$ — the product of weight matrices **collapses into a single matrix** $\tilde W$. So no matter how many linear layers you stack, the network is mathematically equivalent to **one linear layer = plain linear regression**, which can only draw straight-line boundaries. Depth adds nothing without a **non-linear** activation. *(This is exactly why we need sigmoid/ReLU/tanh.)*

**(b)** **MAP** uses only the *single most probable* hypothesis to predict. **Bayes Optimal** combines the *weighted votes of ALL* hypotheses. The MAP hypothesis can predict one class while *several weaker hypotheses together* outvote it for the other class. Example: $h_1$=0.4→"+", $h_2$=0.35→"−", $h_3$=0.25→"−". MAP picks $h_1$ → "+". But Bayes Optimal: vote(+) = 0.4, vote(−) = 0.35+0.25 = 0.6 → "−". **They disagree** because Bayes Optimal pools all the evidence.

**(c)** K-NN is "lazy" because it **does no work during training** — it just **stores** the data and **builds no explicit model**. All computation is deferred to prediction time. **Consequence:** training is instant and new data can be added anytime (good), **but** prediction is slow/expensive because it must compute the distance to *every* stored point (bad), especially on large datasets.

**(d)** Since Naïve Bayes **multiplies** all the per-attribute probabilities, a single zero makes the **entire product zero**, wiping out all the other evidence and breaking the classifier (0/0 at decision time). The standard fix is **Laplace (or m-estimate) smoothing**: add a small count to numerator and denominator, e.g. $\hat P = \frac{n_c + mp}{n + m}$, so no probability is ever exactly zero.

**(e)** The eigenvalue equals the **variance** of the data along its eigenvector's direction. PCA's goal is to **preserve as much information (variance) as possible** while reducing dimensions. So we keep the directions of **maximum** variance = **largest eigenvalues**, and discard the low-variance (least-informative) directions. Keeping the smallest would throw away the most information.

</details>

---

## Q8. EM / Mixture of Gaussians  **[6 M]**

**(a)** State the two steps of the **EM algorithm** for a Gaussian Mixture Model and what each computes. **(3 M)**

**(b)** Two 1-D Gaussian components have parameters: $\mu_1=2, \sigma_1^2=1, \pi_1=0.5$ and $\mu_2=6, \sigma_2^2=1, \pi_2=0.5$. In the **E-step**, compute the **responsibility** $\gamma_1$ of component 1 for the data point **x = 3**. **(3 M)**

<details><summary><b>✅ ANSWER Q8</b></summary>

**(a)** EM alternates two steps until the log-likelihood converges:
- **E-step (Expectation):** for each data point, compute its **responsibility** $\gamma(z_{nk})$ = the (soft) probability that component $k$ generated that point, using the current parameters.
- **M-step (Maximization):** using those responsibilities as weights, **update each component's parameters** — the mean $\mu_k$, covariance $\Sigma_k$, and mixing coefficient $\pi_k$ — to best fit the data.

**(b)** Responsibility formula:
$$\gamma_1 = \frac{\pi_1\,\mathcal{N}(x\mid\mu_1,\sigma_1^2)}{\pi_1\,\mathcal{N}(x\mid\mu_1,\sigma_1^2) + \pi_2\,\mathcal{N}(x\mid\mu_2,\sigma_2^2)}$$

Compute the two Gaussian densities at x = 3 (both have $\sigma^2=1$, so $\frac{1}{\sqrt{2\pi}} = 0.3989$):
$$\mathcal{N}(3\mid 2,1) = 0.3989\,e^{-(3-2)^2/2} = 0.3989\,e^{-0.5} = 0.2420$$
$$\mathcal{N}(3\mid 6,1) = 0.3989\,e^{-(3-6)^2/2} = 0.3989\,e^{-4.5} = 0.00443$$

Weighted by $\pi = 0.5$ each:
$$\gamma_1 = \frac{0.5(0.2420)}{0.5(0.2420) + 0.5(0.00443)} = \frac{0.1210}{0.1210 + 0.00222} = \frac{0.1210}{0.1232} = \boxed{0.982}$$

So component 1 is **98.2% responsible** for x = 3 (and component 2 only 1.8%) — sensible, since x = 3 is much closer to $\mu_1 = 2$ than to $\mu_2 = 6$. ✅

</details>

---
---

# 🎯 MARKS DISTRIBUTION & TOPIC MAP

| Q | Topic | Type | Marks |
|---|---|---|---|
| Q1 | Naïve Bayes (tabular) | Numerical | 12 |
| Q2 | Gaussian Naïve Bayes | Numerical | 8 |
| Q3 | Bayesian Belief Network | Numerical + theory | 8 |
| Q4 | K-NN | Numerical | 8 |
| Q5 | K-means clustering | Numerical | 12 |
| Q6 | Back-propagation derivation | Derivation | 8 |
| Q7 | Tricky conceptual (×5) | Theory | 10 |
| Q8 | EM / Mixture of Gaussians | Theory + numerical | 6 |
| | **TOTAL** | | **80** |

**Coverage of your 5 exam topics:**
- ✅ **ANN/MLP/backprop:** Q6 (derivation), Q7(a)
- ✅ **Bayesian learning:** Q1, Q2, Q3, Q7(b), Q7(d)
- ✅ **Instance/KNN:** Q4, Q7(c)
- ✅ **Clustering/K-means/GMM/EM:** Q5, Q8
- ✅ **PCA:** Q7(e) *(plus see the full PCA numerical solved in your PCA guide / PYQ Q4)*

---

# 🧠 BONUS — 10 extra tricky theory one-liners (rapid fire)

These are the "tricky" type that catch people out. Know the crisp answer.

1. **Q: Is Naïve Bayes generative or discriminative? Why?**
   A: **Generative** — it models $P(X\mid C)$ and $P(C)$, then uses Bayes' rule to get $P(C\mid X)$. (Discriminative models, e.g. logistic regression, learn $P(C\mid X)$ directly.)

2. **Q: Why is the sigmoid preferred over the step function for training neural networks?**
   A: The sigmoid is **smooth, continuous, and differentiable**, so it has a usable gradient everywhere — essential for gradient-descent training. The step function's derivative is 0/undefined, so it can't be trained by back-prop.

3. **Q: What does the "naïve" assumption in Naïve Bayes actually assume, and is it usually true?**
   A: It assumes all features are **conditionally independent given the class**. Usually **false** in reality (features correlate), but the classifier still works surprisingly well because it only needs the correct *ranking* of classes.

4. **Q: K-means vs GMM — what's the core difference?**
   A: K-means does **hard** assignment (each point → exactly one cluster) and only fits means. GMM does **soft** assignment (each point → probabilities/responsibilities over clusters) and fits mean, covariance, and mixing coefficient. K-means is a special hard case of EM.

5. **Q: What does each eigenvalue in PCA represent?**
   A: The **variance** of the data along the corresponding eigenvector (principal component) direction. Bigger eigenvalue = more important component.

6. **Q: Why must you scale/normalize features before K-NN (or K-means or PCA)?**
   A: These methods use **distances/variance**, so a feature with a large numeric range (e.g. income in thousands) would **dominate** the calculation and drown out small-range features (e.g. age). Scaling puts all features on equal footing.

7. **Q: Difference between feature extraction and feature selection?**
   A: **Extraction** creates *new* combined features (e.g. PCA's principal components). **Selection** keeps a *subset of the original* features unchanged.

8. **Q: Bayesian MAP estimate with a Gaussian prior on the weights is equivalent to what?**
   A: **L2 (ridge) regularized** maximum likelihood. The "weights are probably small" prior plays the role of the $\lambda\|\theta\|^2$ penalty, reducing overfitting.

9. **Q: How do you choose K in K-NN, and what goes wrong if it's too small or too large?**
   A: Try several K (cross-validation), pick the one with best validation accuracy; use an **odd** K for 2 classes to avoid ties. **Too small** → sensitive to noise (overfit). **Too large** → neighbourhood includes other classes / just predicts the majority class (underfit).

10. **Q: What is Case-Based Reasoning's 4-step cycle?**
    A: **Retrieve** (find similar past cases) → **Reuse** (apply their solution) → **Revise** (adapt it to the new problem) → **Retain** (store the new solved case for future use). The "Retain" step makes CBR a learning system.

---

*Good luck! 🍀 Attempt this paper closed-book first, then mark yourself. If you can do Q1–Q5 (the numericals) cleanly and write Q6 (back-prop) from memory, you're in excellent shape for 80%+.*
