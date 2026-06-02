# ✅ Practice Assignment — Solved (In-Syllabus Questions Only)

> **Scope:** This file solves only the questions whose topics are covered by the study guides in this folder
> (Bayesian/Naïve Bayes, K-Means, GMM/EM, and ANN's logistic-regression + gradient-descent material).
>
> **Solved:** Q3, Q4, Q6, Q7, Q8, Q10
> **Skipped (not a core topic in any guide):** Q1 (plain Linear Regression), Q2 (Quadratic Regression), Q5 (AdaBoost), Q9 (Random Forest)

| Q | Topic | Covered by | Status |
|---|---|---|---|
| 1 | Linear Regression | — (only mentioned in passing) | ⏭️ skipped |
| 2 | Non-Linear (Quadratic) Regression | — | ⏭️ skipped |
| 3 | Logistic Regression | ANN guide (sigmoid / logistic regression) | ✅ solved |
| 4 | Naïve Bayes | Bayesian Learning guide | ✅ solved |
| 5 | AdaBoost (Ensemble) | — | ⏭️ skipped |
| 6 | Gradient Descent | ANN guide (Slide 23) | ✅ solved |
| 7 | K-Means | Kmeans/GMM/EM guide | ✅ solved |
| 8 | GMM — likelihood & posterior | Kmeans/GMM/EM guide | ✅ solved |
| 9 | Random Forest (Ensemble) | — | ⏭️ skipped |
| 10 | GMM/EM — responsibility | Kmeans/GMM/EM guide | ✅ solved |

---

## Q3 — Logistic Regression: Disease Detection

**Model:** $P(y=1\mid x) = \dfrac{1}{1 + e^{-(w_0 + w_1 x)}}$ &nbsp;&nbsp; **Given:** $w_0 = -4,\; w_1 = 0.8$

### (a) Probability of disease at $x = 6$

**Step 1 — compute the linear part (the "logit" $z$):**
$$z = w_0 + w_1 x = -4 + 0.8(6) = -4 + 4.8 = 0.8$$

**Step 2 — pass through the sigmoid:**
$$P(y=1\mid x=6) = \frac{1}{1 + e^{-0.8}}$$
$e^{-0.8} \approx 0.4493$, so:
$$P = \frac{1}{1 + 0.4493} = \frac{1}{1.4493} = \boxed{0.690} \;\;(\approx 69.0\%)$$

### (b) Classify using threshold 0.5
$0.690 > 0.5$ → **classify as $y = 1$: the patient HAS the disease.** ✅

> 💡 The sigmoid squashes any real number into (0,1). A logit $z>0$ always gives $P>0.5$; here $z=0.8>0$, so "disease" before you even finish the arithmetic.

---

## Q4 — Naïve Bayes: Email Spam Detection

| | Prior $P(C)$ | $P(\text{offer}\mid C)$ | $P(\text{free}\mid C)$ |
|---|---|---|---|
| **Spam** | 0.4 | 0.7 | 0.8 |
| **Not Spam** | 0.6 | 0.1 | 0.2 |

New email contains **both** words. Naïve Bayes (assume words conditionally independent given class):
$$P(C\mid \text{email}) \propto P(C)\,P(\text{offer}\mid C)\,P(\text{free}\mid C)$$

**Step 1 — unnormalized scores:**
$$\text{Spam: } 0.4 \times 0.7 \times 0.8 = 0.224$$
$$\text{Not Spam: } 0.6 \times 0.1 \times 0.2 = 0.012$$

**Step 2 — evidence:** $P(\text{email}) = 0.224 + 0.012 = 0.236$

### (a) P(Spam | email)
$$\frac{0.224}{0.236} = \boxed{0.949} \;\;(\approx 94.9\%)$$

### (b) P(NotSpam | email)
$$\frac{0.012}{0.236} = \boxed{0.051} \;\;(\approx 5.1\%)$$
*(Check: 0.949 + 0.051 = 1.000 ✓)*

### (c) Prediction
$0.949 > 0.051$ → **SPAM.** ✅

> 💡 If only asked "which class," skip normalizing — just compare raw scores $0.224 > 0.012$.

---

## Q6 — Gradient Descent: Linear Regression Optimization

**Model:** $y = wx$ &nbsp; **Loss:** $J(w) = \tfrac{1}{2}(wx - y)^2$
**Given:** $x = 4,\; y = 20,\; w = 1,\; \eta = 0.1$

### (a) Gradient $\dfrac{dJ}{dw}$
By the chain rule:
$$\frac{dJ}{dw} = (wx - y)\cdot x$$
Plug in $w=1$: predicted $= wx = 1\times 4 = 4$, so error $= (4 - 20) = -16$:
$$\frac{dJ}{dw} = (-16)(4) = \boxed{-64}$$

### (b) One gradient-descent update
$$w_{\text{new}} = w - \eta\,\frac{dJ}{dw} = 1 - 0.1(-64) = 1 + 6.4 = \boxed{7.4}$$

> 💡 The gradient is negative (we're predicting too low), so the update *increases* $w$ — pushing the prediction $wx$ up toward $y=20$. (Next prediction: $7.4\times4 = 29.6$, now overshooting — a smaller $\eta$ would be gentler.)

---

## Q7 — K-Means Clustering: Customer Segmentation

**Points:** A(1,1), B(1.5,2), C(5,6), D(6,7)
**Initial centroids:** $C_1=(1,1)$, $C_2=(5,6)$

### (a) Assign each point to nearest centroid (Euclidean distance)

Distance $= \sqrt{(x_1-x_2)^2 + (y_1-y_2)^2}$. Compare distance to $C_1$ vs $C_2$:

| Point | dist to $C_1(1,1)$ | dist to $C_2(5,6)$ | Assigned |
|---|---|---|---|
| A(1,1) | $\sqrt{0+0}=0$ | $\sqrt{16+25}=6.40$ | **$C_1$** |
| B(1.5,2) | $\sqrt{0.25+1}=1.118$ | $\sqrt{12.25+16}=5.32$ | **$C_1$** |
| C(5,6) | $\sqrt{16+25}=6.40$ | $\sqrt{0+0}=0$ | **$C_2$** |
| D(6,7) | $\sqrt{25+36}=7.81$ | $\sqrt{1+1}=1.414$ | **$C_2$** |

**Cluster 1 = {A, B}, &nbsp; Cluster 2 = {C, D}**

### (b) New centroids (mean of each cluster)
$$C_1' = \left(\frac{1+1.5}{2},\, \frac{1+2}{2}\right) = \boxed{(1.25,\, 1.5)}$$
$$C_2' = \left(\frac{5+6}{2},\, \frac{6+7}{2}\right) = \boxed{(5.5,\, 6.5)}$$

> 💡 One K-Means iteration = **assign** (each point → nearest centroid), then **update** (centroid → mean of its members). Repeat until centroids stop moving.

---

## Q8 — Gaussian Mixture Model: Probability Calculation

**Component 1:** $\mu_1=100,\; \sigma_1^2=25\;(\sigma_1=5),\; \pi_1=0.6$
**Component 2:** $\mu_2=120,\; \sigma_2^2=16\;(\sigma_2=4),\; \pi_2=0.4$
**Observed pitch** $x = 110$

Gaussian: $\;f(x) = \dfrac{1}{\sqrt{2\pi}\,\sigma}\exp\!\left(-\dfrac{(x-\mu)^2}{2\sigma^2}\right)$

### (a) Likelihood under each Gaussian

**Component 1** ($\mu=100,\sigma=5$): exponent $= -\dfrac{(110-100)^2}{2(25)} = -\dfrac{100}{50} = -2$
$$f_1 = \frac{1}{\sqrt{2\pi}\,(5)}\,e^{-2} = \frac{1}{12.533}\,(0.13534) = \boxed{0.01080}$$

**Component 2** ($\mu=120,\sigma=4$): exponent $= -\dfrac{(110-120)^2}{2(16)} = -\dfrac{100}{32} = -3.125$
$$f_2 = \frac{1}{\sqrt{2\pi}\,(4)}\,e^{-3.125} = \frac{1}{10.027}\,(0.04394) = \boxed{0.004382}$$

### (b) Posterior probability that pitch belongs to Component 1
Weight each likelihood by its mixing coefficient $\pi$, then normalize:
$$\pi_1 f_1 = 0.6 \times 0.01080 = 0.006480$$
$$\pi_2 f_2 = 0.4 \times 0.004382 = 0.001753$$
$$P(\text{Comp 1}\mid x) = \frac{\pi_1 f_1}{\pi_1 f_1 + \pi_2 f_2} = \frac{0.006480}{0.006480 + 0.001753} = \frac{0.006480}{0.008233} = \boxed{0.787}\;\;(\approx 78.7\%)$$

> 💡 So pitch 110 most likely belongs to **Component 1** (≈ 79% vs ≈ 21% for Component 2) — even though 110 is between the two means, it's closer (in std-dev terms) to Comp 1 *and* Comp 1 has the higher prior weight.

---

## Q10 — GMM / EM: Responsibility Calculation

**Data point** $x = 5$
**Component 1:** $\mu_1=4,\; \sigma_1^2=1,\; \pi_1=0.5$
**Component 2:** $\mu_2=8,\; \sigma_2^2=1,\; \pi_2=0.5$

Gaussian (with $\sigma=1$): $\;f(x) = \dfrac{1}{\sqrt{2\pi}}\exp\!\left(-\dfrac{(x-\mu)^2}{2}\right)$

### (a) Gaussian likelihood for each component

**Component 1:** exponent $= -\dfrac{(5-4)^2}{2} = -0.5$
$$f_1 = \frac{1}{\sqrt{2\pi}}\,e^{-0.5} = 0.39894 \times 0.60653 = \boxed{0.24197}$$

**Component 2:** exponent $= -\dfrac{(5-8)^2}{2} = -\dfrac{9}{2} = -4.5$
$$f_2 = \frac{1}{\sqrt{2\pi}}\,e^{-4.5} = 0.39894 \times 0.011109 = \boxed{0.004432}$$

### (b) Responsibilities $\gamma(z_k)$
$$\pi_1 f_1 = 0.5 \times 0.24197 = 0.120985$$
$$\pi_2 f_2 = 0.5 \times 0.004432 = 0.002216$$
$$\gamma(z_1) = \frac{0.120985}{0.120985 + 0.002216} = \frac{0.120985}{0.123201} = \boxed{0.982}$$
$$\gamma(z_2) = 1 - 0.982 = \boxed{0.018}$$

### (c) Which component explains the point better?
$\gamma(z_1) = 0.982 \gg \gamma(z_2) = 0.018$ → **Component 1** explains $x=5$ far better. ✅
*(Makes sense: $x=5$ is just 1 unit from $\mu_1=4$ but 3 units from $\mu_2=8$.)*

> 💡 **Responsibility** = the posterior probability that component $k$ generated the point — the **E-step** of the EM algorithm. Equal mixing weights here ($\pi_1=\pi_2$), so the answer is driven purely by which mean is closer.

---

## ⏭️ Skipped questions (outside the folder's study-guide topics)

- **Q1 — Linear Regression** (least-squares slope/intercept): regression isn't a core topic in any guide here (only referenced in passing inside the ANN and Bayesian guides).
- **Q2 — Non-Linear / Quadratic Regression** (solve for $a,b,c$): same — not covered.
- **Q5 — AdaBoost weight update** (ensemble/boosting): no ensemble-learning guide in this folder.
- **Q9 — Random Forest majority voting** (ensemble/bagging): no ensemble-learning guide in this folder.

> If you want these four solved too, say so — they're standard and I can add them; they're just not backed by a study guide in this folder.
