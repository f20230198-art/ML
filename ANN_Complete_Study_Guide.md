# 🧠 Artificial Neural Networks (ANN) — Complete Slide-by-Slide Study Guide

> **Course:** Machine Learning (CS F464) — BITS Pilani Dubai
> **PPT:** ML_ANN.pdf (30 slides)
> **Reference for formulas:** CS229 Stanford Lecture Notes (Chapter 7 – Deep Learning, Chapter 2 – Logistic Regression)
> **Goal:** Explain *every* slide, *every* equation, *why* it works, in plain language — with solved examples and exam-focused tips.

---

## 📋 How to use this guide

I go through the PPT **slide by slide** (the slide number is in the heading like `🟦 Slide 4`). For each slide I give:
- **What the slide says** (plain English, 15-year-old level)
- **The equations**, explained term by term
- **Why it works / intuition**
- **Solved examples** where useful
- ⭐ **Exam tips** linked to your Previous Year Questions (PYQ)

> 🎯 **Most important slides for your exam:** Your PYQ **Q3(b)** asks you to *derive forward + backward propagation for an MLP with sigmoid activation and cross-entropy loss*. That is **Slides 23–28**. I've put extra detail there and added a full "exam-ready derivation" section at the end.

---

# PART 0 — The Big Picture (read this first)

A **neural network** is just a machine that takes numbers in (the *input*), does a chain of simple math operations (multiply, add, squash), and produces numbers out (the *output / prediction*).

The whole field is built up in layers of difficulty:

```
Biological neuron  →  McCulloch-Pitts neuron  →  Perceptron  →  Sigmoid neuron
        →  Multilayer Perceptron (MLP)  →  Feed-Forward Neural Network (FFNN)
        →  Train it with Gradient Descent  →  Compute gradients with Backpropagation
```

That progression IS the order of the PPT. Each step fixes a limitation of the previous one. Keep this map in your head.

---

# 🟦 Slide 1 — Title

Just the title: *Machine Learning CS F464, Dr. Pranav M. Pawar*. Nothing to learn.

---

# 🟦 Slide 2 — Contents (the roadmap)

The lecture covers, in order:

1. **Introduction** (what a neuron is)
2. **McCulloch–Pitts Neuron** (the first, simplest model)
3. **Perceptron Learning** (adds weights + a learning rule)
4. **Sigmoid Neuron** (makes output smooth)
5. **Multilayer Perceptron** (stack neurons → power)
6. **Network Training** (how to learn the weights = gradient descent)
7. **Backpropagation** (how to compute the gradients efficiently)

Think of it as **"build a brain cell, then connect many of them, then teach them."**

---

# 🟦 Slide 3 — Introduction: The Biological Neuron

### The idea
Artificial neural networks are **inspired by the brain**. The brain is made of ~86 billion tiny cells called **neurons**. Each neuron is a small "decision maker": it collects signals from other neurons, and if the total signal is strong enough, it "fires" (sends its own signal onward).

### The 4 parts of a biological neuron (memorize these names — they map to the math)

| Biological part | What it does | Artificial-neuron equivalent |
|---|---|---|
| **Dendrites** | Receive inputs from other neurons | The inputs $x_1, x_2, \dots, x_n$ |
| **Synapse** | The connection point between two neurons (controls signal strength) | The **weights** $w_1, w_2, \dots, w_n$ |
| **Soma** (cell body) | Processes / adds up the information | The **summation + activation** function |
| **Axon** | Transmits the neuron's output away | The **output** $y$ |

### Why this matters
Everything that follows is a **mathematical cartoon** of this picture: inputs come in (dendrites), each is scaled by a weight (synapse), they get summed and a decision is made (soma), and a result goes out (axon).

> 💡 **Analogy:** A neuron is like a strict teacher grading group work. Each group member ($x_i$) gives an opinion. The teacher trusts some members more than others (weight $w_i$). The teacher adds up the weighted opinions, and if the total crosses a passing mark (threshold), the group "passes" (outputs 1), otherwise "fails" (outputs 0).

---

# 🟦 Slide 4 — McCulloch–Pitts (MP) Neuron

### History
The **very first** mathematical model of a neuron, from **1943** (Warren McCulloch & Walter Pitts). It's super simple — inputs and outputs are only **0 or 1** (Boolean).

### How it works — two functions: `g` then `f`
The MP neuron does its job in **two steps**:

1. **`g` — aggregate (add up) the inputs:**

$$g(x_1, x_2, \dots, x_n) = g(\mathbf{x}) = \sum_{i=1}^{n} x_i$$

This just **sums** all the inputs. (Each input is 0 or 1, so $g$ counts how many inputs are "on".)

2. **`f` — make a decision using a threshold $\theta$:**

$$
y = f(g(\mathbf{x})) =
\begin{cases}
1 & \text{if } g(\mathbf{x}) \ge \theta \\
0 & \text{if } g(\mathbf{x}) < \theta
\end{cases}
$$

In words: **if the sum of inputs is at least $\theta$, output 1 (fire); otherwise output 0.**

### Key vocabulary
- **$\theta$ (theta) = threshold / thresholding parameter.** It's the "passing mark". This whole idea is called **Thresholding Logic**.
- **Excitatory input:** a normal input that *helps* turn the neuron on.
- **Inhibitory input:** a special "veto" input. **Rule: if ANY inhibitory input is 1, the output is forced to 0**, no matter what — like a single "NO" vote that cancels everything.

### Limitations (important!)
- Inputs/outputs are **only Boolean (0/1)** — can't handle real numbers like 2.7.
- **All inputs are treated equally** — there are no weights, so you can't say "input 1 matters more than input 2."
- The threshold $\theta$ has to be **hand-set by a human** — the neuron can't *learn* it.

> The Perceptron (Slide 7) fixes the "no weights / can't learn" problem.

---

# 🟦 Slide 5 — Boolean Functions using MP Neuron

You can build logic gates just by **choosing the right threshold $\theta$**!

### AND gate (output 1 only when ALL inputs are 1)
With 3 inputs, set **$\theta = 3$**.
- $g(\mathbf{x}) \ge 3$ only when $x_1=x_2=x_3=1$ (sum = 3).
- Any input being 0 makes the sum < 3 → output 0. ✅ That's exactly AND.

### OR gate (output 1 when AT LEAST ONE input is 1)
With 3 inputs, set **$\theta = 1$**.
- As soon as any single input is 1, the sum is ≥ 1 → output 1. ✅ That's exactly OR.

> 💡 **Trick to remember:** AND is "strict" → high threshold (need everyone). OR is "easy" → low threshold (need just one).

| Gate | Threshold $\theta$ (for $n$ inputs) |
|---|---|
| AND | $\theta = n$ (all of them) |
| OR | $\theta = 1$ (any one) |

---

# 🟦 Slide 6 — Geometric Interpretation of MP Neuron

### The key idea: a line that separates the "yes" points from the "no" points

Plot the inputs as points. For 2 inputs $(x_1, x_2)$, the possible points are the 4 corners of a square: $(0,0), (0,1), (1,0), (1,1)$.

The decision rule $\sum x_i \ge \theta$ draws a **straight line** $x_1 + x_2 = \theta$. Points on one side give output 1; points on the other side give output 0.

**OR function** ($\theta = 1$): the line $x_1 + x_2 = 1$ separates $(0,0)$ [output 0] from the other three corners [output 1].

**AND function** ($\theta = 2$): the line $x_1 + x_2 = 2$ separates $(1,1)$ [output 1] from the other three [output 0].

For 3 inputs it becomes a **plane** instead of a line (e.g. $x_1+x_2+x_3 = 1$), separating a 3D cube.

### ⭐ The BIG limitation: only **linearly separable** functions
> A single MP neuron (and as we'll see, a single perceptron too) can **only** represent functions where a single straight line / flat plane can split the "1" points from the "0" points.

A **linearly separable** function = you *can* draw one straight line so all the 1-outputs are on one side and all the 0-outputs on the other.

The famous function it **CANNOT** do is **XOR** (output 1 when inputs differ). No single straight line can separate XOR's points. **This is the whole reason we need multiple layers later (Slide 11–12).**

---

# 🟦 Slide 7 — Perceptron (Part 1)

### History
- **Frank Rosenblatt (1958)** invented the classical perceptron.
- **Refined by Minsky & Papert (1969)** into the model we use.

### What's NEW compared to MP neuron (the 2 big upgrades)
1. **Weights $w_i$ for each input** — now some inputs can matter more than others.
2. **Inputs can be real numbers**, not just 0/1.
3. (And there's a **learning rule** to *automatically find* the weights — Slide 9.)

### Compare the formulas side by side

**MP neuron** (no weights):
$$y = 1 \;\text{ if } \sum_{i=0}^{n} x_i \ge \theta, \qquad y = 0 \;\text{ if } \sum_{i=0}^{n} x_i < \theta$$

**Perceptron** (with weights $w_i$):
$$y = 1 \;\text{ if } \sum_{i=0}^{n} w_i \cdot x_i \ge \theta, \qquad y = 0 \;\text{ if } \sum_{i=0}^{n} w_i \cdot x_i < \theta$$

The only difference: each input $x_i$ is multiplied by its own **weight** $w_i$ before summing. The weight is the "importance" / "trust level" of that input (the synapse strength!).

---

# 🟦 Slide 8 — Perceptron (Part 2): The Bias Trick

### The problem with $\theta$
Carrying around a separate threshold $\theta$ is annoying. There's a clever trick to absorb it into the weights.

### Step 1 — Move $\theta$ to the left side
The rule $\sum w_i x_i \ge \theta$ is the same as:
$$\sum_{i=1}^{n} w_i x_i - \theta \ge 0$$

### Step 2 — Invent a fake input $x_0 = 1$ with weight $w_0 = -\theta$
Define a special extra input that is **always 1**, and give it weight $w_0 = -\theta$. Then $w_0 \cdot x_0 = -\theta \cdot 1 = -\theta$. Now the rule becomes beautifully simple:

$$y = 1 \;\text{ if } \sum_{i=0}^{n} w_i x_i \ge 0, \qquad y = 0 \;\text{ if } \sum_{i=0}^{n} w_i x_i < 0$$

(The sum now starts at $i=0$, which secretly includes the $-\theta$ term.)

### What is "bias"?
- **$w_0 = -\theta$ is called the BIAS.**
- The bias is a number the neuron adds *regardless of input*. It shifts the decision line left/right (or up/down). Think of it as the neuron's **default opinion / prior** before it even looks at the data.
- ⭐ **Key fact for exams:** *"Weights and biases depend on the data and need to be learned."* They are NOT set by hand (unlike MP's $\theta$). The data teaches them.

> 💡 **Analogy:** Bias is like a judge who is naturally lenient or strict before hearing any argument. A high (positive) bias = neuron fires easily; a very negative bias = neuron is hard to fire.

---

# 🟦 Slide 9 — Perceptron Learning Algorithm

This is the recipe that **automatically finds the weights** from labelled examples. This is "learning."

### Setup
- **P** = set of all input examples whose correct label is **1** (positive class).
- **N** = set of all input examples whose correct label is **0** (negative class).
- Start with **random weights** $\mathbf{w} = [w_1, w_2, \dots, w_N]$.

### The algorithm (in plain English)
```
Initialize w randomly
while NOT converged (i.e., while some point is still misclassified):
    Pick a random example x from P ∪ N (all examples)

    Case A: x is a POSITIVE point (should be 1) but the neuron says ≤ 0 (wrong!):
        →  w = w + x      (push the weights TOWARD this point)

    Case B: x is a NEGATIVE point (should be 0) but the neuron says ≥ 0 (wrong!):
        →  w = w - x      (push the weights AWAY from this point)
end
// Converges = every example is classified correctly
```

### Why does adding/subtracting $\mathbf{x}$ work? (the intuition)
The neuron's score is $\mathbf{w} \cdot \mathbf{x}$ (a dot product). The dot product is bigger when $\mathbf{w}$ and $\mathbf{x}$ point in similar directions.

- **Positive point misclassified** (score too low): we want a *higher* score. Adding $\mathbf{x}$ to $\mathbf{w}$ makes $\mathbf{w}$ point more toward $\mathbf{x}$, so next time $\mathbf{w}\cdot\mathbf{x}$ is bigger. ✅
- **Negative point misclassified** (score too high): we want a *lower* score. Subtracting $\mathbf{x}$ makes $\mathbf{w}$ point away from $\mathbf{x}$, so $\mathbf{w}\cdot\mathbf{x}$ shrinks. ✅

We do nothing when a point is already correct.

### Definition: Linearly Separable (formal version from the slide)
> Two sets $P$ and $N$ in $n$-dimensional space are **absolutely linearly separable** if there exist $n+1$ numbers $w_0, w_1, \dots, w_n$ such that every point in $P$ satisfies $\sum_{i=1}^n w_i x_i > w_0$ and every point in $N$ satisfies $\sum_{i=1}^n w_i x_i < w_0$.

**Perceptron Convergence Theorem (good to mention in exam):** If the data is linearly separable, this algorithm is *guaranteed* to find a separating line in a finite number of steps. If the data is NOT linearly separable (e.g. XOR), it will loop forever.

---

# 🟦 Slide 10 — Solved Example: Computing a Neuron's Output

### Given
A single neuron with 3 inputs and weights:
$$w_1 = 2, \quad w_2 = -4, \quad w_3 = 1$$
Activation function (a step function):
$$\varphi(v) = \begin{cases} 1 & \text{if } v \ge 0 \\ 0 & \text{otherwise} \end{cases}$$
The neuron computes $v = \sum_{i=1}^{3} w_i x_i = w_1 x_1 + w_2 x_2 + w_3 x_3$, then $y = \varphi(v)$.

### Pattern P1: inputs $(x_1, x_2, x_3) = (1, 0, 0)$
$$v = 2(1) - 4(0) + 1(0) = 2$$
Since $2 \ge 0$: $\;y = \varphi(2) = 1$ ✅

### Pattern P2: inputs $(x_1, x_2, x_3) = (0, 1, 1)$
$$v = 2(0) - 4(1) + 1(1) = -3$$
Since $-3 < 0$: $\;y = \varphi(-3) = 0$ ✅

> ⭐ **Exam skill:** This is the most basic "compute the output" question. Steps: (1) multiply each input by its weight, (2) add them up to get $v$, (3) apply the activation function. **Don't forget the bias** if one is given (add $w_0$).

---

# 🟦 Slide 11 — Multilayer Perceptron (MLP) — Part 1

### The fix for XOR: stack neurons in LAYERS
One neuron can only draw one line. But what if we use **several neurons** and feed their outputs into **another neuron**? Now we can combine lines → draw curves and complex regions → solve XOR and beyond!

### The 3-layer structure (from the example figure)
```
        y                      ← OUTPUT LAYER (1 neuron, green)
     ↗ ↑ ↑ ↖
   h1 h2 h3 h4                  ← HIDDEN LAYER (4 perceptrons, purple)
    ↖ ↗ ↖ ↗
      x1  x2                    ← INPUT LAYER (just the inputs)
```

- **Input layer:** the raw inputs $x_1, x_2$ (not really "neurons", just the data entering).
- **Hidden layer:** 4 perceptrons. We call their outputs $h_1, h_2, h_3, h_4$. It's called "hidden" because we don't directly see its values — they're internal.
- **Output layer:** 1 neuron that combines $h_1 \dots h_4$ into the final answer $y$.

### Weights in the example
- **Layer-1 weights** (input → hidden): each is either $w = -1$ (red edges) or $w = +1$ (blue edges).
- **Layer-2 weights** (hidden → output): $w_1, w_2, w_3, w_4$.
- The output neuron has **bias = −2** in the figure.

> 💡 The hidden neurons each detect a simple pattern (one line). The output neuron then **combines** those simple patterns into a complicated decision. That's the power of layers.

---

# 🟦 Slide 12 — Multilayer Perceptron (MLP) — Part 2

### The "Representation Power" rule (worth memorizing)
> **Any Boolean function of $n$ inputs can be represented by a network with:**
> - **1 hidden layer containing $2^n$ perceptrons**, and
> - **1 output neuron.**

The figure shows $n=3$ inputs → $2^3 = 8$ hidden perceptrons → 1 output (bias = −3).

### Why $2^n$?
With $n$ Boolean inputs there are $2^n$ possible input combinations (rows in the truth table). In the worst case you dedicate **one hidden neuron per row that should output 1**. Each hidden neuron "lights up" for exactly one specific input pattern, and the output OR's them together.

> ⭐ **Exam soundbite:** *"A single hidden layer is enough to represent any Boolean function (using up to $2^n$ neurons)."* This is the discrete cousin of the **Universal Approximation Theorem** (one hidden layer can approximate any continuous function).

---

# 🟦 Slide 13 — Perceptron vs Sigmoid Neuron

### The problem with the perceptron's step function
The perceptron uses a **step function** (output jumps suddenly from 0 to 1). Look at its graph: a flat line, then a sudden vertical cliff, then flat again.

Three fatal properties of the step function:
- ❌ **Not smooth** (has a sharp jump)
- ❌ **Not continuous** (it teleports from 0 to 1)
- ❌ **Not differentiable** (you can't take its slope at the jump)

**Why does "not differentiable" matter so much?** Because to *learn* with gradient descent (Slide 23) we need to compute **slopes (derivatives)** of the output. A step function's derivative is 0 everywhere (flat parts) and undefined at the jump → **no useful gradient → can't learn smoothly.**

### The fix: the Sigmoid (logistic) neuron
Replace the step with a smooth **S-shaped curve** called the **sigmoid**:

$$y = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \text{where } z = \sum_{i=0}^{n} w_i x_i$$

The sigmoid's graph rises smoothly from 0 (far left) to 1 (far right). Properties:
- ✅ **Smooth** (no sharp corners)
- ✅ **Continuous** (no jumps)
- ✅ **Differentiable** (has a slope everywhere) ← this is what lets us train!

### Behaviour (from CS229 notes, §2.1)
- As $z \to +\infty$, $\sigma(z) \to 1$.
- As $z \to -\infty$, $\sigma(z) \to 0$.
- $\sigma(0) = 0.5$ (the "uncertain" middle).
- Output is **always between 0 and 1** → we can read it as a **probability**.

### ⭐ The magic derivative of the sigmoid (MEMORIZE — used in backprop)
$$\boxed{\sigma'(z) = \sigma(z)\,(1 - \sigma(z))}$$

**Proof (from CS229 §2.1):**
$$
\sigma'(z) = \frac{d}{dz}\frac{1}{1+e^{-z}}
= \frac{e^{-z}}{(1+e^{-z})^2}
= \frac{1}{1+e^{-z}} \cdot \frac{e^{-z}}{1+e^{-z}}
= \sigma(z)\big(1 - \sigma(z)\big)
$$

This is gorgeous: the slope of the sigmoid is computed *from its own output* — no extra exponentials needed. This makes backprop fast.

---

# 🟦 Slide 13b — When is ANN the right tool? (Most appropriate problems) ⭐

ANN works best when the problem has these characteristics (a classic exam list-question):

- **Instances are described by many attribute–value pairs** (lots of features).
- **The target output may be discrete-valued, real-valued, or a vector** (ANNs are flexible about output type).
- **Training examples may contain errors / noise** — ANNs are robust to noisy data.
- **Long training times are acceptable** (training is slow…).
- …but **fast evaluation of the learned target function is needed** (once trained, prediction is quick).

> 💡 Memory hook: *many features, any output type, noise-tolerant, slow to train but fast to use.*

---

# 🟦 Slide 13c — Network Connection Types & Types of Learning

**Connection structures:**

| Type | Description |
|---|---|
| **Single-layer feed-forward** | Only an input and an output layer — no hidden layer. Data flows one way. |
| **Multilayer (feed-forward)** | Has one or more **hidden layers** between input and output. |
| **Single-node with own feedback** | A neuron whose output loops back into itself (a feedback connection). |
| **Single-layer recurrent** | Outputs feed back as inputs (loops), but no hidden layer. |
| **Multilayer recurrent** | Recurrent network **with** hidden layers — feedback loops + hidden layers. |

> A **feed-forward** network has no loops; a **recurrent** network has feedback connections (output fed back as input).

**Two types of learning in a neural network:**

1. **Parameter learning** — updates the **weights** (and biases). This is what backprop/gradient descent does.
2. **Structure learning** — changes the **network structure** itself (number of processing elements/neurons and their connection types).

---

# 🟦 Slide 14 — Feed-Forward Neural Network (FFNN) — Part 1

A **Feed-Forward Neural Network** is just a tidy, general MLP where data flows **one direction only**: input → hidden layers → output (never backwards during prediction). "Feed-forward" = no loops.

### Notation (this notation is used in ALL the following slides — learn it!)

| Symbol | Meaning |
|---|---|
| Input | An $N$-dimensional vector $\mathbf{x} = (x_1, \dots, x_n)$ |
| $L$ | Total number of layers. Input is **layer 0**, output is **layer $L$**. |
| $L - 1$ | Number of **hidden** layers (the example shows 2 hidden layers) |
| $n$ | Number of neurons in each hidden layer |
| $k$ | Number of neurons in the **output** layer (= number of classes) |
| $a_i$ | **Pre-activation** of layer $i$ — the raw weighted sum *before* squashing |
| $h_i$ | **Activation** of layer $i$ — the value *after* applying activation function |
| $W_i$ | Weight matrix between layer $i-1$ and layer $i$ |
| $b_i$ | Bias vector for layer $i$ |

### The split: pre-activation vs activation (very important concept)
Every neuron does its work in **two stages** (just like MP's `g` then `f`):
1. **Pre-activation $a_i$** = weighted sum + bias (a *linear* step).
2. **Activation $h_i$** = squash $a_i$ through a nonlinear function $g$ (e.g. sigmoid).

### Dimensions (from the slide)
- For hidden layers $0 < i < L$: weight $W_i \in \mathbb{R}^{n\times n}$, bias $b_i \in \mathbb{R}^{n}$.
- For the output layer: weight $W_L \in \mathbb{R}^{n\times k}$, bias $b_L \in \mathbb{R}^{k}$.

> 💡 **Why two stages?** The linear part ($a_i$) does the "mixing" of inputs; the nonlinear part ($h_i$) adds the "curviness" that lets the network learn complex shapes. Without the nonlinear part the whole network collapses into one big linear function (see Slide 17, "why not identity").

---

# 🟦 Slide 15 — FFNN Part 2: Pre-activation, worked out with matrices

### The pre-activation formula (THE core equation)
$$\boxed{a_i(x) = b_i + W_i\, h_{i-1}(x)}$$

In words: to get layer $i$'s pre-activation, take the **previous layer's activation** $h_{i-1}$, multiply by this layer's **weight matrix** $W_i$, and add this layer's **bias** $b_i$.

### Worked example for the first hidden layer ($a_1 = b_1 + W_1 h_0$)
Here $h_0 = x$ (the input itself). With 3 inputs and 3 neurons, written out as matrices:

$$
\begin{bmatrix} a_{11} \\ a_{12} \\ a_{13} \end{bmatrix}
=
\begin{bmatrix} b_{1} \\ b_{2} \\ b_{3} \end{bmatrix}
+
\begin{bmatrix}
W_{111} & W_{112} & W_{113} \\
W_{121} & W_{122} & W_{123} \\
W_{131} & W_{132} & W_{133}
\end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix}
$$

Multiplying out, each neuron's pre-activation is a weighted sum of all inputs plus its bias:
$$
\begin{aligned}
a_{11} &= W_{111}x_1 + W_{112}x_2 + W_{113}x_3 + b_{1} \\
a_{12} &= W_{121}x_1 + W_{122}x_2 + W_{123}x_3 + b_{2} \\
a_{13} &= W_{131}x_1 + W_{132}x_2 + W_{133}x_3 + b_{3}
\end{aligned}
$$

Compactly: the $j$-th neuron's pre-activation is
$$a_{1j} = \sum_i W_{1ji}\, x_i + b_{1j}$$

> 💡 **Why matrices?** Doing one neuron at a time with `for` loops is slow. Writing it as one matrix multiply $W_i h_{i-1}$ lets the computer (especially a GPU) do all neurons **at once** in parallel — this is "vectorization" (Slide is implied; CS229 §7.2 spends a lot of time on this). Same math, way faster.

---

# 🟦 Slide 16 — FFNN Part 3: Activation

### Two formulas now
**Pre-activation** (linear), same as before:
$$a_i(x) = b_i + W_i\, h_{i-1}(x)$$

**Activation** (nonlinear squash):
$$\boxed{h_i(x) = g\big(a_i(x)\big)}$$

where $g$ is the **activation function** applied **element-wise** (to each neuron separately).

### Worked example
$$
\begin{bmatrix} h_{11} \\ h_{12} \\ h_{13} \end{bmatrix}
= g\!\left( \begin{bmatrix} a_{11} \\ a_{12} \\ a_{13} \end{bmatrix} \right)
= \begin{bmatrix} g(a_{11}) \\ g(a_{12}) \\ g(a_{13}) \end{bmatrix}
$$

If $g$ is the sigmoid, then for example:
$$g(a_{13}) = \sigma(a_{13}) = \frac{1}{1 + e^{-a_{13}}}$$

**Element-wise** means: each neuron squashes its own pre-activation independently. Neuron 1's sigmoid doesn't depend on neuron 2's value.

---

# 🟦 Slide 17 — FFNN Part 4: The full forward pass + "why nonlinearity?"

### Putting it all together (the complete forward computation)
- Pre-activation: $a_i(x) = b_i + W_i h_{i-1}(x)$
- Activation: $h_i(x) = g(a_i(x))$ — $g$ = hidden activation (sigmoid, tanh, ReLU…)
- **Final output** uses a possibly different **output activation** $O$:

$$\boxed{f(x) = h_L(x) = O\big(a_L(x)\big)}$$

- $O$ = output activation function:
  - **Softmax** for multi-class classification (turns scores into probabilities that sum to 1),
  - **Linear (identity)** for regression (predicting a real number),
  - **Sigmoid** for binary classification.

To simplify notation, the slides drop the "$(x)$" and just write $a_i$ and $h_i$.

### ⭐ "Why not use the identity function $g(z) = z$?" (a classic exam question — CS229 §7.2)
Suppose we made the activation just $g(z) = z$ (do nothing). Watch what happens to a 2-layer network (assume biases = 0):

$$
\begin{aligned}
\bar h_\theta(x) &= W^{[2]} a^{[1]} \\
&= W^{[2]} \sigma(z^{[1]}) \\
&= W^{[2]} z^{[1]} \qquad (\text{since } \sigma(z)=z) \\
&= W^{[2]} W^{[1]} x \\
&= \tilde W x \qquad \text{where } \tilde W = W^{[2]} W^{[1]}
\end{aligned}
$$

**Two weight matrices collapsed into ONE matrix $\tilde W$!** So no matter how many layers you stack, a linear-only network is just **one big linear function** = plain linear regression. It can only draw straight lines.

> ✅ **Conclusion:** The **nonlinear** activation (sigmoid/ReLU/tanh) is what gives the network its power. Without it, depth is pointless. *Nonlinearity = the secret sauce.*

---

# 🟦 Slide 18 — Supervised Learning in an FFNN

This slide frames training using the standard "ML recipe" (which your PYQ Q1(b) also asks about!).

### The components
- **Data:** $\{x_i, y_i\}_{i=1}^{N}$ — pairs of (input, correct answer).
- **Model** (the function the network computes, for $L=3$):
$$\hat y_i = f(x_i) = O\big(W^{[3]}\, g(W^{[2]}\, g(W^{[1]}x + b_1) + b_2) + b_3\big)$$
Read it inside-out: input → layer 1 (linear then $g$) → layer 2 (linear then $g$) → layer 3 (linear then output activation $O$).
- **Parameters** (the things we learn): $\theta = \{W_1, \dots, W_L,\; b_1, \dots, b_L\}$.
- **Algorithm:** **Gradient Descent with Backpropagation** (the next slides).
- **Loss / Objective / Error function** — measures how wrong we are. Example (mean squared error):
$$\min_{\theta}\; \frac{1}{N}\sum_{i=1}^{N}(\hat y_i - y_i)^2$$
In general we write $\min\; \mathscr{L}(\theta)$ where $\mathscr{L}$ depends on the parameters.

> 💡 **The whole game of training:** find the parameters $\theta$ that make the loss $\mathscr{L}(\theta)$ as small as possible. Small loss = predictions close to truth = good network.

---

# 🟦 Slides 19, 20, 21 — Decision Boundaries (how depth adds power)

These three slides show *visually* what each amount of depth can carve out. **This is a favorite conceptual exam question.**

### 🟦 Slide 19 — **0 hidden layers** → a **linear classifier**
- The network is just one neuron → it can only draw **straight lines / hyperplanes**.
- Can separate data only if it's linearly separable. (Same limit as the single perceptron.)

### 🟦 Slide 20 — **1 hidden layer** → boundary of a **convex region** (open or closed)
- Combining several lines (one per hidden neuron) lets you enclose a **convex shape** (like a triangle, a slab, or a half-plane). "Convex" = no dents; a straight line between any two inside points stays inside.

### 🟦 Slide 21 — **2 hidden layers** → **combinations of convex regions** (any shape!)
- Now you can union/intersect multiple convex regions to make **arbitrary, even disconnected shapes** (two separate blobs, a crescent, the letters "B"/"S", etc.).

### Summary table (memorize this!)
| Hidden layers | What it can separate |
|---|---|
| **0** | A single straight line (linear / hyperplane) |
| **1** | One convex region (e.g. a polygon, a half-plane) |
| **2** | Any combination of convex regions (arbitrary shapes, even disconnected) |

> 💡 **Story:** More layers = more flexible "scissors" to cut the input space into the right shapes. 0 layers = one straight cut. 1 layer = cut out one solid blob. 2 layers = cut out *anything*.

---

# 🟦 Slide 22 — Activation Functions (the cheat-sheet table)

A list of common activation functions $f(x)$ and their derivatives $f'(x)$ (you need the derivatives for backprop!).

| Name | Equation $f(x)$ | Derivative $f'(x)$ | Notes |
|---|---|---|---|
| **Identity / Linear** | $x$ | $1$ | Used at output for regression |
| **Binary step** | $0$ if $x<0$, else $1$ | $0$ (undefined at $0$) | The old perceptron step — not differentiable |
| **Logistic (Sigmoid)** | $\dfrac{1}{1+e^{-x}}$ | $f(x)\,(1-f(x))$ | Output in $(0,1)$, read as probability ⭐ |
| **TanH** | $\dfrac{2}{1+e^{-2x}} - 1$ | $1 - f(x)^2$ | Output in $(-1,1)$, zero-centered |
| **ArcTan** | $\tan^{-1}(x)$ | $\dfrac{1}{x^2+1}$ | |
| **ReLU** (Rectified Linear Unit) | $0$ if $x<0$, else $x$ | $0$ if $x<0$, else $1$ | Most popular in modern deep nets — fast, avoids vanishing gradient |
| **PReLU / Leaky ReLU** | $\alpha x$ if $x<0$, else $x$ | $\alpha$ if $x<0$, else $1$ | Lets a little signal through for negative inputs |
| **ELU** | $\alpha(e^x-1)$ if $x<0$, else $x$ | $f(x)+\alpha$ if $x<0$, else $1$ | Smooth version of Leaky ReLU |
| **SoftPlus** | $\log_e(1+e^x)$ | $\dfrac{1}{1+e^{-x}}$ (= sigmoid!) | Smooth version of ReLU |

### Why so many? (intuition + CS229 §7.2 notes)
- **Sigmoid & TanH:** smooth and bounded, but their gradient **vanishes** (→ 0) when inputs are very large/small → deep networks learn slowly. Used less today.
- **ReLU & friends:** keep a gradient of 1 for positive inputs → much faster training of deep nets. ReLU is the modern default.
- **Identity:** only at the output for regression (so the network can output any real number, not just 0–1).

> ⭐ **Exam must-knows:** the **sigmoid derivative** $f(1-f)$ and the **tanh derivative** $1-f^2$. These show up in derivations.

### ➕ Binary vs Bipolar Sigmoid + the steepness parameter λ (from class notes)

Many textbooks/handwritten notes write the sigmoid with a **steepness parameter $\lambda$** (also called the *gain* or *slope* parameter). Two flavours:

**1. Binary sigmoid** (a.k.a. logistic / unipolar) — output range $(0, 1)$:
$$f(x) = \frac{1}{1 + e^{-\lambda x}}, \qquad f'(x) = \lambda\, f(x)\,[1 - f(x)]$$

**2. Bipolar sigmoid** — output range $(-1, +1)$:
$$f(x) = \frac{2}{1 + e^{-\lambda x}} - 1 = \frac{1 - e^{-\lambda x}}{1 + e^{-\lambda x}}, \qquad f'(x) = \frac{\lambda}{2}\,[1 + f(x)]\,[1 - f(x)]$$

> 💡 **What $\lambda$ does:** it controls **how steep** the S-curve is. Large $\lambda$ → the curve becomes almost a vertical step (sharp, decisive); small $\lambda$ → a gentle, gradual slope. (When $\lambda = 1$ the binary sigmoid is exactly the standard one above, and the bipolar sigmoid is exactly $\tanh(x/2)$ in shape.) In most exam problems $\lambda = 1$ unless stated otherwise.

> 💡 **Bipolar sigmoid = rescaled tanh.** Notice the bipolar sigmoid is just the tanh-shaped curve squashed into $(-1,1)$. Use **binary** when you want a probability/0–1 output, **bipolar** when you want a signed −1..+1 output.

**Mini worked example (from class notes):** if $\text{net} = 0.53$ and $\lambda = 1$:
- Binary sigmoid: $f = \dfrac{1}{1+e^{-0.53}} = \mathbf{0.625}$
- Bipolar sigmoid: $f = \dfrac{2}{1+e^{-0.53}} - 1 = \mathbf{0.259}$

(Same input, two different output ranges — that's the only difference.)

---

# 🟦 Slide 23 — Training a Neural Network (Part 1): Gradient Descent

### The big idea
We have a loss $\mathscr{L}(\theta)$ and want to make it small. **Gradient descent** = "walk downhill on the loss surface."

Imagine the loss as a hilly landscape and $\theta$ is your position. The **gradient** $\nabla\theta$ points in the direction of *steepest uphill*. So to go **down**, step in the **opposite** direction. Repeat until you're at the bottom (minimum loss).

### The algorithm (from the slide)
```
t ← 0
max_iterations ← 1000
Initialize  θ₀ = [W₁⁰, …, W_L⁰, b₁⁰, …, b_L⁰]      (random start)
while t++ < max_iterations:
    # 1) FORWARD PASS — run the network, get all activations and prediction ŷ
    h₁, h₂, …, h_{L-1}, a₁, a₂, …, a_L, ŷ = forward_propagation(θ_t)

    # 2) BACKWARD PASS — compute the gradient of the loss w.r.t. every parameter
    ∇θ_t = backward_propagation(h₁, …, h_{L-1}, a₁, …, a_L, ŷ)

    # 3) UPDATE — take a small step downhill
    θ_{t+1} ← θ_t − η ∇θ_t
end
```

### The update rule (THE most important line)
$$\boxed{\theta_{t+1} = \theta_t - \eta\, \nabla\theta_t}$$

- $\eta$ (eta) = **learning rate** = the step size. 
  - Too **big** → you overshoot the valley and bounce around (diverge). 
  - Too **small** → you crawl, training takes forever. 
  - Just right → smooth descent to the minimum.
- The **minus sign** is crucial: gradient points uphill, we subtract it to go downhill.

> 💡 **Analogy:** You're blindfolded on a hill and want the lowest point. You feel the slope under your feet (gradient), take a small step downhill (learning rate $\eta$), feel again, step again. Eventually you reach the bottom (minimum loss).

---

# ➕ Slide 23b — Epoch, Iteration & Batch (from class notes) ⭐

These three words describe **how the training data is fed in** during gradient descent. Examiners love a quick numerical on this.

| Term | Meaning | Decided by |
|---|---|---|
| **Epoch** | One **full pass** through the entire dataset | dataset size |
| **Iteration** | One **weight-update step** (one gradient computed + one update) | batch size |
| **Batch** | The **subset of data** used in one iteration | batch size |

### The key formula
$$\boxed{\text{Iterations per epoch} = \frac{\text{dataset size}}{\text{batch size}}} \qquad\Longrightarrow\qquad \text{Total iterations} = \text{Iterations per epoch} \times \text{number of epochs}$$

### ⭐ Worked example (from class notes)
**Given:** 1000 training samples, batch size = 100, 5 epochs. Find total iterations.
$$\text{Iterations per epoch} = \frac{1000}{100} = 10$$
$$\text{Total iterations} = 10 \times 5 = \boxed{50}$$

> 💡 **One-line intuition:** an *epoch* = "I've seen all my data once." An *iteration* = "I updated my weights once." If your batch is smaller than the dataset, you update several times per epoch.

---

# ➕ Slide 23c — The 3 Types of Gradient Descent (from class notes) ⭐⭐

All three use the same downhill rule $w = w - \eta\nabla L(w)$ — they **differ only in how much data they use per update.**

| Type | Data used per update | Update rule | Pros | Cons |
|---|---|---|---|---|
| **Batch GD** | The **entire** dataset | $w = w - \eta\,\nabla L(w)$ | Very accurate/stable gradient | **Slow** for large datasets |
| **Stochastic GD (SGD)** | **One** sample at a time | $w = w - \eta\,\nabla L_i(w)$ | Fast, updates often | **Noisy**, path zig-zags, unstable |
| **Mini-Batch GD** | A **small group** (e.g. 32, 64) | $w = w - \eta\,\frac{1}{m}\sum_{i=1}^{m}\nabla L_i(w)$ | Stable **and** efficient — best of both | must pick batch size $m$ |

- **Batch:** use *all* samples → compute the average gradient → update weights *once*. Smooth but slow.
- **SGD:** sample 1 → update, sample 2 → update, … Very fast but the loss jumps around on its way down ("convergence jump").
- **Mini-Batch:** process the data in small groups (samples 1–32 → update, 33–64 → update, …). Smoother than SGD, faster than Batch.

> ⭐ **Rule of thumb (exam one-liner):** **Simple ML → Batch GD. Big data → SGD. Neural networks → Mini-Batch (usually with Adam).** In real deep learning we mostly use **mini-batch** because it's the most stable *and* fast.

---

# ➕ Slide 23d — Advanced Optimizers: Momentum, RMSprop, Adam (from class notes) ⭐

Plain gradient descent zig-zags and can be slow. These optimizers improve *how* the step is taken.

### 1. Momentum
Normal GD zig-zags a lot. **Momentum** adds "velocity" so each update **remembers the previous direction** — this reduces oscillation and speeds things up (like a ball rolling downhill gaining speed).
$$v_t = \beta\, v_{t-1} + \eta\,\nabla L(w), \qquad w = w - v_t$$
($\beta$ ≈ 0.9 is the momentum coefficient — how much of the past direction to keep.)

### 2. RMSprop
**Adjusts the learning rate separately for each weight.** Some weights need big updates, some need small ones. It keeps a **moving average of squared gradients** and automatically **shrinks the step** when gradients are large, and **grows it** when gradients are small. Good when training is unstable or gradients vary a lot.

### 3. Adam (= Momentum + RMSprop)
**Adam** combines both ideas: the **momentum** (remembering past direction) **+** the **adaptive per-weight learning rate** of RMSprop. It's the **default optimizer for neural networks** today.

> ⭐ **Exam cheat-line:** *Momentum = remembers direction (less zig-zag). RMSprop = per-weight adaptive learning rate. Adam = Momentum + RMSprop (the go-to for NNs).*

---

# 🟦 Slide 24 — Training a Neural Network (Part 2): Forward & Backward in pseudocode

This slide shows the two helper functions used above. (Notation matches CS229 §7.4.)

### `forward_propagation(θ)` — compute predictions
```
for k = 1 to L-1:
    a_k = b_k + W_k · h_{k-1}      # pre-activation (linear)
    h_k = g(a_k)                   # activation (nonlinear, e.g. sigmoid)
a_L = b_L + W_L · h_{L-1}          # output pre-activation
ŷ   = O(a_L)                       # output activation (softmax/sigmoid/linear)
```
This just runs the network start-to-finish (Slides 14–17). **Store all the $a_k$ and $h_k$** — backprop needs them.

### `back_propagation(...)` — compute gradients
```
# 1) Gradient at the OUTPUT (how wrong the final prediction is):
∇_{a_L} L(θ) = −(e(y) − f(x))        # e(y) = true one-hot label, f(x) = prediction

for k = L down to 1:
    # 2) Gradient w.r.t. this layer's weights and bias:
    ∇_{W_k} L = ∇_{a_k} L · (h_{k-1})ᵀ
    ∇_{b_k} L = ∇_{a_k} L

    # 3) Gradient w.r.t. the layer BELOW (the activation h):
    ∇_{h_{k-1}} L = (W_k)ᵀ · ∇_{a_k} L

    # 4) Gradient w.r.t. the layer below's PRE-activation:
    ∇_{a_{k-1}} L = ∇_{h_{k-1}} L ⊙ g'(a_{k-1})     # ⊙ = element-wise multiply
```

### The 4 backprop equations explained in words
1. **Output error:** $\nabla_{a_L}\mathscr{L} = -(e(y) - f(x)) = \hat y - y$. (For sigmoid/softmax + cross-entropy this beautifully simplifies to **prediction − truth**.)
2. **Weight gradient:** the error at a layer times the input that came into it $(h_{k-1})^T$. "Blame each weight in proportion to the input it carried."
3. **Bias gradient:** just the error itself (bias's input is always 1).
4. **Propagate error backward:** push the error to the previous layer through $W_k^T$, then multiply by the local slope $g'(a)$ (chain rule!). The $\odot$ (Hadamard / element-wise product) appears because the activation is applied element-wise.

> 💡 **Why "back"-propagation?** We start the error at the output (where we *know* the answer) and pass it **backwards** layer by layer, computing each layer's share of the blame. It's the chain rule from calculus, applied repeatedly and efficiently.

---

# 🟦 Slide 25 — Backpropagation (Part 1): The Chain Rule

Backprop is **literally just the chain rule from calculus, applied over and over.**

### The chain rule (multivariable version, from the slide)
Given $y = g(u)$ and $u = h(x)$ (so $y$ depends on $x$ *through* $u$):
$$\frac{dy_i}{dx_k} = \sum_{j=1}^{J} \frac{dy_i}{du_j}\,\frac{du_j}{dx_k}, \qquad \forall i, k$$

### What this means in plain English
If changing $x$ changes $u$, and changing $u$ changes $y$, then to find how much $x$ affects $y$, you **multiply the effects along the path** and **sum over all paths** (all the intermediate $u_j$'s).

> 💡 **Analogy:** Dominoes. To find how hard the first domino's push affects the last domino, multiply the "push transfer" at each step along the chain. If there are several chains reaching the end, add them up. That "multiply along the path, add across paths" IS the chain rule, and IS backprop.

> ⭐ **One-line exam definition:** *"Backpropagation is the repeated application of the chain rule to efficiently compute the gradient of the loss with respect to every weight in the network, propagating the error from output to input."*

---

# 🟦 Slide 26 — Backpropagation (Part 2): Case 1 — Logistic Regression

This is the **simplest possible case**: a single output neuron with sigmoid activation and a (binary) cross-entropy / log-loss. It's a warm-up for the full MLP. (This matches CS229 §2.1 and your PYQ Q3(b)'s "sigmoid + cross-entropy".)

### FORWARD pass
$$
\begin{aligned}
a &= \sum_{j=0}^{D} \theta_j x_j &&\text{(linear pre-activation = weighted sum)} \\
y &= \frac{1}{1 + \exp(-a)} &&\text{(sigmoid activation → prediction in } (0,1)) \\
J &= y^{*} \log y + (1 - y^{*})\log(1 - y) &&\text{(log-likelihood; } y^{*} = \text{true label)}
\end{aligned}
$$
*(Note: $J$ here is the log-**likelihood** which we maximize; equivalently we minimize $-J$, the cross-entropy. The slide tracks $J$ as written.)*

### BACKWARD pass (apply chain rule step by step)
**Step 1 — derivative of loss w.r.t. prediction $y$:**
$$\frac{dJ}{dy} = \frac{y^{*}}{y} + \frac{(1 - y^{*})}{y - 1}$$

**Step 2 — derivative of loss w.r.t. pre-activation $a$** (chain through the sigmoid):
$$\frac{dJ}{da} = \frac{dJ}{dy}\cdot\frac{dy}{da}, \qquad \frac{dy}{da} = \frac{\exp(-a)}{(\exp(-a)+1)^2} = \sigma(a)(1-\sigma(a))$$

**Step 3 — derivative w.r.t. each weight $\theta_j$:**
$$\frac{dJ}{d\theta_j} = \frac{dJ}{da}\cdot\frac{da}{d\theta_j}, \qquad \frac{da}{d\theta_j} = x_j$$

**Step 4 — derivative w.r.t. each input $x_j$** (needed to pass error to earlier layers):
$$\frac{dJ}{dx_j} = \frac{dJ}{da}\cdot\frac{da}{dx_j}, \qquad \frac{da}{dx_j} = \theta_j$$

### ⭐ The beautiful simplification (CS229 §2.1, eq. 2.2 — KNOW THIS)
When you multiply Steps 1 and 2 together, *everything cancels* and you get:
$$\frac{\partial J}{\partial \theta_j} = (y^{*} - y)\,x_j$$
i.e. the gradient = **(true − predicted) × input**. This is the famous update rule:
$$\theta_j := \theta_j + \alpha\,(y^{(i)} - h_\theta(x^{(i)}))\,x_j^{(i)}$$
(Identical in form to the LMS/least-squares rule — a recurring theme in CS229!)

---

# 🟦 Slide 27 — Backpropagation (Part 3): The MLP setup as a computation graph

This slide draws an MLP as a **stack of operations (A → B → C → D → E → F)**, top = loss, bottom = input. Reading it bottom-up:

| Box | Operation | Equation |
|---|---|---|
| **(A) Input** | given inputs | $x_i$ for all $i$ |
| **(B) Hidden (linear)** | pre-activation of hidden layer | $a_j = \sum_{i=0}^{M} \alpha_{ji}\, x_i$ for all $j$ |
| **(C) Hidden (sigmoid)** | activation of hidden layer | $z_j = \dfrac{1}{1+\exp(-a_j)}$ for all $j$ |
| **(D) Output (linear)** | pre-activation of output | $b = \sum_{j=0}^{D} \beta_j\, z_j$ |
| **(E) Output (sigmoid)** | final prediction | $y = \dfrac{1}{1+\exp(-b)}$ |
| **(F) Loss** | how wrong we are | $J = \frac{1}{2}(y - y^{*})^2$ |

Symbols: $\alpha_{ji}$ = input→hidden weights, $\beta_j$ = hidden→output weights, $z_j$ = hidden activations.

> 💡 **Why draw it as a graph?** Each box is a simple operation with an easy local derivative. Backprop = start at the top (F), and walk **down** the graph multiplying local derivatives (chain rule). The graph makes it impossible to lose track of the chain.

---

# 🟦 Slide 28 — Backpropagation (Part 4): Case 2 — Full MLP derivation

This is the **complete forward + backward derivation for a 1-hidden-layer MLP**. ⭐⭐⭐ **THIS IS YOUR PYQ Q3(b).** Learn it cold.

### FORWARD pass (bottom to top)
$$
\begin{aligned}
a_j &= \sum_{i=0}^{M} \alpha_{ji}\, x_i &&\text{(hidden pre-activation)} \\
z_j &= \frac{1}{1+\exp(-a_j)} &&\text{(hidden activation, sigmoid)} \\
b &= \sum_{j=0}^{D} \beta_j\, z_j &&\text{(output pre-activation)} \\
y &= \frac{1}{1+\exp(-b)} &&\text{(output prediction, sigmoid)} \\
J &= y^{*}\log y + (1-y^{*})\log(1-y) &&\text{(cross-entropy loss)}
\end{aligned}
$$

### BACKWARD pass (top to bottom — apply chain rule at each step)

**1. Loss → prediction $y$:**
$$\frac{dJ}{dy} = \frac{y^{*}}{y} + \frac{(1-y^{*})}{y-1}$$

**2. → output pre-activation $b$** (through output sigmoid):
$$\frac{dJ}{db} = \frac{dJ}{dy}\cdot\frac{dy}{db}, \qquad \frac{dy}{db} = \frac{\exp(-b)}{(\exp(-b)+1)^2}$$
*(This product simplifies to $\dfrac{dJ}{db} = y - y^{*}$. Memorize this clean result!)*

**3. → output weights $\beta_j$:**
$$\frac{dJ}{d\beta_j} = \frac{dJ}{db}\cdot\frac{db}{d\beta_j}, \qquad \frac{db}{d\beta_j} = z_j$$
So $\dfrac{dJ}{d\beta_j} = (y - y^{*})\,z_j$.

**4. → hidden activations $z_j$** (to push error backward):
$$\frac{dJ}{dz_j} = \frac{dJ}{db}\cdot\frac{db}{dz_j}, \qquad \frac{db}{dz_j} = \beta_j$$

**5. → hidden pre-activation $a_j$** (through hidden sigmoid):
$$\frac{dJ}{da_j} = \frac{dJ}{dz_j}\cdot\frac{dz_j}{da_j}, \qquad \frac{dz_j}{da_j} = \frac{\exp(-a_j)}{(\exp(-a_j)+1)^2} = z_j(1-z_j)$$

**6. → input weights $\alpha_{ji}$** (what we ultimately want):
$$\frac{dJ}{d\alpha_{ji}} = \frac{dJ}{da_j}\cdot\frac{da_j}{d\alpha_{ji}}, \qquad \frac{da_j}{d\alpha_{ji}} = x_i$$

**7. → inputs $x_i$** (only needed if there were more layers below):
$$\frac{dJ}{dx_i} = \frac{dJ}{da_j}\cdot\frac{da_j}{dx_i}, \qquad \frac{da_j}{dx_i} = \sum_{j=0}^{D}\alpha_{ji}$$

### Once you have the gradients → update everything (gradient descent)
$$\beta_j := \beta_j - \eta\,\frac{dJ}{d\beta_j}, \qquad \alpha_{ji} := \alpha_{ji} - \eta\,\frac{dJ}{d\alpha_{ji}}$$

> 💡 **The pattern to remember:** every gradient = (error arriving from above) × (local derivative) × (input from below). Output→hidden→input, repeating the chain rule. That's all of backprop.

---

# 🟦 Slide 29 — Sources

Reference material (good to cite if asked):
- Tom Mitchell, *Machine Learning*, Ch. 4 (McGraw-Hill)
- Christopher Bishop, *Pattern Recognition & Machine Learning*, Ch. 5 (Springer, 2006)
- Dr. Mitesh Khapra's Deep Learning course (NPTEL)
- CMU 10-601 course notes
- "Machine Learning with Python", IBM

# 🟦 Slide 30 — Thank You! 🎓

---

---

# 🧭 BACKPROP — THE MENTAL MODEL (read this BEFORE the derivation)

> **The thing nobody tells you:** backprop is NOT a formula to memorize. It is a **mechanical recipe** you replay every time. Learn the *recipe*, and any network (LR, MLP, deeper) just becomes "the same recipe, more steps."

## What is actually being "derived"?
You want **one number per weight**: "if I nudge this weight up a tiny bit, does the loss go up or down, and by how much?" That number is $\dfrac{\partial J}{\partial w}$. Backprop is just an *efficient bookkeeping trick* to get that number for **every** weight without redoing work.

## The ONLY rule you follow (the 3-part product)
Walk **backwards** from the loss. At every weight, the gradient is **always** this same shape:

$$\frac{\partial J}{\partial w} = \underbrace{(\text{error coming from above})}_{\text{call it } \delta} \times \underbrace{(\text{local slope of this neuron's activation})}_{g'(a)} \times \underbrace{(\text{the input feeding this weight})}_{\text{from below}}$$

That's it. Three things, multiplied. Every layer. Forever.

## The fixed procedure (do these 5 steps, in order, every time)
1. **Write the forward pass** as a chain of tiny steps: `weight·input → sum (a) → activate (z) → ... → loss (J)`. Store every intermediate value.
2. **Start at the top.** Compute $\dfrac{\partial J}{\partial(\text{prediction})}$ — the derivative of the loss w.r.t. the network's output.
3. **Step down ONE box at a time.** Each time you cross a box, multiply by that box's *local derivative* (the slope of just that one operation). This running product is your **error signal $\delta$**.
   - Cross a **sigmoid** → multiply by $z(1-z)$.
   - Cross a **linear sum** → multiply by the relevant weight or input.
4. **Whenever you reach a weight**, finish the product with the **input that fed it** → that's the gradient for that weight. ✅
5. **Update:** $w \leftarrow w - \eta\,\dfrac{\partial J}{\partial w}$.

> 🔑 **Key insight that makes it cheap:** the error signal $\delta$ you computed for a layer is **reused** to get gradients for *every* weight in that layer, AND it's *passed down* to compute the next layer's $\delta$. You never recompute the top of the chain. That reuse IS "backpropagation."

## What's DIFFERENT between LR and MLP? (this is your real question)
**Nothing about the rule changes.** The MLP just has **more boxes**, so you apply the *same* chain-rule step a few more times.

| | **Logistic Regression** | **MLP (1 hidden layer)** |
|---|---|---|
| Boxes in the chain | `x → a → y → J` (3 hops) | `x → a → z → b → y → J` (5 hops) |
| Weights to learn | one set: $\theta_j$ | two sets: $\alpha_{ji}$ (in→hidden), $\beta_j$ (hidden→out) |
| Error signal $\delta$ | computed **once** at the output: $\delta = y-y^{*}$ | computed at output ($\delta^{out}=y-y^{*}$), then **propagated back** to the hidden layer: $\delta^{hid}_j = \delta^{out}\beta_j \cdot z_j(1-z_j)$ |
| # of times you cross a sigmoid going back | once | **twice** (output sigmoid, then hidden sigmoid) |
| Final gradient | $(y-y^{*})\,x_j$ | $\beta$: $(y-y^{*})z_j$ &nbsp;•&nbsp; $\alpha$: $\delta^{hid}_j\,x_i$ |

**The one new move in the MLP** is Step 4→5 of the backward pass: you take the output error $\delta^{out}$, **spread it back across the hidden units through the weights $\beta_j$**, then **multiply by the hidden sigmoid's slope $z_j(1-z_j)$** to get the hidden error $\delta^{hid}_j$. LR never does this because LR has no hidden layer to send the error back to.

> 🧠 **One-sentence summary:** *LR = run the recipe to one weight layer. MLP = run the exact same recipe, but after the output layer you bounce the error back through $\beta$ and one more sigmoid before hitting the second weight layer.*

---

# 🎯 EXAM-READY MASTER DERIVATION (for PYQ Q3b)

> **Question:** *"Consider an MLP with $n$ input neurons, one hidden layer, and one output layer. Both hidden and output layers use linear pre-activation followed by a sigmoid activation. Derive the step-by-step equations for forward propagation and backward propagation, assuming the cross-entropy error function as the loss."*

Here is a clean, full-marks answer you can reproduce.

## Notation
- Inputs: $x_0=1, x_1, \dots, x_n$ ($x_0$ is the bias term).
- Input→hidden weights: $\alpha_{ji}$. Hidden units: $j = 1\dots D$.
- Hidden→output weights: $\beta_j$.
- $y^{*}$ = true label (0 or 1), $y$ = predicted output.

## STEP 1 — Forward Propagation
$$
\begin{aligned}
&\text{Hidden pre-activation:} & a_j &= \sum_{i=0}^{n} \alpha_{ji} x_i \\
&\text{Hidden activation (sigmoid):} & z_j &= \sigma(a_j) = \frac{1}{1+e^{-a_j}} \\
&\text{Output pre-activation:} & b &= \sum_{j=0}^{D} \beta_j z_j \\
&\text{Output activation (sigmoid):} & y &= \sigma(b) = \frac{1}{1+e^{-b}}
\end{aligned}
$$

## STEP 2 — Loss (Cross-Entropy)
$$J = -\big[\, y^{*} \log y + (1-y^{*})\log(1-y) \,\big]$$

## STEP 3 — Backward Propagation
**Key shortcut (derive once, then reuse):** for sigmoid output + cross-entropy loss,
$$\boxed{\frac{\partial J}{\partial b} = y - y^{*}}$$
*(Proof: $\frac{\partial J}{\partial y} = \frac{y - y^{*}}{y(1-y)}$ and $\frac{\partial y}{\partial b} = y(1-y)$; multiply → $y - y^{*}$.)*

Now apply the chain rule outward-to-inward:

**Gradient for output weights $\beta_j$:**
$$\frac{\partial J}{\partial \beta_j} = \frac{\partial J}{\partial b}\cdot\frac{\partial b}{\partial \beta_j} = (y - y^{*})\, z_j$$

**Propagate error to hidden layer (w.r.t. $a_j$):**
$$\frac{\partial J}{\partial a_j} = \underbrace{\frac{\partial J}{\partial b}}_{y-y^{*}}\cdot\underbrace{\frac{\partial b}{\partial z_j}}_{\beta_j}\cdot\underbrace{\frac{\partial z_j}{\partial a_j}}_{z_j(1-z_j)} = (y - y^{*})\,\beta_j\, z_j(1-z_j)$$

**Gradient for input weights $\alpha_{ji}$:**
$$\frac{\partial J}{\partial \alpha_{ji}} = \frac{\partial J}{\partial a_j}\cdot\frac{\partial a_j}{\partial \alpha_{ji}} = (y - y^{*})\,\beta_j\, z_j(1-z_j)\, x_i$$

## STEP 4 — Update Rule (Gradient Descent)
$$\beta_j \leftarrow \beta_j - \eta\,(y-y^{*})z_j, \qquad
\alpha_{ji} \leftarrow \alpha_{ji} - \eta\,(y-y^{*})\beta_j z_j(1-z_j)x_i$$

✅ That's the complete derivation. Notice the **recurring building block** $z_j(1-z_j)$ = the sigmoid derivative, and the error term $(y-y^{*})$ flowing backward.

---

# 📝 QUICK REVISION — One-Liners & Formula Sheet

### Concept one-liners
- **MP Neuron:** sums Boolean inputs, fires if sum ≥ threshold $\theta$. No weights, no learning.
- **Perceptron:** adds **weights** + a **learning rule**; still draws only one line (linearly separable only).
- **Bias trick:** replace threshold by an always-on input $x_0=1$ with weight $w_0=-\theta$.
- **Sigmoid neuron:** replaces the step with a smooth S-curve so we can take derivatives → train.
- **MLP:** stack neurons in layers → can represent ANY Boolean function ($2^n$ hidden units) and any continuous function (universal approximation).
- **Why nonlinearity:** without it, stacked layers collapse to one linear function.
- **Gradient descent:** walk downhill on the loss: $\theta \leftarrow \theta - \eta\nabla\theta$.
- **Backpropagation:** repeated chain rule, pushing error from output back to input.

### Must-know formulas
| Thing | Formula |
|---|---|
| Neuron pre-activation | $a_i = b_i + W_i h_{i-1}$ |
| Neuron activation | $h_i = g(a_i)$ |
| Sigmoid | $\sigma(z) = \dfrac{1}{1+e^{-z}}$ |
| **Sigmoid derivative** | $\sigma'(z) = \sigma(z)(1-\sigma(z))$ |
| TanH derivative | $1 - \tanh^2(z)$ |
| ReLU | $\max(0, z)$; derivative 1 if $z>0$ else 0 |
| Cross-entropy loss | $J = -[y^{*}\log y + (1-y^{*})\log(1-y)]$ |
| MSE loss | $J = \frac{1}{2}(y-y^{*})^2$ |
| **Sigmoid+CE output gradient** | $\dfrac{\partial J}{\partial b} = y - y^{*}$ |
| Gradient descent update | $\theta_{t+1} = \theta_t - \eta\nabla\theta_t$ |
| Perceptron update | $w \leftarrow w + x$ (pos. wrong), $w \leftarrow w - x$ (neg. wrong) |
| Bipolar sigmoid | $\dfrac{2}{1+e^{-\lambda x}} - 1$ (range −1..+1) |
| **Iterations per epoch** | dataset size ÷ batch size |
| Total iterations | (iter per epoch) × epochs |
| Momentum | $v_t = \beta v_{t-1} + \eta\nabla L$; $\;w = w - v_t$ |

### Decision-boundary table (super common question)
| Hidden layers | Capability |
|---|---|
| 0 | Linear boundary (one line) |
| 1 | One convex region |
| 2 | Any combination of convex regions (arbitrary shapes) |

### Likely exam questions (based on your PYQ + slides)
1. **Derive forward + backprop for an MLP with sigmoid + cross-entropy.** → Master Derivation above. ⭐
2. **Compute the output of a neuron** given weights & inputs (Slide 10). ⭐
3. **Why is the sigmoid preferred over the step function?** → smooth, continuous, **differentiable** (Slide 13).
4. **Why do we need nonlinear activations?** → else network collapses to linear (Slide 17).
5. **What can 0/1/2 hidden layers represent?** → Slides 19–21 table.
6. **Build AND/OR with an MP neuron** (choose threshold) → Slide 5.
7. **What is the bias and why use the bias trick?** → Slide 8.
8. **State & explain the perceptron learning rule** → Slide 9.
9. **Compute total iterations** given dataset size, batch size, epochs → Slide 23b. ⭐
10. **Batch vs SGD vs Mini-Batch GD** — differences/pros/cons → Slide 23c.
11. **Momentum / RMSprop / Adam** — what each adds → Slide 23d.
12. **Binary vs bipolar sigmoid** + steepness parameter λ → Slide 22.
9. **Prove the sigmoid derivative** $\sigma'=\sigma(1-\sigma)$ → Slide 13.

---

*Good luck — you've got this! 🚀 Review the Master Derivation and Slide 10 example until you can do them without looking.*

---
---

# 🧮 SOLVED TUTORIAL QUESTIONS (ANN) — cross-verified ✅

## ⭐⭐ Tutorial 4, Q3 — Linear-activation network collapses to linear regression

> This is a favourite conceptual+derivation question and directly tests Slide 17 ("why not the identity activation"). 

**Setup:** A neural network with **linear activation**: each unit's output = a constant $C$ times the weighted sum of its inputs. Inputs $x_1,x_2,x_3,x_4$; 4 hidden units with weights $w_1\dots w_8$; output unit with weights $w_9\dots w_{12}$; final output $Y$.

```
x1 ─w1─┐
x2 ─w2─┤ hidden1 ─w9 ─┐
x1 ─w3─┐                │
x2 ─w4─┤ hidden2 ─w10─┤
x3 ─w5─┐                ├─► Y
x4 ─w6─┤ hidden3 ─w11─┤
x3 ─w7─┐                │
x4 ─w8─┤ hidden4 ─w12─┘
```

### (i) Represent the whole network as a SINGLE unit
Because every activation is just "multiply by C" (linear), the whole thing collapses into one linear unit. Working it out, the **single equivalent unit** has activation $C^2$ and combined weights:
- $x_1$ coefficient: $(w_9 w_1 + w_{10}w_2)$
- $x_2$ coefficient: $(w_3 w_9 + w_4 w_{10})$
- $x_3$ coefficient: $(w_5 w_{11} + w_6 w_{12})$
- $x_4$ coefficient: $(w_7 w_{11} + w_8 w_{12})$

### (ii) Can it be represented by linear regression? **YES.**
Since linear-activation layers compose into one linear function, $Y$ is a linear function of the inputs:
$$\boxed{Y = C^2(w_9 w_1 + w_{10}w_2)x_1 + C^2(w_3 w_9 + w_4 w_{10})x_2 + C^2(w_5 w_{11}+w_6 w_{12})x_3 + C^2(w_7 w_{11}+w_8 w_{12})x_4}$$

### ⭐ The key lesson (state this in any answer)
> When all activations are **linear**, stacking layers gives **no extra power** — the multi-layer network reduces to a single linear unit, i.e. **plain linear regression**. This is exactly why real neural networks need **non-linear** activations (sigmoid, ReLU, tanh): without them, depth is pointless. *(This is the same point as Slide 17's "$\tilde W = W^{[2]}W^{[1]}$ collapse.")*
