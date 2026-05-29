# 📍 K-Nearest Neighbour & Instance-Based Learning — Complete Slide-by-Slide Study Guide

> **Course:** Machine Learning (CS F464) — BITS Pilani Dubai
> **PPT:** ML_Nearest Neighbour Classifier.pdf (21 slides)
> **Reference for gaps/formulas:** CS229 Stanford Notes + standard ML references (Bishop Ch. 8)
> **Goal:** Explain *every* slide, *every* equation, *why* it works — plain-English (15-year-old level), with fully solved numerical examples and exam tips.

---

## 📋 How to use this guide

I go **slide by slide** (the slide number is in the heading like `🟦 Slide 5`). For each slide I give:
- **What the slide says** (plain English)
- **Equations** explained term-by-term
- **Why it works / intuition** (with analogies)
- **Fully solved numerical examples**
- ⭐ **Exam tips**

> 🎯 **Highest-yield for exams:** This topic is *very* numerical and easy to score on. The two killer worked examples are **Slide 13 (the Tomato KNN problem)** and **Slides 14–16 (the Iris/Sepal KNN problem)**. I've solved both completely. Also memorize the **3 distance formulas (Slide 10)**, the **4-step KNN algorithm (Slide 8)**, and the **advantages/disadvantages + "lazy learner" idea (Slide 12)**.

---

# PART 0 — The Big Picture (read this first)

Almost every classifier you've studied so far (Naïve Bayes, Decision Trees, Neural Nets) does this: **study all the training data, build a model (equations/tree/weights), throw away the data, then use the model to predict.** These are called **eager learners** — they do the hard work *up front* during training.

**K-Nearest Neighbour (KNN) is the opposite.** It does **almost nothing** during training — it just *stores* all the examples. When a new mystery point arrives, it looks at the *nearest stored examples* and copies their answer. This is a **lazy learner** / **instance-based learner**.

The entire idea is the **"duck test"** (it appears on Slide 5):
> *"If it walks like a duck and quacks like a duck, then it's probably a duck."*

In other words: **a new thing probably belongs to the same class as the things it most resembles.** That's all KNN is.

```
Eager learner  (Decision Tree, NN):  Train hard → build model → predict fast
Lazy learner   (KNN):                Train = store data → predict slow (search neighbours)
```

---

# 🟦 Slide 1 — Title
Just the title: *Machine Learning CS F464, Dr. Pranav M. Pawar*. Nothing to learn.

---

# 🟦 Slide 2 — Contents (roadmap)
The lecture covers:
1. **Instance-based Classifier** (the general idea of "store examples, compare new ones to them")
2. **K-Nearest Neighbour (KNN)** (the main algorithm)
3. **Case-Based Reasoning (CBR)** (a more advanced cousin of KNN that reuses whole past "cases")

---

# 🟦 Slide 3 — Instance-Based Classifier (1)

### What it is
An **instance-based classifier** literally keeps a table of all the training examples ("Set of Stored Cases"). Each row has attributes (Atr1 … AtrN) and a known **Class** (A, B, C…).

### How it predicts
- **Store** all the training records.
- When an **Unseen Case** (a new row with attributes but no class) arrives, **compare it to the stored cases** and use them to predict its class label.

The diagram shows red arrows from the unseen case pointing back to several stored cases — meaning "to classify this new point, look back at the stored examples it resembles."

> 💡 **Analogy:** Instead of learning general rules, an instance-based classifier is like a student who never studies theory but keeps every past exam paper. When a new question comes, they flip through old papers, find the most similar question, and copy that answer.

---

# 🟦 Slide 4 — Instance-Based Classifier (2): Two Examples

There are two classic instance-based methods:

### 1. Rote-learner
- **Memorizes the ENTIRE training data.**
- Will only classify a new record **if its attributes match a training example EXACTLY.**
- ❌ Problem: if the new point is even slightly different from everything stored, it can't classify it at all. Too rigid.

### 2. Nearest Neighbour
- Uses the **k "closest" points (nearest neighbours)** to classify.
- ✅ Much more flexible: it doesn't need an *exact* match, just *close* matches. This is what we focus on.

> 💡 **The fix Nearest-Neighbour makes:** Rote-learning needs an *exact* twin. Nearest-Neighbour is happy with "close enough" relatives. That small change makes it actually useful.

---

# 🟦 Slide 5 — K-Nearest Neighbour Classifier (1): The Core Idea ⭐

### Basic idea — the duck test
> *"If it walks like a duck, quacks like a duck, then it's probably a duck."*
A new point is classified by what its closest neighbours are.

### KNN requires THREE things (memorize this list — common exam question!)
1. **The set of stored records** (the training data).
2. **A distance metric** to measure how far apart two records are (e.g. Euclidean distance — Slide 10).
3. **The value of $k$** = how many nearest neighbours to look at.

### To classify an unknown record (the procedure)
1. **Compute the distance** from the unknown record to *every* training record.
2. **Identify the $k$ nearest** neighbours (the $k$ records with the smallest distances).
3. **Take a majority vote** of those $k$ neighbours' class labels → that's the prediction.

The picture shows an unknown red dot; a dashed circle is drawn around it, capturing the nearest "+" and "−" points. Whichever symbol is the majority inside the circle wins.

> 💡 **Intuition:** Draw a circle around your mystery point that's just big enough to capture its $k$ closest friends. Then let those friends *vote*. If 2 out of 3 nearest neighbours are "+", the mystery point is labelled "+". Democracy among neighbours!

---

# 🟦 Slide 6 — KNN (2): What "k-nearest" means visually

> The $k$ nearest neighbours of a record $x$ are the data points that have the **$k$ smallest distances** to $x$.

The slide shows the **same** mystery point $x$ with three different circle sizes:
- **(a) 1-nearest neighbour ($k=1$):** smallest circle, captures only the single closest point. Decision = copy that one point's label.
- **(b) 2-nearest neighbour ($k=2$):** bigger circle, captures the 2 closest points.
- **(c) 3-nearest neighbour ($k=3$):** biggest circle, captures the 3 closest points.

> 💡 **Key takeaway:** bigger $k$ = bigger circle = more neighbours voting. The choice of $k$ changes the answer (see Slide 11 for how to choose it well).

---

# 🟦 Slide 7 — KNN (2 again): "Similarity" framing + a real dataset

### The similarity view
- KNN classifies cases **based on their similarity to other cases.**
- Cases that are near each other are called **neighbours.**
- Core assumption: **similar cases (near each other) tend to have the same class label.**

### The customer example (telecom "custcat" = customer category)
A table of customers with features (region, age, marital, address, income, education, employ, …) and a known service category **custcat** (1=Basic, 2=E-Service, 3=Plus, 4=Total). Customer #8 has an unknown category ("?").

The slide shows that the answer **depends on $k$**:
- **1-NN → predicts "4: Total Service"** (its single closest neighbour is a Total-Service customer)
- **5-NN → predicts "3: Plus Service"** (among the 5 closest, Plus-Service is the majority)

> ⭐ **Important exam point:** **Different values of $k$ can give different answers for the same point!** With $k=1$ you trust the single closest neighbour; with $k=5$ you trust the majority of 5. This is exactly why choosing $k$ matters.

---

# 🟦 Slide 8 — The KNN Algorithm (4 steps) ⭐

> **Memorize these 4 steps — a guaranteed exam question ("Write/explain the KNN algorithm").**

1. **Pick a value of $k$.**
2. **Calculate the distance** of the unknown case to **all** training cases.
3. **Select the $k$ nearest** observations (smallest distances).
4. **Predict** the unknown point's class using the **most popular (majority) class** among those $k$ neighbours.

> 💡 That's the whole algorithm. Notice there is **no "training" step** — no equations are fitted, nothing is learned in advance. All the work happens at prediction time. That's why KNN is "lazy."

---

# 🟦 Slide 9 — Calculating Distance / Similarity (with examples) ⭐

The "distance metric" measures how *different* two records are. Small distance = very similar.

### The general (Euclidean) distance formula
$$\text{Dis}(x_1, x_2) = \sqrt{\sum_{i=0}^{n}(x_{1i} - x_{2i})^2}$$
In words: for each attribute, take the difference, square it, add them all up, then take the square root. (It's the Pythagorean theorem generalized to many dimensions.)

### Example A — 1 dimension (just Age)
Customer 1: Age = 34. Customer 2: Age = 30.
$$\text{Dis} = \sqrt{(34-30)^2} = \sqrt{16} = \mathbf{4}$$

### Example B — multi-dimensional (Age, Income, Education)
Customer 1: (Age=34, Income=190, Education=3). Customer 2: (Age=30, Income=200, Education=8).
$$\text{Dis} = \sqrt{(34-30)^2 + (190-200)^2 + (3-8)^2} = \sqrt{16 + 100 + 25} = \sqrt{141} = \mathbf{11.87}$$

> ⭐ **Exam warning (scaling!):** Notice that "Income" (difference of 10) dominated the distance because its numbers are big, while "Age" and "Education" barely mattered. This is a real KNN problem — features with large ranges hijack the distance. **Fix: normalize/scale all features to a similar range before computing distances** (mentioned again as a disadvantage on Slide 12).

---

# 🟦 Slide 10 — Common Distance Measures (3 formulas) ⭐⭐

> Memorize all three. The exam often asks "name and write distance measures" or specifies which one to use.

### 1. Manhattan Distance (a.k.a. City-Block / L1)
$$d(x, y) = \sum_{i=1}^{n}|x_i - y_i|$$
Add up the **absolute** differences. (No squaring, no square root.)
- *Name origin:* like walking between two points in a grid-city (Manhattan) — you can only go along streets (horizontal/vertical), not diagonally.

### 2. Euclidean Distance (a.k.a. L2) — the most common
$$d(x, y) = \sqrt{\sum_{i=1}^{n}(x_i - y_i)^2}$$
The straight-line ("as the crow flies") distance. **This is the default for KNN** and the one used in both worked examples.

### 3. Minkowski Distance (the general form)
$$d(x, y) = \left(\sum_{i=1}^{n}|x_i - y_i|^c\right)^{1/c}$$
A general formula with a parameter $c$ that includes the other two as special cases:
- $c = 1$ → **Manhattan** distance.
- $c = 2$ → **Euclidean** distance.

> 💡 **How to remember:** Manhattan = "sum of absolute differences" (taxi grid). Euclidean = "square, sum, square-root" (straight line). Minkowski = the boss formula; set $c=1$ for Manhattan, $c=2$ for Euclidean. *(The PPT writes "Makowski" — it's a typo for **Minkowski**.)*

---

# 🟦 Slide 11 — Choosing the Value of K ⭐

The choice of $k$ is the single most important decision in KNN.

### The trade-off
- **If $k$ is too SMALL** (e.g. $k=1$): the model is **sensitive to noise**. A single weird/mislabelled point near your query can give the wrong answer. (Overfitting — the boundary is jagged.)
- **If $k$ is too LARGE** (e.g. $k=20$): the neighbourhood gets so big it **includes points from other classes**, washing out the local pattern. (Underfitting — the boundary is too smooth, may just predict the most common class.)

### The slide's example
- $K = 1$ → predicts "class 1"
- $K = 20$ → uncertain ("?") because the huge neighbourhood pulls in everything.

### How to pick $k$ in practice
Look at the **accuracy vs k** graph (shown in the slide): accuracy is low for very small $k$, rises to a **peak** (here around **$k=4$**), then falls for very large $k$. **Pick the $k$ at the peak** — usually found by trying several values (cross-validation).

> 💡 **Two practical tips:**
> 1. **Use an odd $k$** for 2-class problems → avoids tie votes (e.g. 2 vs 2).
> 2. There's no magic formula; you try several $k$ values and pick the one with the best validation accuracy. The "Goldilocks" $k$ is not too small, not too big.

---

# 🟦 Slide 12 — Advantages & Disadvantages + "Lazy Learner" ⭐⭐

> A classic exam question: "List advantages and disadvantages of KNN" and "Why is KNN called a lazy learner?"

### Advantages
- **No training period** — the data itself *is* the model. (You just store it.)
- **Easy to implement.**
- **New data can be added any time** (just drop it into the stored set — no retraining needed).
- **Works with any number of classes** (not limited to binary).

### Disadvantages
- **Doesn't work well with large datasets** — must compute distance to *every* stored point for each prediction → slow.
- **Doesn't work well with high dimensionality** — distances become less meaningful when there are many features (the "curse of dimensionality").
- **Sensitive to noisy and missing data.**
- **Attributes may need scaling** — otherwise one large-range feature (like Income) dominates the distance (recall Slide 9!).

### ⭐ Why KNN is a "Lazy Learner"
- It **does NOT build a model explicitly.** It just memorizes the data and waits.
- Contrast with **eager learners** (Decision Trees, rule-based systems, neural nets) that do the work up front and build an explicit model.
- Because it postpones everything, **classifying unknown records is relatively expensive** (all the work happens at prediction time).

| | Lazy Learner (KNN) | Eager Learner (Decision Tree, NN) |
|---|---|---|
| Training | Cheap (just store data) | Expensive (build model) |
| Prediction | Expensive (search all data) | Cheap (use model) |
| Builds explicit model? | **No** | **Yes** |

> 💡 **One-liner for the exam:** *"KNN is lazy because it delays all computation until a query arrives — it stores the training data instead of building a model, so training is instant but prediction is slow."*

---

# 🟦 Slide 13 — SOLVED EXAMPLE 1: Tomato (Fruit/Veg) ⭐⭐⭐

> **THE most likely exam question.** Learn this completely — it's a clean, simple 1-NN numerical.

### Problem
Apply KNN to predict the food type of a **Tomato** with features **(Sweet = 6, Crunch = 4)**, using Euclidean distance.

### Training data
| Ingredient | Sweet | Crunch | Food Type |
|---|---|---|---|
| Grape | 8 | 5 | FRUIT |
| Green bean | 3 | 7 | Vegetable |
| Nuts | 3 | 6 | Protein |
| Orange | 7 | 3 | FRUIT |

### Step 1 — Compute Euclidean distance from Tomato (6, 4) to each row
Using $d = \sqrt{(\text{Sweet}_1 - \text{Sweet}_2)^2 + (\text{Crunch}_1 - \text{Crunch}_2)^2}$:

$$D(\text{Tomato, Grape}) = \sqrt{(6-8)^2 + (4-5)^2} = \sqrt{4+1} = \sqrt{5} = \mathbf{2.2}$$
$$D(\text{Tomato, Green bean}) = \sqrt{(6-3)^2 + (4-7)^2} = \sqrt{9+9} = \sqrt{18} = \mathbf{4.2}$$
$$D(\text{Tomato, Nuts}) = \sqrt{(6-3)^2 + (4-6)^2} = \sqrt{9+4} = \sqrt{13} = \mathbf{3.6}$$
$$D(\text{Tomato, Orange}) = \sqrt{(6-7)^2 + (4-3)^2} = \sqrt{1+1} = \sqrt{2} = \mathbf{1.4}$$

### Step 2 — Find the nearest neighbour ($k=1$)
| Neighbour | Distance |
|---|---|
| Grape | 2.2 |
| Green bean | 4.2 |
| Nuts | 3.6 |
| **Orange** | **1.4 ← smallest** |

The smallest distance is to **Orange (1.4)**.

### ⭐ Step 3 — Decision
Orange's food type is **FRUIT**. Since Tomato's nearest neighbour is Orange:
**→ Tomato is classified as FRUIT.** ✅

> 💡 **Exam technique:** (1) Write the distance formula. (2) Compute the distance to every training row (show your working — square the differences, add, square-root). (3) Pick the smallest (for $k=1$) or take a majority vote of the $k$ smallest. (4) Copy that class. The arithmetic is easy marks — just be careful and tidy.

---

# 🟦 Slides 14–16 — SOLVED EXAMPLE 2: Iris (Sepal) classification ⭐⭐⭐

> A bigger 3-step example. Same idea as the Tomato one, just more rows. Shows the full "compute → rank → vote" workflow.

### Problem
Classify a new flower with **(Sepal Length = 5.2, Sepal Width = 3.1)** into a Species (Setosa / Virginica / Versicolor).

### Training data (15 flowers)
| Sepal Length | Sepal Width | Species |
|---|---|---|
| 5.3 | 3.7 | Setosa |
| 5.1 | 3.8 | Setosa |
| 7.2 | 3.0 | Virginica |
| 5.4 | 3.4 | Setosa |
| 5.1 | 3.3 | Setosa |
| 5.4 | 3.9 | Setosa |
| 7.4 | 2.8 | Virginica |
| 6.1 | 2.8 | Versicolor |
| 7.3 | 2.9 | Virginica |
| 6.0 | 2.7 | Versicolor |
| 5.8 | 2.8 | Virginica |
| 6.3 | 2.3 | Versicolor |
| 5.1 | 2.5 | Versicolor |
| 6.3 | 2.5 | Versicolor |
| 5.5 | 2.4 | Versicolor |

### 🟦 Slide 14 — Step 1: Find Distance
Distance formula (Euclidean) for a flower $(x, y)$ from the query $(a, b) = (5.2, 3.1)$:
$$\text{Distance} = \sqrt{(x - a)^2 + (y - b)^2}$$
Example (first row, (5.3, 3.7)):
$$\sqrt{(5.2 - 5.3)^2 + (3.1 - 3.7)^2} = \sqrt{0.01 + 0.36} = \sqrt{0.37} = \mathbf{0.608}$$

### 🟦 Slide 15 — Step 2: Compute all distances, then RANK them
Compute the distance for every row, then **rank** them (1 = closest):

| Sepal L | Sepal W | Species | Distance | **Rank** |
|---|---|---|---|---|
| 5.3 | 3.7 | Setosa | 0.608 | 3 |
| 5.1 | 3.8 | Setosa | 0.707 | 6 |
| 7.2 | 3.0 | Virginica | 2.002 | 13 |
| 5.4 | 3.4 | **Setosa** | 0.36 | **2** |
| 5.1 | 3.3 | **Setosa** | 0.22 | **1 ← closest** |
| 5.4 | 3.9 | Setosa | 0.82 | 8 |
| 7.4 | 2.8 | Virginica | 2.22 | 15 |
| 6.1 | 2.8 | Versicolor | 0.94 | 10 |
| 7.3 | 2.9 | Virginica | 2.1 | 14 |
| 6.0 | 2.7 | Versicolor | 0.89 | 9 |
| 5.8 | 2.8 | Virginica | 0.67 | 5 |
| 6.3 | 2.3 | Versicolor | 1.36 | 12 |
| 5.1 | 2.5 | **Versicolor** | 0.60 | **4** |
| 6.3 | 2.5 | Versicolor | 1.25 | 11 |
| 5.5 | 2.4 | Versicolor | 0.75 | 7 |

### 🟦 Slide 16 — Step 3: Find the Nearest Neighbours and vote

Look at the top-ranked (smallest-distance) neighbours:
- **Rank 1:** (5.1, 3.3) → Setosa (dist 0.22)
- **Rank 2:** (5.4, 3.4) → Setosa (dist 0.36)
- **Rank 3:** (5.3, 3.7) → Setosa (dist 0.608)
- **Rank 4:** (5.1, 2.5) → Versicolor (dist 0.60)
- **Rank 5:** (5.8, 2.8) → Virginica (dist 0.67)

### ⭐ The results for different $k$
- **If $k = 1$:** the single closest is Setosa → **Setosa** ✅
- **If $k = 2$:** the 2 closest are Setosa, Setosa → **Setosa** ✅
- **If $k = 5$:** the 5 closest are Setosa, Setosa, Setosa, Versicolor, Virginica → vote = **3 Setosa, 1 Versicolor, 1 Virginica** → majority **Setosa** ✅

**→ For $k = 1, 2,$ and $5$, the answer is Setosa.**

> 💡 **The 3-step recipe (great for any KNN exam question):** **Step 1** compute the distance to every training point. **Step 2** rank them from smallest to largest. **Step 3** take the top $k$ and majority-vote their classes. Here Setosa dominates the close neighbours, so it wins for every reasonable $k$.

---

# 🟦 Slide 17 — Case-Based Reasoning (CBR) (1)

### What it is
**Case-Based Reasoning (CBR)** solves a new problem by recalling **specific past experiences (cases)** rather than using general rules/knowledge.

### How it works (problem-solving by analogy)
1. A new problem comes in.
2. Recognize its **similarity** to a specific *known* problem (a stored "case").
3. **Transfer the solution** of that known problem to the new one (adapting if needed).

CBR systems consult their **memory of previous episodes** to handle the current task. Examples of tasks:
- Planning a meal,
- Classifying a patient's disease,
- Designing a circuit.

> 💡 **CBR vs KNN:** KNN compares *numeric feature vectors* and just takes a majority vote of class labels. CBR is the "grown-up" version: cases can be **rich, structured descriptions** (not just numbers), and instead of merely voting, CBR **reuses and adapts the whole past solution.** Think of a doctor who remembers a specific past patient with similar symptoms and adapts that treatment plan — that's CBR, not just "3 of your neighbours had the flu."

---

# 🟦 Slide 18 — Case-Based Reasoning (2): Rich descriptions & applications

### Key feature
CBR uses **rich symbolic descriptions** (structured, meaningful representations — not just plain numbers like KNN).

### Applications
- **Mechanical design:** design new devices from a library of previous designs.
- **Law:** decide new legal cases based on previous rulings (legal precedent!).
- **Planning & scheduling:** reuse and combine portions of previous solutions to similar problems.

### Example: the CADET System
- Used for **designing new mechanical components** based on stored designs.
- The slide shows a **T-junction pipe** stored as a case, described by both its **Structure** (the physical layout, with water-flows $Q$ and temperatures $T$) and its **Function** (e.g. $Q_1 + Q_2 \to Q_3$, $T_1 + T_2 \to T_3$ — how inputs combine to outputs).

> 💡 **Why "rich symbolic"?** A pipe isn't just a list of numbers — it has *structure* (how parts connect) and *function* (what it does). CBR stores all of that, so it can reason about *how* a past design worked and adapt it, not just measure numeric closeness.

---

# 🟦 Slide 19 — Case-Based Reasoning (3): The Architecture — the 4 R's ⭐

> A common exam question: "Explain the CBR cycle / architecture." Memorize the **4 R's**.

The CBR cycle (with a **Case Library** at its centre storing past cases + their solutions):

1. **RETRIEVE** — a **New Problem** comes in; retrieve the most similar past **cases** from the Case Library.
2. **REUSE** — take the retrieved cases' solutions and reuse them → get **Retrieved Solutions**.
3. **REVISE** — adapt/fix the reused solution to fit the new problem → a **Revised Solution** (test it, correct it).
4. **RETAIN** — store the new problem + its successful revised solution back into the Case Library as **Retained Experience** (so the system *learns* and gets smarter over time).

```
   New Problem
        │  RETRIEVE
        ▼
  Retrieved Cases ──REUSE──▶ Retrieved Solutions
        ▲                          │ REVISE
        │                          ▼
   Case Library            Revised Solution
        ▲                          │
        └────── RETAIN ◀───────────┘
        (store the new experience)
```

> 💡 **Memory hook — the 4 R's:** **R**etrieve (find similar past cases) → **R**euse (apply their solution) → **R**evise (tweak it to fit) → **R**etain (save the new case for next time). The "Retain" step is what makes CBR a *learning* system — each solved problem makes it better.

---

# 🟦 Slide 20 — Sources
Reference material (cite if asked):
- Christopher Bishop, *Pattern Recognition & Machine Learning*, Ch. 8 (Springer, 2006)
- "Machine Learning with Python," IBM
- Various university course notes (UWO CS434, IIT-D KNN slides, KSU reasoning slides) and YouTube tutorials.

# 🟦 Slide 21 — Thank You! 🎓

---
---

# 📝 EXAM CHEAT-SHEET (last-minute revision)

## The formulas you MUST know
| Distance | Formula | When |
|---|---|---|
| **Euclidean** (default) | $d(x,y) = \sqrt{\sum_i (x_i - y_i)^2}$ | straight-line; used in both worked examples |
| **Manhattan** | $d(x,y) = \sum_i \lvert x_i - y_i\rvert$ | grid/city-block; absolute differences |
| **Minkowski** (general) | $d(x,y) = \left(\sum_i \lvert x_i - y_i\rvert^c\right)^{1/c}$ | $c=1$→Manhattan, $c=2$→Euclidean |

## The KNN algorithm (4 steps)
1. Pick $k$.
2. Compute distance from the unknown point to **all** training points.
3. Select the $k$ smallest-distance neighbours.
4. **Majority vote** of their classes → prediction.

## Choosing k
- Too small ($k=1$) → sensitive to **noise** (overfit).
- Too large → neighbourhood includes **other classes** (underfit).
- Pick the $k$ at the **peak of the accuracy-vs-$k$ curve**. Use an **odd $k$** for 2 classes to avoid ties.

## KNN properties (one-liners)
- **Instance-based / lazy learner:** stores data, builds **no explicit model**; all work at prediction time.
- **Advantages:** no training period, easy to implement, add data anytime, handles many classes.
- **Disadvantages:** slow on large data, bad in high dimensions, sensitive to noise, **needs feature scaling** (else big-range features dominate distance).
- **vs Eager learners** (Decision Tree, NN): eager = train hard, predict fast; lazy = train instant, predict slow.

## Case-Based Reasoning (CBR)
- Solves new problems by **analogy** to specific past **cases** (rich symbolic descriptions, not just numbers).
- The **4 R's cycle:** **Retrieve → Reuse → Revise → Retain.**
- "Retain" makes it a learning system. Example system: **CADET** (mechanical design).
- CBR vs KNN: KNN = numeric vectors + majority vote; CBR = structured cases + reuse/adapt whole solutions.

## Likely exam questions (based on the slides)
1. **Solve a KNN numerical** (Tomato-style or Iris-style): compute distances, rank, vote. ⭐ (Slides 13–16)
2. **Write the 3 distance formulas** (Euclidean, Manhattan, Minkowski). ⭐ (Slide 10)
3. **Write/explain the KNN algorithm** (4 steps). ⭐ (Slide 8)
4. **How to choose $k$?** trade-off + the accuracy curve. (Slide 11)
5. **Advantages & disadvantages of KNN.** (Slide 12)
6. **Why is KNN a lazy learner?** / lazy vs eager. (Slide 12)
7. **What is instance-based learning?** rote-learner vs nearest-neighbour. (Slides 3–4)
8. **Explain Case-Based Reasoning + the 4 R's cycle.** (Slides 17–19)
9. **Why is feature scaling needed in KNN?** (Slides 9, 12)

---

## ✍️ Worked-example mini-template (use this in the exam)
For any "classify this point with KNN" question:
1. **State $k$ and the distance metric** (usually Euclidean unless told otherwise).
2. **Make a table:** one row per training point, with a "Distance" column. Show the squaring/adding/√ for at least one row.
3. **Sort/rank** by distance (smallest first).
4. **Take the top $k$**, list their classes, **count the votes.**
5. **State the majority class** as your answer. (For $k=1$, just the single closest.)

---

*Good luck! 🍅 The two numericals (Tomato & Iris) are nearly identical in method — practice computing Euclidean distances quickly and you'll ace any KNN question.*

---
---

# 🧮 SOLVED TUTORIAL QUESTIONS (KNN) — cross-verified ✅

## ⭐⭐ Tutorial 4, Q4 — Choosing K (conceptual reasoning)

**Setup:** A scatter of positive (+) and negative (−) training points, with one test instance (o) sitting near the bottom-right where there are a few "−" points surrounded by "+" points overall. Training set has many positives and only **5 negatives**.

### (a) What class for K = 3?
Look at the test point's **3 nearest neighbours.** Two of them are "−" and one is "+".
- Majority vote of {−, −, +} = **negative.**
> **Answer: For K=3, the test instance is predicted NEGATIVE** (2 of its 3 nearest neighbours are negative). ✅

### (b) Is K = 11 a good choice? (justify)
There are **only 5 negative instances** in the *entire* training set.
- With K=11, you're forced to pick 11 neighbours — but at most 5 can be negative, so **at least 6 must be positive.**
- → The vote is **always** a positive majority, no matter where the test point is. The classifier becomes useless for detecting negatives.
> **Answer: K=11 is a BAD choice.** Any K > 10 (i.e. more than twice the number of negatives) guarantees a positive majority, so the model can never predict "negative." ✅

### ⭐ The lesson (ties to Slide 11 "Choosing K")
> **K too large** → the neighbourhood grows so big it swamps the local minority class with the global majority. Here, with only 5 negatives, K must stay small (and odd) for negatives to ever win a vote. This is the "too large K → includes points from other classes / just predicts the majority class" failure mode.
