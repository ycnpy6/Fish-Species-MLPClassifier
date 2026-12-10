# A Beginner's Guide to the MLPClassifier — applied to the Fish Species project

> **Who this is for:** someone meeting neural networks, feature engineering and hyperparameters for the first time.
> Every idea is explained in plain words first, then with a picture, then with the matching scikit-learn code.
> All plots marked *"real"* were made from **this project's data** (`data/processed/fish_clean.csv`).

---

## Table of contents

1. [The big picture: what are we trying to do?](#1-the-big-picture-what-are-we-trying-to-do)
2. [Vocabulary you need first](#2-vocabulary-you-need-first)
3. [Our data](#3-our-data)
4. [What is a neural network? From one neuron to an MLP](#4-what-is-a-neural-network-from-one-neuron-to-an-mlp)
5. [How does an MLP learn? (loss, gradient descent, backpropagation)](#5-how-does-an-mlp-learn)
6. [Feature engineering](#6-feature-engineering)
7. [Splitting the data honestly: train / test / cross-validation](#7-splitting-the-data-honestly)
8. [Underfitting and overfitting](#8-underfitting-and-overfitting)
9. [Hyperparameters](#9-hyperparameters)
10. [Measuring how good the model is](#10-measuring-how-good-the-model-is)
11. [The Pipeline: putting it all together](#11-the-pipeline-putting-it-all-together)
12. [Full workflow for this project (step by step)](#12-full-workflow-for-this-project)
13. [Common mistakes checklist](#13-common-mistakes-checklist)
14. [Glossary](#14-glossary)

---

## 1. The big picture: what are we trying to do?

Biologists caught **9,712 fish** in **115 stream sites** of the Ebro basin (Spain). For every fish they measured its **length** and **mass**, and for every stream they recorded the **environment** (temperature, rain, altitude, pollution…).

**Our question:**

> *Given a fish's size and the stream it was caught in, can a computer guess which of the 6 species it is?*

This is a **supervised classification** problem:

- **supervised** → we have examples where we already know the right answer (the species), and the computer learns from them;
- **classification** → the answer is a *category* (one of 6 species), not a number.

```mermaid
flowchart LR
    A["🐟 One fish<br/>length = 130 mm<br/>mass = 28 g<br/>stream: 12.5 °C, 455 m altitude ..."] --> B["🧠 MLPClassifier<br/>(trained model)"]
    B --> C["Prediction:<br/><b>Luciobarbus graellsii</b><br/>(e.g. 73 % sure)"]
```

The model we will use is the **MLPClassifier** from scikit-learn — a small **neural network**.

---

## 2. Vocabulary you need first

| Word | Meaning | In our project |
|---|---|---|
| **Sample** (row, observation) | One example | One fish |
| **Feature** (input, variable, X) | A piece of information used to predict | `length_mm`, `altitude_m`, … (8 of them) |
| **Target** (label, class, y) | What we want to predict | `species` |
| **Class** | One possible value of the target | e.g. *Salmo trutta* |
| **Model** | A mathematical function that turns features into a prediction | The MLP |
| **Training** (fitting) | Letting the model adjust itself to the examples | `model.fit(X, y)` |
| **Prediction** | Using the trained model on new data | `model.predict(X_new)` |
| **Parameters** | Numbers the model **learns by itself** | The weights of the network |
| **Hyperparameters** | Settings **we choose** before training | Number of neurons, `alpha`, … |

Keep the last two in mind: **parameters are learned, hyperparameters are chosen.** We'll come back to this in section 9.

---

## 3. Our data

After the cleaning notebook (`notebooks/01_data_cleaning_preparation.ipynb`) we have one table, one row per fish:

| length_mm | mass_g | temperature_c | precipitation_mm | altitude_m | total_phosphorus_mg_l | nitrates_mg_l | impress | **species** | site | fold |
|---|---|---|---|---|---|---|---|---|---|---|
| 225 | 133.0 | 12.5 | 727 | 454.68 | 0.10 | 8.38 | 2.0 | Luciobarbus graellsii | 1 | 3 |
| 130 | 28.0 | 12.5 | 727 | 454.68 | 0.10 | 8.38 | 2.0 | Luciobarbus graellsii | 1 | 3 |

- **8 features (X):**
  - 2 describe **the fish**: `length_mm`, `mass_g`
  - 6 describe **the stream**: `temperature_c`, `precipitation_mm`, `altitude_m`, `total_phosphorus_mg_l`, `nitrates_mg_l`, `impress` (human pressure score)
- **Target (y):** `species` — 6 classes
- **Helper columns, NOT features:** `site` (which stream) and `fold` (which group for testing — see section 7)

### How many fish of each species?

![species counts](images/01_species_counts.png)

The classes are **fairly balanced** (the largest is less than 2× the smallest). Good news: the model won't be tempted to always answer the same species.

### Do the features actually help?

![features by species](images/02_features_by_species.png)

Yes! Look at the boxes (each box holds the middle 50 % of fish):

- *Phoxinus phoxinus* is **small** (≈ 56 mm) — length alone almost identifies it.
- *Salmo trutta* (brown trout) lives **high and cold** (≈ 700 m, ≈ 10.7 °C).
- *Luciobarbus graellsii* and *Gobio lozanoi* prefer **lower, warmer** rivers.

But the boxes **overlap** a lot — no single feature separates all 6 species. The model has to **combine** several features at once. That's exactly what a neural network is good at.

> ⚠️ **Important detail:** the 6 stream features are the **same for every fish caught at the same site**. So inside one site, only `length_mm` and `mass_g` can tell fish apart.

---

## 4. What is a neural network? From one neuron to an MLP

### 4.1 One artificial neuron

A neuron is a tiny calculator. It does three things:

1. **Multiply** each input by a **weight** (how important that input is).
2. **Add** everything together, plus a **bias** (a constant offset).
3. Pass the result through an **activation function** (a "bend", explained below).

![one neuron](images/03_neuron.png)

In maths: **output = activation( w₁·x₁ + w₂·x₂ + … + wₙ·xₙ + b )**

The **weights `w`** and **bias `b`** are the **parameters**. At the start they're random; training finds good values.

### 4.2 Activation functions — why the "bend" matters

Without an activation function, stacking neurons would just give one big *weighted sum*, which can only draw **straight lines** between classes. Real life (fish species!) needs **curved** boundaries. The activation function adds that curvature.

![activations](images/05_activations.png)

| Name in sklearn | Formula | Notes |
|---|---|---|
| `'relu'` **(default)** | max(0, z) | Simple, fast, works well → **use this** |
| `'tanh'` | tanh(z), outputs −1…1 | Sometimes a bit better on small data |
| `'logistic'` | 1 / (1 + e⁻ᶻ), outputs 0…1 | Older, trains slower |
| `'identity'` | z | No bend → behaves like a linear model |

### 4.3 Layers → the Multi-Layer Perceptron (MLP)

Put many neurons side by side → a **layer**. Put several layers one after the other → a **Multi-Layer Perceptron**.

![mlp network](images/04_mlp_network.png)

- **Input layer** — not real neurons, just our 8 feature values.
- **Hidden layer(s)** — the neurons doing the work. "Hidden" because we never see their values directly. Every neuron is connected to **every** neuron of the previous layer (that's why it's also called a *fully-connected* or *dense* network).
- **Output layer** — one neuron per class (6 here).

You choose the hidden layers with **`hidden_layer_sizes`**:

| Value | Meaning |
|---|---|
| `(100,)` | default: 1 hidden layer of 100 neurons |
| `(64,)` | 1 hidden layer of 64 neurons |
| `(64, 32)` | 2 hidden layers: 64 then 32 neurons |

**How many parameters does it learn?** For `(64, 32)` on our data:

```
input → hidden1 :  8 × 64 weights + 64 biases  =   576
hidden1 → hidden2: 64 × 32 weights + 32 biases =  2 080
hidden2 → output : 32 ×  6 weights +  6 biases =    198
                                       total   ≈ 2 854 numbers to learn
```

### 4.4 The output: softmax turns scores into probabilities

The 6 output neurons give raw scores. The **softmax** function converts them into **probabilities that add up to 100 %**. The predicted species is the one with the highest probability.

![softmax](images/06_softmax.png)

In code: `model.predict(X)` gives the species, `model.predict_proba(X)` gives the 6 probabilities.

### 4.5 Forward pass, summarised

```mermaid
flowchart LR
    X["8 features<br/>(scaled)"] -->|"× weights + bias<br/>→ ReLU"| H1["Hidden layer 1"]
    H1 -->|"× weights + bias<br/>→ ReLU"| H2["Hidden layer 2"]
    H2 -->|"× weights + bias"| O["6 scores"]
    O -->|softmax| P["6 probabilities"]
    P -->|"highest"| S["Predicted species"]
```

---

## 5. How does an MLP learn?

Training = finding weights that make **good predictions on the training fish**. It works in a loop:

```mermaid
flowchart TD
    A["1. Start with random weights"] --> B["2. FORWARD PASS<br/>predict species for a batch of fish"]
    B --> C["3. LOSS<br/>measure how wrong the predictions are"]
    C --> D["4. BACKPROPAGATION<br/>compute, for every weight,<br/>which direction reduces the loss"]
    D --> E["5. UPDATE<br/>move every weight a small step<br/>in that direction (optimizer)"]
    E --> F{"Loss still improving<br/>and max_iter not reached?"}
    F -- yes --> B
    F -- no --> G["Done: model is trained ✅"]
```

### 5.1 The loss function — "how wrong am I?"

The MLPClassifier uses **log-loss** (also called **cross-entropy**). For each fish it looks at the probability the model gave to the **correct** species:

| Model's probability for the true species | Loss for that fish |
|---|---|
| 0.95 (confident and right) | 0.05 — tiny |
| 0.50 (unsure) | 0.69 |
| 0.05 (confident and wrong) | 3.00 — big punishment |

Training tries to make the **average loss** as small as possible.

### 5.2 Gradient descent — "walk downhill"

Imagine the loss as a valley, and the weights as your position. The **gradient** tells you which way is downhill. You take a step that way, again and again. The size of the step is the **learning rate**.

![gradient descent](images/07_gradient_descent.png)

- Too small → training is very slow.
- Too big → you jump over the valley and never settle (or even explode).

### 5.3 Backpropagation

With thousands of weights, how do we know the "downhill direction" for each one? **Backpropagation** is the algorithm that computes it efficiently: it starts at the output error and passes it **backwards** through the layers, so each weight learns how much it contributed to the mistake. scikit-learn does this automatically for you.

### 5.4 Batches, epochs and the optimizer

- **Batch** (`batch_size`, default `min(200, n_samples)`): the weights are updated after looking at a small group of fish, not the entire dataset. Faster and adds helpful randomness.
- **Epoch**: one full pass over all training fish. With ~7,800 training fish and batches of 200 → ~39 updates per epoch.
- **`max_iter`**: the maximum number of **epochs**.
- **Optimizer** (`solver`): the rule for taking steps.
  - `'adam'` (default) — smart steps that adapt per weight. **Use this.**
  - `'sgd'` — plain gradient descent; needs careful learning-rate tuning.
  - `'lbfgs'` — no batches; good for **small** datasets (< ~1,000 rows).

### 5.5 The loss curve (real)

After training, `model.loss_curve_` contains the loss at each epoch. Plotting it shows whether training worked:

![loss curve](images/15_loss_curve.png)

It drops fast and then flattens → the model has learned what it can. If the curve is still going down at the end, you'll get a **`ConvergenceWarning`** → increase `max_iter`.

---

## 6. Feature engineering

> **Feature engineering = transforming, creating or choosing the input columns so the model can learn more easily.**
>
> A model can only learn from what you give it, in the form you give it. Good feature engineering often matters more than the choice of model.

```mermaid
flowchart LR
    R["Raw columns"] --> C["Cleaning<br/>(done in notebook 01)"]
    C --> T["Transforming<br/>scaling, log"]
    C --> N["Creating new features<br/>ratios, combinations"]
    C --> S["Selecting features<br/>keep useful, drop leaky"]
    T --> M["Model-ready X"]
    N --> M
    S --> M
```

### 6.1 Scaling — **mandatory for an MLP**

Look at the ranges of our features:

![scaling](images/08_scaling.png)

`precipitation_mm` goes up to 1,175 while `total_phosphorus_mg_l` is around 0.1. A neural network multiplies inputs by weights: big-number features would **dominate**, and gradient descent would zig-zag and train badly.

**`StandardScaler`** fixes it. For each column:

  **z = (value − mean) / standard deviation**

After scaling, every feature has mean 0 and standard deviation 1 (right plot).

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # learn mean/std on TRAIN only
X_test_scaled = scaler.transform(X_test)        # reuse the same mean/std on test
```

> ⚠️ **Fit the scaler on the training data only.** If it sees the test data, information "leaks" from the test set. The Pipeline (section 11) handles this automatically.

Other scalers: `MinMaxScaler` (squeezes into 0…1) and `RobustScaler` (uses median, less affected by outliers). `StandardScaler` is the usual first choice for MLPs.

### 6.2 Log transform — taming skewed features

`mass_g` is extremely **skewed**: most fish weigh a few grams, a few weigh up to 2 kg.

![log transform](images/09_log_transform.png)

Even after scaling, those few heavy fish sit far away (see `mass_g` in the right scaling plot). Taking the **logarithm** spreads small values and squeezes large ones:

```python
import numpy as np
df["log_mass"] = np.log1p(df["mass_g"])      # log1p(x) = log(1 + x), safe when x = 0
df["log_length"] = np.log1p(df["length_mm"])
```

It also turns the curved length–mass relationship into an almost straight line, which is easier to learn:

![length vs mass](images/10_length_mass.png)

### 6.3 Creating new features

Sometimes a **combination** of columns says more than the columns alone. Example from fish biology: the **condition factor** (how "chubby" a fish is for its length):

```python
df["condition"] = 100000 * df["mass_g"] / df["length_mm"] ** 3
```

Two fish of 100 mm can have different shapes depending on species (a slim minnow vs. a deep-bodied barbel), so this feature might help. **Always check with cross-validation** whether a new feature actually improves the score — don't assume.

### 6.4 Encoding categorical features

Neural networks only understand **numbers**. If a feature were text (e.g. `Source` = "CHE" / "ACA"), you'd turn it into 0/1 columns with `OneHotEncoder`. In our project **all 8 features are already numeric**, so no encoding is needed for X.

The **target** `species` is text, but `MLPClassifier` handles text labels by itself.

### 6.5 Feature selection — and data leakage

Choosing **which** columns go in is also feature engineering. Two rules:

1. **Never use a column that wouldn't be known at prediction time or that "gives away" the answer.** That's called **data leakage**. Example: `Genus` or `Family` would reveal the species almost directly → excluded. `site` and `fold` are bookkeeping → excluded from X.
2. **Fewer, better features** often beat many noisy ones. You can test removing a feature and see if the cross-validated score changes.

---

## 7. Splitting the data honestly

### 7.1 Why test on separate data?

A model is useful only if it works on **new** fish. If we test it on fish it trained on, it can just "remember" them and look great while being useless. So we always:

- **train** on one part of the data,
- **test** on another part the model has **never** seen.

### 7.2 Cross-validation

A single split is a bit random (lucky or unlucky test set). **K-fold cross-validation** repeats the split K times so every fish is tested exactly once, then averages:

![cv rounds](images/12_cv_rounds.png)

### 7.3 Why our folds are grouped by **site**

Fish from the same site share **identical** stream values. If fish from site 17 were in both train and test, the model could learn "these exact stream values = these species" and **cheat**. In real use, we'd want to predict species in a **new** stream.

So notebook 01 used **`StratifiedGroupKFold`**:

- **Group** → all fish of a site go into the **same** fold (no site in both train and test).
- **Stratified** → each fold keeps roughly the same species proportions.

![folds](images/11_folds.png)

The result is stored in the `fold` column (0–4). We reuse it with `PredefinedSplit`:

```python
from sklearn.model_selection import PredefinedSplit
cv = PredefinedSplit(df["fold"])   # round k: fold k = test, the other 4 = train
```

> 💡 Grouped scores are **lower** than random-split scores. That's not a bug — it's the honest answer to "how well does this work on a stream we've never sampled?"

---

## 8. Underfitting and overfitting

![fit](images/13_fit.png)

| | Underfitting | Good fit | Overfitting |
|---|---|---|---|
| What happens | Model too simple, misses the pattern | Captures the real pattern | Memorises the training data, including noise |
| Train score | low | good | **very high** |
| Test score | low | good | **much lower than train** |
| Fix | more neurons/layers, less `alpha`, more `max_iter` | 🎉 | fewer neurons, more `alpha`, early stopping, more data |

**How to detect it:** compare **train** and **test** scores (`return_train_score=True` in `cross_validate`). A big gap = overfitting.

### Regularization — the anti-overfitting tool

**Regularization** = adding a penalty that discourages the model from becoming too complicated. In `MLPClassifier` this is **`alpha`** (an L2 penalty): it pushes weights towards small values, which gives smoother decision boundaries.

- small `alpha` (0.00001) → almost no penalty → risk of overfitting
- big `alpha` (10) → strong penalty → risk of underfitting

Real result on our data (hidden_layer_sizes=(64,), 5 grouped folds):

![alpha curve](images/14_alpha_curve.png)

**How to read this plot — it tells a real story about our project:**

- With small `alpha` the model gets **≈ 76 % on training fish** but only **≈ 43 % on fish from unseen sites**. That ~33-point gap is **clear overfitting**: the network learns things that are true for the training sites but don't carry over to new streams.
- Raising `alpha` to **1** lowers the train score (65 %) but **raises** the test score (≈ 49 %). The model is forced to be simpler, so it generalises better.
- At `alpha = 10` both scores drop → now it's **underfitting**.
- The sweet spot is where the **red (test)** curve peaks, **not** where the blue one is highest.

So for this dataset, **regularization really matters**. ≈ 49 % may look low, but remember the baseline is ≈ 21 % (section 10) and the model is predicting for streams it has **never** seen.

---

## 9. Hyperparameters

### 9.1 Parameters vs hyperparameters

```mermaid
flowchart LR
    subgraph YOU["👩‍🔬 YOU choose (hyperparameters)"]
        H1["hidden_layer_sizes"]
        H2["alpha"]
        H3["learning_rate_init"]
        H4["max_iter, activation, ..."]
    end
    subgraph MODEL["🧠 The model learns (parameters)"]
        P1["weights"]
        P2["biases"]
    end
    YOU -->|"set before .fit()"| T["Training<br/>model.fit(X, y)"]
    T -->|"learned during .fit()"| MODEL
```

**Hyperparameters** are the knobs of the learning machine. The model **can't** learn them from the data by itself; we try several values and keep the ones that give the best **cross-validated** score.

### 9.2 The MLPClassifier hyperparameters explained

| Hyperparameter | Default | What it does | What to try here |
|---|---|---|---|
| `hidden_layer_sizes` | `(100,)` | Number of hidden layers and neurons in each. More = more capacity (and more overfitting risk). | `(16,)`, `(32,)`, `(64,)`, `(64, 32)` |
| `activation` | `'relu'` | The bend function in hidden layers. | `'relu'`, `'tanh'` |
| `alpha` | `0.0001` | L2 regularization strength. Higher = simpler model. | `0.01`, `0.1`, `0.3`, `1`, `3` (section 8 shows large values help here) |
| `solver` | `'adam'` | Optimizer used to update weights. | keep `'adam'` |
| `learning_rate_init` | `0.001` | Step size of the optimizer. | `0.001`, `0.01` |
| `batch_size` | `'auto'` (=200) | Fish per weight update. | usually keep default |
| `max_iter` | `200` | Max number of epochs. | `500`–`1000` to avoid ConvergenceWarning |
| `early_stopping` | `False` | Stop when an internal validation score stops improving. | see note below |
| `random_state` | `None` | Fixes the random starting weights → same result every run. | any fixed number, e.g. `42` |

> 📝 **Note on `early_stopping=True`:** it sets aside 10 % of the training fish (randomly, **not grouped by site**) to decide when to stop. Because fish of the same site end up on both sides, this internal check is a bit optimistic. It's fine to try, but `alpha` is the cleaner way to control overfitting here.

### 9.3 Hyperparameter tuning with Grid Search

**Grid search** tries **every combination** in a grid, scores each one with cross-validation, and keeps the best:

```mermaid
flowchart TD
    G["Grid:<br/>hidden_layer_sizes ∈ {(32,), (64,), (64,32)}<br/>alpha ∈ {0.01, 0.1, 1, 3}<br/>→ 3 × 4 = 12 combinations"] --> L["For each combination"]
    L --> CV["5-fold grouped cross-validation<br/>→ 5 scores → average"]
    CV --> R["Table of 12 average scores"]
    R --> B["Pick the best combination<br/>grid.best_params_"]
    B --> F["Refit on ALL data with the best settings<br/>grid.best_estimator_"]
```

12 combinations × 5 folds = **60 trainings**. Grids grow fast — start small.

```python
from sklearn.model_selection import GridSearchCV

params = {
    "mlp__hidden_layer_sizes": [(32,), (64,), (64, 32)],
    "mlp__alpha": [0.01, 0.1, 1, 3],
}
grid = GridSearchCV(model, params, cv=cv, scoring="f1_macro", n_jobs=-1)
grid.fit(X, y)
print(grid.best_params_)
print(grid.best_score_)
```

(The `mlp__` prefix means "the `alpha` of the step named `mlp` inside the pipeline".)

Alternative: **`RandomizedSearchCV`** tries a fixed number of random combinations — faster when the grid is large.

> ⚠️ **Honest reporting:** the `best_score_` of a grid search is slightly optimistic, because you picked the best of many tries on the same folds. For a strict final number, use **nested cross-validation** (an outer loop for testing, an inner grid search for tuning). For a class project, mentioning this limitation is often enough.

---

## 10. Measuring how good the model is

### 10.1 Accuracy

**Accuracy = correct predictions / all predictions.**

**Always compare with a baseline**: a dummy model that always predicts the most common species (*L. graellsii*) gets **2010 / 9712 ≈ 21 %**. Your MLP must beat that by a lot to be interesting.

### 10.2 Precision, recall, F1 (per species)

For one species, say *Salmo trutta*:

| Metric | Question it answers |
|---|---|
| **Precision** | Of all fish the model **called** trout, how many really are trout? |
| **Recall** | Of all the **real** trout, how many did the model find? |
| **F1-score** | The balance (harmonic mean) of precision and recall |

**Macro-F1** = the average F1 over the 6 species, each species counting equally. Good main metric here because it doesn't let big classes hide bad performance on small ones.

```python
from sklearn.metrics import classification_report
print(classification_report(y_true, y_pred))
```

### 10.3 Confusion matrix

A table showing **which species get confused with which**. Rows = true species, columns = predicted. The diagonal = correct.

![confusion matrix](images/16_confusion_matrix.png)

**Reading it** (this is the default MLP, *before* any tuning, overall accuracy ≈ 43 %):

- *P. phoxinus* (57 %), *L. graellsii* (51 %) and *S. trutta* (50 %) are recognised best. That makes sense: very small fish, big lowland fish, and cold-water fish.
- *G. lozanoi* is mistaken for *P. phoxinus* 32 % of the time. Both are small fish, so size doesn't separate them well.
- *B. haasi* is spread across *L. graellsii*, *P. miegii* and *S. trutta*, which share similar sizes and habitats.

A confusion matrix tells you **where** the model struggles. That's the starting point for new feature ideas.

```python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import ConfusionMatrixDisplay

y_pred = cross_val_predict(model, X, y, cv=cv)   # each fish predicted by the model that did NOT train on it
ConfusionMatrixDisplay.from_predictions(y, y_pred, normalize="true", xticks_rotation=45)
```

---

## 11. The Pipeline: putting it all together

A **`Pipeline`** chains preprocessing and model into **one object**. When you call `.fit()`, it fits the scaler and the MLP **only on the training part** of each fold, which prevents leakage automatically.

```mermaid
flowchart LR
    subgraph PIPE["Pipeline"]
        direction LR
        S["StandardScaler<br/>('scaler')"] --> M["MLPClassifier<br/>('mlp')"]
    end
    X["X (8 raw features)"] --> PIPE --> Y["predicted species"]
```

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

model = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=42)),
])
```

If you add the log transform, put it **inside** the pipeline too:

```python
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import ColumnTransformer
import numpy as np

prep = ColumnTransformer([
    ("log", FunctionTransformer(np.log1p), ["length_mm", "mass_g"]),
], remainder="passthrough")

model = Pipeline([
    ("log", prep),
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=42)),
])
```

---

## 12. Full workflow for this project

```mermaid
flowchart TD
    A["📄 Raw data<br/>stream info + fish info"] --> B["🧹 Step 0 (notebook 01): cleaning<br/>merge, remove impossible values,<br/>keep 6 species, make grouped folds (R)"]
    B --> C["fish_clean.csv"]
    C --> D["Step 1: Baseline<br/>DummyClassifier(most_frequent) on R"]
    D --> E["Step 2: Tuning<br/>9 configs (lr × hidden layers),<br/>inner StratifiedGroupKFold by site"]
    E --> F["Step 3: Scaling<br/>best config with vs without StandardScaler"]
    F --> G["Step 4: Splits<br/>S2 altitude, S3 70/30 by site × 10 seeds, S1 random"]
    G --> H["Imbalance<br/>balanced sample weights vs undersampling"]
    H --> I["Step 5: Ablation A2<br/>without temperature, precipitation"]
    I --> J["Step 6: Results CSV<br/>merged with pairs B1–B5"]
```

The only model trained in this project is the **MLPClassifier**. The `DummyClassifier` is the floor from the plan, not a competing model. The other models (LogReg, KNN, SVM, RF, Decision Tree) are run by pairs B1–B5. We only merge their results CSVs in Step 6.

### Starter code (a complete first experiment)

```python
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import PredefinedSplit, cross_validate

df = pd.read_csv("../data/processed/fish_clean.csv")

features = ["length_mm", "mass_g", "temperature_c", "precipitation_mm",
            "altitude_m", "total_phosphorus_mg_l", "nitrates_mg_l", "impress"]
X = df[features]
y = df["species"]
cv = PredefinedSplit(df["fold"])   # the reference folds R (grouped by site)

models = {
    "dummy": DummyClassifier(strategy="most_frequent"),
    "mlp": Pipeline([("scaler", StandardScaler()),
                     ("mlp", MLPClassifier(hidden_layer_sizes=(64,), learning_rate_init=0.001,
                                           activation="relu", solver="adam", alpha=1e-4, batch_size=32,
                                           max_iter=500, early_stopping=True, random_state=42))]),
}

for name, model in models.items():
    r = cross_validate(model, X, y, cv=cv, scoring=["f1_macro", "balanced_accuracy"])
    print(name,
          "macro-F1:", round(r["test_f1_macro"].mean(), 3),
          "balanced accuracy:", round(r["test_balanced_accuracy"].mean(), 3))
```

What to look at in the output:

1. Does the MLP beat **dummy** (macro-F1 ≈ 0.06, balanced accuracy ≈ 0.17)? It gets ≈ 0.43, so yes.
2. Lead with **macro-F1** and **balanced accuracy**, not accuracy: accuracy can hide a species the model never predicts.

---

## 13. Common mistakes checklist

- [ ] Forgot to **scale** the features → MLP trains badly.
- [ ] Fitted the scaler on **all** data before splitting → leakage. (Use a Pipeline.)
- [ ] Used a **random** split instead of the **site-grouped** folds → scores too optimistic.
- [ ] Put `site`, `fold`, `Genus` or `Family` in X → leakage / cheating.
- [ ] Ignored the **ConvergenceWarning** → raise `max_iter`.
- [ ] Reported only accuracy, with no **baseline** and no **confusion matrix**.
- [ ] Tuned hyperparameters by looking at the **test** score of a single split many times → optimistic result.
- [ ] Didn't set `random_state` → results change at every run and can't be reproduced.

---

## 14. Glossary

| Term | Short definition |
|---|---|
| **Activation function** | Non-linear function applied by each neuron (ReLU, tanh…). |
| **Adam** | Default optimizer; adapts the step size for each weight. |
| **Backpropagation** | Algorithm that computes how each weight should change to reduce the loss. |
| **Baseline** | A very simple model used as a reference point. |
| **Batch** | Small group of samples used for one weight update. |
| **Bias** | Constant added in each neuron; a learned parameter. |
| **Class** | One possible value of the target (one species). |
| **Confusion matrix** | Table of true vs predicted classes. |
| **ConvergenceWarning** | sklearn's message that training stopped before the loss stabilised. |
| **Cross-validation** | Repeating train/test on different splits and averaging. |
| **Data leakage** | Test information sneaking into training → over-optimistic scores. |
| **Epoch** | One full pass over the training data. |
| **Feature** | An input column. |
| **Feature engineering** | Transforming, creating, selecting features to help the model. |
| **F1-score** | Harmonic mean of precision and recall. |
| **Gradient descent** | Repeatedly moving weights in the direction that lowers the loss. |
| **Grid search** | Trying every combination of chosen hyperparameter values. |
| **Hidden layer** | A layer of neurons between input and output. |
| **Hyperparameter** | A setting chosen by you before training. |
| **Learning rate** | Size of each gradient descent step. |
| **Log-loss / cross-entropy** | The loss used by MLPClassifier; punishes confident wrong answers. |
| **MLP** | Multi-Layer Perceptron: fully-connected feed-forward neural network. |
| **Overfitting** | Model memorises the training data and does poorly on new data. |
| **Parameter** | A value learned by the model (weights, biases). |
| **Pipeline** | Chain of preprocessing steps + model, fitted together. |
| **Precision / Recall** | "Of those I predicted, how many right?" / "Of the real ones, how many found?" |
| **Regularization (`alpha`)** | Penalty that keeps the model simple to reduce overfitting. |
| **ReLU** | max(0, z), the default activation. |
| **Softmax** | Converts output scores into probabilities summing to 1. |
| **StandardScaler** | Rescales each feature to mean 0, std 1. |
| **StratifiedGroupKFold** | K-fold split that keeps groups together and class proportions similar. |
| **Underfitting** | Model too simple to capture the pattern. |
| **Weight** | Strength of a connection between two neurons; a learned parameter. |

---

*Figures were generated from `data/processed/fish_clean.csv` with scikit-learn 1.9 and matplotlib.*
