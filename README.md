# SIGAI_M03 — Steel Plate Defect Classification

Decision Tree and Random Forest on the **Steel Plates Faults** dataset (UCI).

**ACM SIGAI ML Tasks, Season 2 — Task 3.**

1,941 steel plates inspected by a camera-based system. Each row is one detected defect
region described by 27 numeric measurements — position, size, brightness and shape — plus
the defect type a human assigned to it.

| | |
|---|---|
| Target | one of 7 defect types (`Pastry`, `Z_Scratch`, `K_Scatch`, `Stains`, `Dirtiness`, `Bumps`, `Other_Faults`) |
| Models | Decision Tree **and** Random Forest (both required by the brief) |
| Split | 60% train / 20% validation / 20% test, stratified |
| Seed | `SEED = 42` everywhere |

> The source file spells one class `K_Scatch` (missing an *r*). It is kept verbatim so the
> notebook matches the data exactly; the UCI documentation calls it **K-Scratch**.

---

## Results

Test set (20%, used exactly once, after every choice was already made):

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) | Balanced acc |
|---|---|---|---|---|---|---|
| baseline (always "Other_Faults") | 0.3470 | 0.0000 | 0.1429 | 0.0000 | 0.0000 | 0.1429 |
| Decision Tree | 0.6838 | 0.7214 | 0.6780 | 0.6934 | 0.6815 | 0.6780 |
| **Random Forest** | **0.7584** | **0.7946** | **0.7386** | **0.7603** | **0.7552** | **0.7386** |

The Random Forest wins by **+7.6 points of accuracy** and **+6.7 points of macro F1** over
the single tree, and that margin held on data neither model had seen.

Per class, test set (random forest): `K_Scatch` F1 **0.948**, `Stains` **0.889**,
`Pastry` **0.520**, `Dirtiness` **0.762**, `Bumps` **0.627**, `Other_Faults` **0.734**,
`Z_Scratch` **0.842**.

## Approach in short

1. **Read the file format correctly.** `Faults.NNA` is **tab-separated with no header**, and
   its last 7 columns are a **one-hot encoding of the defect type**, not 7 measurements.
   `Faults27x7_var` supplies the 34 column names. The 7 flags are collapsed into one label
   and dropped; using them as features would leak the answer.
2. **Check the data before trusting it.** Zero missing values, zero duplicate rows, no
   constants, no non-numeric columns. Internal consistency verified (`LogOfAreas` =
   log10(`Pixels_Areas`) to within 0.0001, max ≥ min luminosity, `X_Minimum` ≤ `X_Maximum`).
   `TypeOfSteel_A300` + `TypeOfSteel_A400` = 1 on every row — perfect complements, harmless
   for trees (fatal for a linear model), so both are kept.
3. **Stratified 60/20/20 split.** Train fits and tunes; validation compares the two model
   families and settles the class-weighting question; test is opened once, at the end.
4. **Macro F1 is the metric, not accuracy.** The largest class is 34.67% of the data, so
   always answering "Other_Faults" scores 34.67% while detecting nothing. Macro averaging
   gives all 7 classes equal weight.
5. **Tune with 5-fold cross-validation on the training set only** — `max_depth`,
   `min_samples_leaf`, `max_features`, all scored by macro F1.
6. **Report per-class recall.** A single accuracy number hides exactly the thing that matters
   here: which defect types the model misses.

## Key findings

* **Class size does not predict difficulty.** The rarest class, `Dirtiness` (55 plates), is
  found **81.8%** of the time by the final forest, while `Pastry` — nearly three times
  bigger at 158 plates — has the lowest recall of any class (**62.5%** on validation,
  0.419 on test). Difficulty tracks how separable a class is in feature space, not how many
  examples it has.
* **The errors collapse into one pair.** Of the 94 test misclassifications, **44** are
  `Bumps` ↔ `Other_Faults`. `Other_Faults` is literally the residual category, so overlap is
  expected. `Z_Scratch`, `K_Scatch` and `Stains` are barely confused with anything.
* **The unbounded tree memorises.** At `max_depth=None` it scores **1.0000** macro F1 on
  training data and **0.7322** on validation. The forest climbs from **0.6268** at one tree
  to **0.8101** at 400 and never turns down — averaging decorrelated trees removes variance.
* **`Length_of_Conveyer` is the forest's top feature and it is not a defect property.** It
  has only 84 distinct values and acts as a **proxy for the production batch**. Genuinely
  predictive, but useless as an explanation of what a defect *is*.
* **Class weighting was tested, not assumed.** `class_weight="balanced"` lifts `Pastry`
  recall from 0.625 to 0.8125 but drops `Other_Faults` from 0.716 to 0.582, and macro F1
  falls from 0.8077 to 0.7955. The pre-declared rule (highest validation macro F1) therefore
  selects the **default-weighted** forest — reported with the trade-off visible.

## Files

| File | What it is |
|---|---|
| `SIGAI_M03_steel_defects.ipynb` | the submission notebook, outputs included, runs top to bottom |
| `README.md` | this file |
| `requirements.txt` | dependencies |
| `data/Faults.NNA` | the observations (not included in the submission zip) |
| `data/Faults27x7_var` | the 34 column names |

## How to run

```bash
pip install -r requirements.txt
```

Put **both** `Faults.NNA` and `Faults27x7_var` in `data/`, then open the notebook and choose
**Kernel → Restart & Run All**.

## Honest limitations

* **1,941 plates is small.** The rarest class has only 11 test plates, so any per-class recall
  below about 0.6 on such a class carries roughly ±0.15 uncertainty. `Pastry` and `Bumps`
  differences between the two models are within that noise.
* **Three classes may be genuinely inseparable.** `Pastry`, `Bumps` and `Other_Faults` overlap
  in feature space. Better results would need different measurements — surface texture,
  defect depth, imaging at other scales — not a different model.
* **The batch proxy may not transfer.** A model that partly learns "which production run was
  this" may not generalise to a different factory.
