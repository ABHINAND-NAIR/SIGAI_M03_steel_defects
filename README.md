# SIGAI M03: Steel Plate Defect Classification

I trained a Decision Tree and a Random Forest to classify steel plate defects using the UCI dataset.

ACM SIGAI ML Tasks, Season 2: Task 3.

The data covers 1,941 steel plates inspected by a camera system. Each row represents a defect region described by 27 numeric measurements (position, size, brightness, and shape) plus the defect label.

| | |
|---|---|
| Target | one of 7 defect types (Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults) |
| Models | Decision Tree and Random Forest |
| Split | 60% train / 20% validation / 20% test, stratified |
| Seed | SEED = 42 |

The dataset calls one defect `K_Scatch` (it's missing an "r"). I kept this label so my notebook matches the data, even though UCI documentation lists it as "K-Scratch."

## Results

Test set (20%, set aside until all model tuning was finished):

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) | Balanced acc |
|---|---|---|---|---|---|---|
| baseline (always "Other_Faults") | 0.3470 | 0.0000 | 0.1429 | 0.0000 | 0.0000 | 0.1429 |
| Decision Tree | 0.6838 | 0.7214 | 0.6780 | 0.6934 | 0.6815 | 0.6780 |
| Random Forest | 0.7584 | 0.7946 | 0.7386 | 0.7603 | 0.7552 | 0.7386 |

The Random Forest outperformed the single tree by 7.6 percentage points in accuracy and 6.7 points in macro F1, and these gains held up on the held-out test data.

Test set F1 scores for the Random Forest were: K_Scatch (0.948), Stains (0.889), Z_Scratch (0.842), Dirtiness (0.762), Other_Faults (0.734), Bumps (0.627), and Pastry (0.520).

## What I did

1. Preprocessed the data. `Faults.NNA` is tab-separated with no header. The last 7 columns were one-hot encoded flags rather than measurements. I mapped them into a single label and dropped the flags to prevent data leakage.
2. Validated data quality. I checked for missing values, duplicates, and constants. I verified internal consistency, confirming that coordinates and luminosity measurements were logically sound. I kept both `TypeOfSteel_A300` and `A400` because they are perfect complements (sum to 1) and don't hurt tree-based models.
3. Split the data. I used a 60/20/20 stratified split. Training was for fitting, cross-validation and hyper-parameter tuning, validation for comparing the two model families and the class-weight variants, and the test set was opened only once for the final evaluation.
4. Focused on macro F1. Accuracy is misleading here because the majority class (`Other_Faults`) makes up 34.67% of the data. Macro F1 gives every class equal importance.
5. Tuned parameters. I ran 5-fold cross-validation on the training set to tune `max_depth`, `min_samples_leaf`, and `max_features`.
6. Analyzed recall. I looked at per-class recall to see exactly which defects the models struggled to identify.

## Key findings

* Rarity does not mean difficulty. `Dirtiness` is the rarest class (55 plates) but the forest caught it 81.8% of the time on validation (72.7% on the test set). `Pastry` is much larger (158 plates) but had the worst recall on the test set (0.419). It turns out how easy a defect is to identify depends on feature separability, not just sample size.
* Confusion patterns. 44 of the 94 test errors occurred between `Bumps` and `Other_Faults`. Since `Other_Faults` is a catch-all category, some overlap is expected. The other defects were much easier to distinguish.
* Overfitting vs. generalization. An unbounded tree memorized the training set (1.0000 macro F1) but performed poorly on validation (0.7322). The Random Forest steadily improved as I added more trees, proving that averaging decorrelated trees reduces variance.
* Features as proxies. `Length_of_Conveyer` was the top feature for the forest, but it likely isn't a causal factor for defects. It only takes 84 distinct values, acting more as a marker for the production batch. It predicts well, but it doesn't explain the underlying mechanics.
* Model selection. I tested using balanced class weights, but it lowered my overall F1 score. Per my pre-declared rule (highest validation macro F1), I kept the default-weighted Random Forest.

## Setup and how to run

| File | Description |
|---|---|
| SIGAI_M03_steel_defects.ipynb | The notebook, complete with outputs |
| README.md | This file |
| requirements.txt | Dependencies |
| data/Faults.NNA | Observations |
| data/Faults27x7_var | Column names |

To run the notebook:
1. Run `pip install -r requirements.txt`.
2. Move `Faults.NNA` and `Faults27x7_var` into a folder named `data/`.
3. Open the notebook and select **Kernel → Restart & Run All**.

## Limitations

* Dataset size. With only 1,941 samples, per-class recall for rare classes carries significant uncertainty. The performance differences I saw between models on specific classes like `Pastry` could be down to noise.
* Feature overlap. Classes like `Pastry`, `Bumps`, and `Other_Faults` share too much feature space. To improve these results, we'd likely need more descriptive measurements, not just a different model.
* Batch bias. Since the model likely learned which production batch it was looking at, its performance might drop if it were moved to a different factory line.
