# Opening the Black Box: An End-to-End Explainable AI Audit

**Team:** Pratham S, Pradhyumna KA, Kowshik M, Muhammed Vaseem Pallikal

Two classification problems, one question: **is the model right for the right reasons?**

This project trains and compares classifiers on an image dataset and a tabular sensor dataset, then uses explainable AI (XAI) methods to check what the best models rely on.

| | Image audit | Tabular audit |
|---|---|---|
| **Notebook** | [`Garbage_XAI_Audit.ipynb`](Garbage_XAI_Audit.ipynb) | [`PAMAP2_XAI_Audit.ipynb`](PAMAP2_XAI_Audit.ipynb) |
| **Task** | Classify waste photos into 12 classes | Recognise 18 physical activities from wearable sensors |
| **Data** | 15,493 images after cleaning | 60,000 rows sampled from 3,850,505 |
| **Best model** | EfficientNetB0 | XGBoost |
| **Test accuracy** | 95.96% | 99.65% |
| **Test macro-F1** | 0.942 | 0.996 |
| **Explained with** | Integrated Gradients, XRAI, Grad-CAM, LIME | Permutation importance, SHAP, MDI, PDP, ICE, ALE |

**Main takeaways**

- **Tabular:** the 99.65% is partly a shortcut. The model leans most on session type, heart rate and skin temperature, ahead of the motion sensors.
- **Images:** the classifier performs well on held-out photos, but the four explanation methods often highlight different regions, sometimes including the background.

Both notebooks include their saved outputs, so you can read the results without running anything.

## Contents

- [Image audit: garbage classification](#image-audit-garbage-classification)
- [Tabular audit: PAMAP2 activity recognition](#tabular-audit-pamap2-activity-recognition)
- [How to run](#how-to-run)
- [Limitations](#limitations)
- [Repository structure](#repository-structure)
- [Team](#team)
- [References](#references)

---

## Image audit: garbage classification

### Data

The 12 classes are battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash and white-glass.

- All 15,515 images were decoded and verified. 22 exact duplicates or images with conflicting labels were removed.
- The remaining images were split 70/15/15 with stratification: 10,845 train, 2,324 validation, 2,324 test.
- Classes are imbalanced (5,324 clothes images but only 607 brown-glass), so models are compared on macro-F1 and trained with class weights.

![Class distribution](assets/garbage_class_distribution.png)

### Models

The pretrained networks start from ImageNet weights, train a new head for 3 epochs, then fine-tune the last 20 backbone layers for 2 epochs. The custom CNN trains for 3 epochs. The Random Forest uses raw 64×64 pixels.

| Model | Validation accuracy | Validation macro-F1 | Time (min)* |
|---|---:|---:|---:|
| **EfficientNetB0** | **0.9596** | **0.9433** | 6.9 |
| ResNet50 | 0.9574 | 0.9431 | 7.2 |
| MobileNetV2 | 0.9462 | 0.9242 | 6.4 |
| Random Forest | 0.6682 | 0.6052 | 0.6 |
| Custom CNN | 0.4617 | 0.4372 | 3.5 |

<sub>*Training plus validation on the GPU machine used for this run.</sub>

EfficientNetB0 was selected on validation macro-F1. Its lead over ResNet50 is only 0.0002, so this run does not show that one is better than the other.

![Model comparison](assets/garbage_model_comparison.png)

### Test results

EfficientNetB0 classified **2,230 of 2,324** test images correctly. Clothes (F1 0.99) and biological (0.98) were easiest. Plastic (0.87), metal (0.89) and white-glass (0.90) were hardest. Of the 130 plastic images, 7 were mistaken for white-glass and 5 for metal.

![Confusion matrix](assets/garbage_confusion_matrix.png)

### Explanations

Two test images were explained: the first correct and the first incorrect prediction in the test set, so they were not hand-picked for attractive heatmaps. Both show batteries.

**Correct: battery predicted as battery (softmax score 1.00)**

![Explanations for the correct prediction](assets/garbage_xai_correct.png)

All four methods highlight parts of the battery, but XRAI's strongest region is a faint mark in the bottom-right corner of the photo, not the battery itself.

**Incorrect: battery predicted as green-glass (softmax score 0.37)**

![Explanations for the incorrect prediction](assets/garbage_xai_incorrect.png)

The battery is a green cylinder. LIME marks mostly the green body, while Grad-CAM is strongest on the background around it.

### Testing the explanations

**Deletion test.** Pixels were blacked out in order of Integrated Gradients (IG) importance and compared with random order. If IG finds pixels that matter, the score should fall faster.

![Deletion probe](assets/garbage_deletion_probe.png)

- **Correct image:** masking the top 40% of pixels cut the battery score to 0.10, against 0.75 for random masking. At 10%, random masking hurt more.
- **Incorrect image:** the green-glass score rose at first, then fell faster than with random masking, so the evidence is mixed.

**Reliability checks**

| Check | Correct image | Incorrect image |
|---|---:|---:|
| IG completeness error (closer to 0 is better) | 0.49 | 0.80 |
| Logit change IG should account for | 6.59 | 0.02 |
| LIME local fit (closer to 1 is better) | 0.58 | 0.26 |

For the incorrect image, the IG error is far larger than the change it is meant to explain. Its IG and XRAI maps should be treated as tentative.

---

## Tabular audit: PAMAP2 activity recognition

### Data

PAMAP2 records people wearing a heart-rate monitor and three motion sensors (hand, chest, ankle) while they do everyday activities and sports. The raw data has 3,850,505 rows and 54 columns across 14 recording files.

- **Removed:** the transient activity `0`, the timestamp, and the orientation columns documented as invalid.
- **Filled:** heart rate is forward-filled, because it is sampled at about 9 Hz against 100 Hz for the motion sensors.
- **Sampled:** 60,000 rows, stratified by activity, then split 80/20 into 48,000 training and 12,000 test rows.
- **Features:** 40 numeric sensor channels plus `subject_id` and `session_type`.

### Models

| Model | Test accuracy | Test macro-F1 |
|---|---:|---:|
| A: Decision Tree (`max_depth=4`) | 0.5503 | 0.4323 |
| B: Random Forest (100 trees, `max_depth=14`) | 0.9776 | 0.9772 |
| **C: XGBoost (120 trees, `max_depth=6`)** | **0.9965** | **0.9962** |

### What drives the predictions?

**Permutation importance** measures how much accuracy drops when one column is shuffled. `session_type` ranks first and `heart_rate` second in all three models. In the Random Forest and XGBoost, the three skin-temperature channels come next.

![Permutation importance](assets/pamap2_permutation_importance.png)

**SHAP** on XGBoost puts the same five features on top. The strongest motion-sensor channel, `chest_mag_y`, comes well behind.

![Global SHAP importance](assets/pamap2_shap_global.png)

**A single prediction shows the same pattern.** For a test row correctly classified as *walking*, the largest contributions are chest temperature (+1.56), hand temperature (+1.14) and heart rate (+1.05). Hand acceleration comes fourth (+0.87).

<details>
<summary>Show the SHAP waterfall plot</summary>

![SHAP waterfall](assets/pamap2_shap_waterfall.png)

</details>

These features can reveal *who* was recorded and *when*, not only *how they moved*. Because rows were split at random, near-identical neighbouring readings can also land in both the training and test sets. The 99.65% is therefore likely to be optimistic for a new person.

### Does the choice of importance method matter?

Yes. The Random Forest's built-in importance (MDI) ranks several acceleration channels much higher than permutation importance does.

| Feature | MDI rank | Permutation rank |
|---|---:|---:|
| `chest_acc6_z` | 6 | 28 |
| `chest_acc6_y` | 20 | 40.5 |
| `hand_acc6_x` | 12 | 31.5 |

Part of the gap comes from duplicate sensors. Each location has two accelerometers (±16g and ±6g), so when one is shuffled the model can still use the other.

### What happens outside the training range?

Heart rate was swept from 40 to 260 bpm for one row, while the training data covers 57 to 202 bpm. Above that range the tree models return a constant value, while logistic regression climbs to a *running* probability near 1. Neither is trustworthy there.

![Extrapolation test](assets/pamap2_extrapolation.png)

### How do individual features affect *running*?

- **PDP and ICE:** the average probability of *running* stays low and rises above about 140 bpm. Individual curves differ widely, which points to interactions with other features.
- **ALE:** better suited to correlated sensors (`ankle_acc16_x` and `ankle_acc6_x` have r = 0.87). It shows a small heart-rate effect that peaks near 165 bpm, and almost none for ankle acceleration where most of the data lies.

<details>
<summary>Show the PDP, ICE and ALE plots</summary>

![PDP and ICE](assets/pamap2_pdp_ice.png)

![ALE](assets/pamap2_ale.png)

</details>

---

## How to run

```bash
git clone https://github.com/PrathamSuresh/xai.git
cd xai
```

### Tabular notebook (easiest in Google Colab)

1. Open `PAMAP2_XAI_Audit.ipynb` in Colab or Jupyter.
2. Run all cells. The first cell installs the packages.

The notebook downloads PAMAP2 (about 656 MB) from the UCI repository. No GPU is needed.

### Image notebook (needs an NVIDIA GPU)

The saved run used Python 3.12.3 and TensorFlow 2.22.0 on Linux under WSL. The notebook stops if TensorFlow cannot find a GPU.

1. Install the packages:

   ```bash
   pip install "tensorflow[and-cuda]==2.22.0" numpy pandas matplotlib pillow scikit-learn scikit-image joblib lime saliency jupyter
   ```

2. Get the 12-class dataset (see [References](#references)) and save it beside the notebook as `reaimage.zip`. The layout inside the zip must be:

   ```text
   garbage_classification/
   ├── battery/
   ├── biological/
   └── ... (12 class folders containing the images)
   ```

3. Start Jupyter from the repository folder and run all cells.

Models, metrics and figures are written to `audit_notebook_results/`. If you change the dataset, move or delete that folder first, because the notebook refuses to mix new data with old models.

Both notebooks use seed 42. Results can still vary slightly with hardware and package versions.

## Limitations

**Image audit**
- Only two images were explained, so the findings about explanations do not generalise to the whole test set.
- Exact duplicates were removed, but near-duplicates and images from the same source may remain across splits.
- Training was short and used one split. Softmax scores are not calibrated probabilities.

**Tabular audit**
- The split is by row, not by person, so performance on unseen people was not measured.
- Only about 1.6% of the raw rows were used, and SHAP was computed on 600 test rows.
- Correlated sensors make permutation importance and PDP harder to interpret.

**Next steps:** test PAMAP2 with a leave-one-subject-out split and without `subject_id` and `session_type`; explain many more images per class; add near-duplicate checks, calibration and sanity checks for the saliency maps.

## Repository structure

```text
xai/
├── Garbage_XAI_Audit.ipynb   # Image audit
├── PAMAP2_XAI_Audit.ipynb    # Tabular audit
├── assets/                   # Figures used in this README
└── README.md
```

The datasets and trained models are not included.

## Team

Group 11, Department of Computer Science and Engineering (Data Science), B.M.S. College of Engineering, Bengaluru. Built for the Responsible and Explainable AI course.

- Pratham S
- Pradhyumna KA
- Kowshik M
- Muhammed Vaseem Pallikal

## References

**Datasets**
- [PAMAP2 Physical Activity Monitoring](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring), UCI Machine Learning Repository. A. Reiss and D. Stricker, "Introducing a New Benchmarked Dataset for Activity Monitoring", ISWC 2012.
- [Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification), Kaggle.

**Methods**
- Integrated Gradients: Sundararajan et al., ICML 2017
- XRAI: Kapishnikov et al., ICCV 2019
- Grad-CAM: Selvaraju et al., ICCV 2017
- LIME: Ribeiro et al., KDD 2016
- SHAP: Lundberg and Lee, NeurIPS 2017
- MDI bias: Strobl et al., BMC Bioinformatics 2007
- PDP: Friedman, Annals of Statistics 2001
- ICE: Goldstein et al., Journal of Computational and Graphical Statistics 2015
- ALE: Apley and Zhu, Journal of the Royal Statistical Society: Series B 2020
