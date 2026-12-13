# SkyClean

Classical-ML system that makes astronomical images cleaner and their labels more reliable.
No deep learning and no pretrained models: everything is trained from scratch with scikit-learn.

## Run order

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python main.py` | Full experiments: Goal 1 (image correction), Goal 2 (label correction), the link between them. 3 random seeds. Writes `results_summary.txt` and the charts. | over 6 min |
| 2 | `python compare_models.py` | Decision Tree, Random Forest, Gradient Boosting, SVM, PCA+SVM, Logistic Regression and MLP on the same data. Writes `model_comparison.txt/.png`. | ~6 min |
| 3 | `python audit_dataset.py` | Looks for real wrong labels in the dataset (nothing injected). Writes `dataset_audit.txt/.csv` and `audit_<class>.png` for manual review. | not measured |
| 4 | `python train_final.py` | Tests whether blurred training copies help, trains the final models on all images and saves `models/skyclean.joblib`. | a few minutes |
| 5 | `python predict.py picture.jpg --label star` | Uses the saved models on a new image. | seconds |

Needs `skyclean_small.npz` (2000 SpaceNet images, 128x128) in the same folder.
Packages: numpy scipy scikit-learn scikit-image pillow joblib matplotlib

## Image damage it handles

| Damage | Repair |
|---|---|
| Gaussian blur | unsharp masking |
| Gaussian noise | non-local means denoising |
| Missing blocks / dead pixels | biharmonic inpainting |
| Salt and pepper noise | local median on the bad pixels only |
| Motion blur | detected only (sharpening made it worse in a synthetic test) |

Retrain with `train_final.py` after changing the code, so the saved model knows all these types.

## Limitations

- Only these damage types are learned, and one is chosen per image.
- Images are resized to 128x128 first, which can hide a slight blur in a large photo.
- Strong denoising can remove faint stars.
- Object classification is about 70% accurate on clean dataset images, so treat label
  suggestions as something for a person to review.

## Model choice

Random Forest is used everywhere. Mean over 3 seeds:

| Model | Test accuracy | Error-finding AUC | Time per seed |
|---|---|---|---|
| Random Forest | 0.695 | 0.893 | 15 s |
| Gradient Boosting | 0.711 | 0.884 | 65 s |

Gradient Boosting classifies slightly better, but Random Forest is better at finding wrong
labels and is about 4 times faster.

## Using it on new images

    python predict.py picture.jpg                    # quality check, repair, object prediction
    python predict.py picture.jpg --label star       # also checks the label you give it
    python predict.py my_images --folder-labels      # folder name = given label, writes a csv

The final model was trained on all 2000 images, so do not use those to judge label checking.
For the dataset itself, use `audit_dataset.py`.