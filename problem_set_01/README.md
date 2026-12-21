# Problem Set 01: Chest X-Ray Pneumonia Classification

## 1. Problem
Build a convolutional neural network (CNN) that looks at a paediatric chest X-ray (anterior-posterior view) and classifies it as **Normal** or **Pneumonia**.

## 2. Dataset
The dataset was provided by the instructor as a zip file with three folders (`train`, `val`, `test`), each containing `NORMAL` and `PNEUMONIA` subfolders. It has 5,863 JPEG images from children aged 1 to 5.

| Folder | Normal | Pneumonia | Total |
|---|---|---|---|
| train | 1,341 | 3,875 | 5,216 |
| val | 8 | 8 | 16 |
| test | 234 | 390 | 624 |

The dataset is **not** included in this repository because of its size. To run the notebook, place the extracted `chest_xray` folder in the path used in the notebook (or change the `base` path).

## 3. Approach

**Exploration.** I counted images per class and viewed samples. The images have different sizes (roughly 800 to 1,800 pixels), so they have to be resized. The data is imbalanced: about 3 Pneumonia images for every 1 Normal image.

**Validation split.** The provided `val` folder has only 16 images. One wrong prediction would change the score by about 6%, which is too noisy for early stopping and learning-rate decisions. I therefore did not use it, and split the `train` folder 80/20 (4,173 training and 1,043 validation images, with a fixed seed). The `test` folder was kept untouched until the final evaluation.

**Class imbalance.** I used balanced class weights (Normal about 1.91, Pneumonia about 0.68), so mistakes on the rarer Normal class count more during training. Because accuracy alone is misleading on imbalanced data, I also report precision, recall, F1 and ROC-AUC. In a medical setting, missing a sick child (false negative) is worse than a false alarm, so Pneumonia recall is closely watched.

**Augmentation.** Random rotation and zoom were applied on training data only.

**Training setup.** Adam optimizer, binary cross-entropy loss, and callbacks: EarlyStopping (restores the best weights by validation loss), ReduceLROnPlateau, and ModelCheckpoint.

## 4. Models

### Model 1: Custom CNN (150x150, grayscale)
- 4 convolutional blocks (32, 64, 128, 256 filters), each with BatchNormalization and MaxPooling
- Global average pooling, a dense layer (128), dropout (0.5), sigmoid output

### Model 2: DenseNet121 transfer learning (224x224, RGB)
- DenseNet121 pretrained on ImageNet, base frozen
- New head: global average pooling, dropout (0.4), sigmoid output
- The base is run with `training=False` so its BatchNormalization layers stay stable

I moved to Model 2 because Model 1 did poorly on the test set (see below).

## 5. Results (test set, 624 images)

| Metric | Model 1 (cut-off 0.5) | Model 1 (cut-off 0.859) | Model 2 DenseNet121 (cut-off 0.5) |
|---|---|---|---|
| Accuracy | 0.73 | 0.80 | **0.87** |
| Normal recall | 0.29 | 0.47 | **0.74** |
| Pneumonia recall | 1.00 | 0.99 | 0.95 |
| ROC-AUC | 0.945 | 0.945 | **0.956** |

The cut-off of 0.859 for Model 1 was chosen using the validation set, not the test set, to avoid data leakage.

**Model 2 confusion matrix**

| | Predicted Normal | Predicted Pneumonia |
|---|---|---|
| Actual Normal | 173 | 61 |
| Actual Pneumonia | 18 | 372 |

Add your screenshots here:
- `images/learning_curves_model2.png`
- `images/confusion_matrix_model2.png`

## 6. Findings
- **Model 1 was unstable.** Its validation accuracy dropped sharply in some epochs (for example epochs 8, 10 and 16) even though training accuracy kept improving. On the test set it labelled most images as Pneumonia (Normal recall only 0.29). The high ROC-AUC (0.945) showed it could rank the classes, but the default 0.5 cut-off was badly placed. Moving the cut-off helped (accuracy 0.80) but was only a patch.
- **Model 2 trained smoothly** and gave the best result: 87% test accuracy, 372 of 390 Pneumonia cases caught, and 61 false alarms (half of Model 1's 123).
- **Cut-off trade-off.** A lower cut-off would catch more Pneumonia cases at the cost of more false alarms. Since missed cases are more serious in healthcare, this is worth considering.

## 7. Limitations
- Class imbalance in the training data
- The provided `val` folder was too small to use
- Test images appear to differ somewhat from training images, which lowers test performance
- All images come from a single hospital
- This is a learning project, not a clinical tool

## 8. Possible improvements
- Fine-tune the top DenseNet layers with a very small learning rate
- Tune the decision cut-off on validation data
- Add Grad-CAM to check that the model focuses on the lungs

## 9. How to run
1. Open `cnn-chest-xray-classifier.ipynb` in Google Colab with a GPU (Runtime, Change runtime type, T4 GPU).
2. Provide the dataset (upload the zip or mount your own storage) and set the `base` path to the folder containing `train`, `val` and `test`.
3. Run all cells from top to bottom.

Requirements: Python 3, TensorFlow/Keras, scikit-learn, NumPy, Matplotlib, Seaborn, Pillow.
