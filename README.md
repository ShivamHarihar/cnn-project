# Pneumonia Detection from Chest X-rays (ResNet50)

A binary image classifier (Pneumonia vs Normal) built with TensorFlow/Keras using transfer learning on ResNet50.

## How it works

- **Model:** ResNet50 pre-trained on ImageNet, base layers frozen, with a custom head (Flatten, Dense 256 with ReLU, Dropout 0.5, sigmoid output).
- **Input:** 224 x 224 chest X-ray images, batch size 32, trained for up to 15 epochs.
- **Augmentation (train only):** rotation, shifts, shear, zoom and horizontal flip. Validation and test images are only rescaled.
- **Training helpers:** ModelCheckpoint and EarlyStopping.
- **Evaluation:** confusion matrix, classification report and ROC curve with AUC on a held-out test set.

## Project structure

- `medical_image_classifier.py`: data loading, model, training and evaluation in one script.

## Run it

1. Install: `pip install tensorflow scikit-learn matplotlib seaborn numpy`
2. Put a chest X-ray dataset in `data/train`, `data/val` and `data/test`, one sub-folder per class (for example the public Kaggle "Chest X-Ray Images (Pneumonia)" dataset).
3. Run: `python medical_image_classifier.py`

The trained model is saved to `saved_models/`.

## Notes

This is a learning project, not a medical device. It must not be used for diagnosis.
