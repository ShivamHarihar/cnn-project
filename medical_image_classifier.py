import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50 # Using ResNet50 as the primary example
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# --- Configuration ---
DATA_DIR = 'data' # Relative path to your dataset
SAVED_MODELS_DIR = 'saved_models' # Directory to save trained models
MODEL_FILENAME = 'resnet50_pneumonia_classifier.h5' # Filename for the saved model
IMAGE_SIZE = (224, 224) # Standard input size for ResNet
BATCH_SIZE = 32
EPOCHS = 15 # You can adjust this based on your training
NUM_CLASSES = 1 # For binary classification (Pneumonia vs. Normal)

# Ensure the saved_models directory exists
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

# --- 1. Data Loading and Preprocessing with Augmentation ---
print("--- Setting up Data Generators ---")

train_dir = os.path.join(DATA_DIR, 'train')
val_dir = os.path.join(DATA_DIR, 'val')
test_dir = os.path.join(DATA_DIR, 'test')

# Data Augmentation for Training
train_datagen = ImageDataGenerator(
    rescale=1./255,             # Normalize pixel values to [0, 1]
    rotation_range=20,          # Random rotations up to 20 degrees
    width_shift_range=0.1,      # Random horizontal shifts
    height_shift_range=0.1,     # Random vertical shifts
    shear_range=0.1,            # Shear transformations
    zoom_range=0.1,             # Random zoom
    horizontal_flip=True,       # Random horizontal flips
    fill_mode='nearest'         # Strategy for filling in new pixels created by transformations
)

# Only normalization for Validation and Test sets (no augmentation)
val_test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary' # 'binary' for 2 classes, 'categorical' for >2 classes
)

validation_generator = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# For the test set, we keep shuffle=False to ensure labels and predictions align
test_generator = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False # Crucial for accurate evaluation metrics later
)

class_names = list(train_generator.class_indices.keys())
print("Detected Class Names:", class_names)
print(f"Number of training samples: {train_generator.samples}")
print(f"Number of validation samples: {validation_generator.samples}")
print(f"Number of test samples: {test_generator.samples}")

# --- 2. Model Design (ResNet50 with Transfer Learning) ---
print("\n--- Building ResNet50 Model ---")

def build_resnet_model(input_shape, num_classes):
    # Load pre-trained ResNet50 model without its top (classification) layer
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)

    # Freeze the layers of the base model so they are not trained
    # This keeps the powerful pre-trained features intact
    for layer in base_model.layers:
        layer.trainable = False

    # Add custom classification layers on top of the frozen base model
    x = Flatten()(base_model.output) # Flatten the output of the convolutional base
    x = Dense(256, activation='relu')(x) # A dense layer with ReLU activation
    x = Dropout(0.5)(x) # Dropout for regularization to prevent overfitting
    # Output layer: sigmoid for binary classification (probability between 0 and 1)
    output = Dense(num_classes, activation='sigmoid' if num_classes == 1 else 'softmax')(x)

    model = Model(inputs=base_model.input, outputs=output)
    return model

model = build_resnet_model(IMAGE_SIZE + (3,), NUM_CLASSES)
model.summary()

# --- 3. Model Compilation ---
print("\n--- Compiling Model ---")
model.compile(
    optimizer='adam', # Adam optimizer is a good general choice
    loss='binary_crossentropy', # Appropriate loss function for binary classification
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name='precision'), # Custom metrics for better evaluation
        tf.keras.metrics.Recall(name='recall')
    ]
)

# --- 4. Model Training ---
print("\n--- Training Model ---")

# Callbacks for better training management
# ModelCheckpoint: Saves the best model based on validation accuracy
checkpoint_filepath = os.path.join(SAVED_MODELS_DIR, MODEL_FILENAME)
model_checkpoint = ModelCheckpoint(
    filepath=checkpoint_filepath,
    monitor='val_accuracy', # Monitor validation accuracy
    save_best_only=True,    # Save only the best model
    mode='max',             # 'max' because we want to maximize accuracy
    verbose=1
)

# EarlyStopping: Stops training if validation loss doesn't improve for 'patience' epochs
early_stopping = EarlyStopping(
    monitor='val_loss', # Monitor validation loss
    patience=5,         # Number of epochs with no improvement after which training will be stopped
    restore_best_weights=True, # Restores model weights from the epoch with the best value of the monitored quantity.
    verbose=1
)

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator,
    callbacks=[model_checkpoint, early_stopping]
)

# --- 5. Model Evaluation ---
print("\n--- Evaluating Model on Test Set ---")

# Load the best model saved during training for final evaluation
try:
    best_model = tf.keras.models.load_model(checkpoint_filepath)
    print(f"Loaded best model from {checkpoint_filepath}")
except Exception as e:
    print(f"Could not load best model, using the last trained model. Error: {e}")
    best_model = model

loss, accuracy, precision, recall = best_model.evaluate(test_generator)

print(f"\nTest Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test Precision: {precision:.4f}")
print(f"Test Recall: {recall:.4f}")

# Generate predictions for the test set
test_labels = test_generator.classes # True labels
predictions = best_model.predict(test_generator)
# Convert probabilities to binary predictions (0 or 1) using a threshold of 0.5
predicted_classes = (predictions > 0.5).astype(int).flatten()

# Confusion Matrix
cm = confusion_matrix(test_labels, predicted_classes)
print("\nConfusion Matrix:")
print(cm)

# Classification Report (includes precision, recall, f1-score for each class)
print("\nClassification Report:")
print(classification_report(test_labels, predicted_classes, target_names=class_names))

# --- 6. Visualization of Results ---
print("\n--- Generating Plots ---")

# Plot training history (accuracy and loss)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot Confusion Matrix
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# Plot ROC Curve
fpr, tpr, thresholds = roc_curve(test_labels, predictions)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()

print("\n--- Project Finished ---")