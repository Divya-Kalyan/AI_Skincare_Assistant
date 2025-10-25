"""
Training script for CNN-based skin condition classifier.
Adjusted to use the real API of EnhancedSkinCNNTrainer.
"""

import sys
from pathlib import Path
import argparse
import numpy as np
import logging
import tensorflow as tf

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from preprocessing.face_processor import FaceProcessor
from dataset.dataset_manager import FitzpatrickDatasetManager
from enhanced_model_trainer import EnhancedSkinCNNTrainer  # The class you already have

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def preprocess_images(face_processor, image_paths, labels, augment=False):
    """Preprocess images using FaceProcessor; handle failures gracefully."""
    X, y = [], []
    failed = []
    for img_path, label in zip(image_paths, labels):
        try:
            result = face_processor.process_image(img_path, augment=augment)
            if result.get("success"):
                X.append(result["cnn_input"])
                y.append(label)
            else:
                failed.append(img_path)
        except Exception:
            failed.append(img_path)
    if failed:
        logger.info(f"Failed images (first 5): {failed[:5]}")
    if len(X) == 0:
        return np.empty((0,)), np.empty((0,))
    X = np.stack(X).astype(np.float32)  # shape: (N, H, W, C)
    y = np.array(y, dtype=np.int32)
    return X, y

def simple_evaluate(model, X, y_int):
    """Simple evaluation: compute accuracy and top-3 accuracy."""
    if X.size == 0:
        return {"test_accuracy": 0.0, "top3_accuracy": 0.0, "num": 0}
    preds = model.predict(X, verbose=0)
    pred_int = np.argmax(preds, axis=1)
    acc = (pred_int == y_int).mean()
    # top-3
    top3 = np.argsort(preds, axis=1)[:, -3:]
    top3_hit = np.any(top3 == y_int.reshape(-1, 1), axis=1).mean()
    return {"test_accuracy": float(acc), "top3_accuracy": float(top3_hit), "num": len(y_int)}

def to_one_hot(y_int, num_classes):
    if y_int.size == 0:
        return np.empty((0, num_classes))
    return tf.keras.utils.to_categorical(y_int, num_classes=num_classes)

def main():
    parser = argparse.ArgumentParser(description="Train AI Skincare CNN Classifier")
    parser.add_argument("--architecture", default="mobilenetv2",
                        choices=["mobilenetv2", "efficientnet", "custom_cnn", "resnet50"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--setup-only", action="store_true")
    args = parser.parse_args()

    print("🎯 AI Skincare CNN Classifier Training")
    print("=" * 50)

    try:
        # Initialize dataset and processor
        dataset_manager = FitzpatrickDatasetManager()
        face_processor = FaceProcessor(target_size=(224, 224))
        classifier = EnhancedSkinCNNTrainer(input_shape=(224, 224, 3))

        # Load dataset (this method in your dataset_manager returns organized folder structure info)
        dataset_info = dataset_manager.load_dataset()
        if args.setup_only:
            print("✅ Dataset setup complete!")
            return 0

        # Preprocess images
        X_train, y_train_int = preprocess_images(face_processor,
                                                 dataset_info["train"]["images"],
                                                 dataset_info["train"]["labels"],
                                                 augment=not args.no_augmentation)
        X_val, y_val_int = preprocess_images(face_processor,
                                             dataset_info["val"]["images"],
                                             dataset_info["val"]["labels"])
        X_test, y_test_int = preprocess_images(face_processor,
                                               dataset_info["test"]["images"],
                                               dataset_info["test"]["labels"])

        # Basic checks
        if X_train.size == 0 or X_val.size == 0:
            raise ValueError("No valid training or validation data after preprocessing")

        # Convert integer labels to one-hot as EnhancedSkinCNNTrainer expects categorical labels
        num_classes = classifier.num_classes
        y_train = to_one_hot(y_train_int, num_classes)
        y_val = to_one_hot(y_val_int, num_classes)
        y_test = to_one_hot(y_test_int, num_classes)

        # Optional batch augmentation via classifier's method
        if not args.no_augmentation:
            try:
                X_train, y_train = classifier.augment_batch(X_train, y_train)
            except Exception as e:
                logger.warning(f"augment_batch failed, continuing without it: {e}")

        # Build model using the trainer's provided architecture method
        # EnhancedSkinCNNTrainer provides build_enhanced_model(); use that and set trainer.model
        model = classifier.build_enhanced_model()
        classifier.model = model  # make sure trainer.model is set

        # Compile/prepare trainer (trainer.compile_model will be called inside train_model)
        # Train using the trainer.train_model API (signature: X_train, y_train, X_val, y_val)
        history = classifier.train_model(X_train, y_train, X_val, y_val, epochs=args.epochs, batch_size=32,
                                         model_save_path="enhanced_skin_model.h5")

        # Evaluate on test set (simple evaluation helper)
        eval_stats = simple_evaluate(classifier.model, X_test, y_test_int)

        # Save model and model info (use trainer.save_model_info)
        try:
            classifier.model.save("enhanced_skin_model.h5")
            classifier.save_model_info("enhanced_skin_model.h5")
        except Exception as e:
            logger.warning(f"Could not save model with trainer convenience functions: {e}")

        print("✅ Training completed!")
        print(f"Test accuracy: {eval_stats['test_accuracy']:.4f}, Top-3: {eval_stats['top3_accuracy']:.4f}, N: {eval_stats['num']}")

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        print(f"❌ Training failed: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
