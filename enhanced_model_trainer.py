"""
Enhanced CNN Model Trainer for skin condition classification.
Includes data augmentation, class balancing, attention mechanism, and training utilities.
"""

import tensorflow as tf
from tensorflow import keras
from keras import layers
import numpy as np
import json
import logging
from sklearn.utils.class_weight import compute_class_weight
import albumentations as A

logger = logging.getLogger(__name__)

class EnhancedSkinCNNTrainer:
    """Enhanced CNN trainer with advanced augmentation and class balancing."""

    def __init__(self, input_shape=(224, 224, 3)):
        self.input_shape = input_shape
        self.model = None
        self.class_names = [
            'normal_skin', 'acne', 'blemish', 'wrinkles', 'dark_spots',
            'texture_irregularities', 'oily_skin', 'dry_skin', 'sensitive_skin'
        ]
        self.num_classes = len(self.class_names)
        self.augmentation_pipeline = self._create_augmentation_pipeline()

    def _create_augmentation_pipeline(self):
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.3),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.1, 0.1),
                rotate=(-10, 10),
                shear=(-5, 5),
                p=0.3
            ),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3),
            A.CLAHE(clip_limit=2.0, p=0.3),
            A.RandomGamma(gamma_limit=(80, 120), p=0.2),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            A.OneOf([
                A.MotionBlur(blur_limit=3, p=0.3),
                A.MedianBlur(blur_limit=3, p=0.3),
                A.GaussianBlur(blur_limit=3, p=0.3)
            ], p=0.2),
            A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_lower=1, num_shadows_upper=2, p=0.2),
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.1)
        ])

    def build_enhanced_model(self):
        inputs = keras.Input(shape=self.input_shape)
        x = inputs

        # Block 1
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Block 2
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Block 3
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # Block 4
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)

        #attention = self._add_attention_layer(x)
        #x = layers.multiply([x, attention])

        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.3)(x)

        x = layers.GlobalAveragePooling2D()(x)

        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)

        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)

        outputs = layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)

        model = keras.Model(inputs, outputs, name='enhanced_skin_classifier')
        return model

    def _add_attention_layer(self, feature_maps):
        
        # Channel Attention
        channel_avg = layers.GlobalAveragePooling2D()(feature_maps)
        channel_max = layers.GlobalMaxPooling2D()(feature_maps)
        channel_avg = layers.Reshape((1, 1, feature_maps.shape[-1]))(channel_avg)
        channel_max = layers.Reshape((1, 1, feature_maps.shape[-1]))(channel_max)
        channel_attention = layers.Add()([channel_avg, channel_max])
        channel_attention = layers.Conv2D(feature_maps.shape[-1] // 8, 1, activation='relu')(channel_attention)
        channel_attention = layers.Conv2D(feature_maps.shape[-1], 1, activation='sigmoid')(channel_attention)
        
        # Spatial Attention — ✅ fixed here
        spatial_avg = layers.Lambda(lambda x: tf.reduce_mean(x, axis=-1, keepdims=True))(feature_maps)
        spatial_max = layers.Lambda(lambda x: tf.reduce_max(x, axis=-1, keepdims=True))(feature_maps)
        spatial_concat = layers.Concatenate(axis=-1)([spatial_avg, spatial_max])
        spatial_attention = layers.Conv2D(1, 7, padding='same', activation='sigmoid')(spatial_concat)
        spatial_attention = layers.Lambda(
            lambda x: tf.tile(x, [1, 1, 1, tf.shape(feature_maps)[-1]])
        )(spatial_attention)
        
        attention = layers.Multiply()([channel_attention, spatial_attention])
        return attention
        

    def compute_class_weights(self, y_train):
        unique_classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=unique_classes, y=y_train)
        class_weight_dict = dict(zip(unique_classes, class_weights))
        logger.info("Computed class weights:")
        for class_idx, weight in class_weight_dict.items():
            class_name = self.class_names[class_idx] if class_idx < len(self.class_names) else f"class_{class_idx}"
            logger.info(f"  {class_name}: {weight:.3f}")
        return class_weight_dict

    def create_weighted_loss(self, class_weights):
        def weighted_categorical_crossentropy(y_true, y_pred):
            weights = tf.constant([class_weights.get(i, 1.0) for i in range(self.num_classes)])
            class_indices = tf.argmax(y_true, axis=-1)
            sample_weights = tf.gather(weights, class_indices)
            cce = keras.losses.categorical_crossentropy(y_true, y_pred)
            return cce * sample_weights
        return weighted_categorical_crossentropy

    def compile_model(self, class_weights=None):
        loss = self.create_weighted_loss(class_weights) if class_weights else 'categorical_crossentropy'
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=loss,
            metrics=[
                'accuracy',
                keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')
            ]
        )

    def create_callbacks(self, model_save_path):
        return [
            keras.callbacks.ModelCheckpoint(model_save_path, monitor='val_accuracy', save_best_only=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1),
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
            keras.callbacks.TensorBoard(log_dir='logs/enhanced_skin_model', histogram_freq=1)
        ]

    def augment_batch(self, images, labels):
        augmented_images = []
        for image in images:
            image = image.astype(np.uint8)
            augmented = self.augmentation_pipeline(image=image)['image']
            augmented = augmented.astype(np.float32) / 255.0
            augmented_images.append(augmented)
        return np.array(augmented_images), labels

    def train_model(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, model_save_path='enhanced_skin_model.h5'):
        self.model = self.build_enhanced_model()
        y_train_classes = np.argmax(y_train, axis=1)
        class_weights = self.compute_class_weights(y_train_classes)
        self.compile_model(class_weights)
        self.model.summary()
        callbacks = self.create_callbacks(model_save_path)

        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        return history

    def predict_with_confidence(self, image):
        if self.model is None:
            self.model = keras.models.load_model("enhanced_skin_model.h5", compile=False)
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        predictions = self.model.predict(image, verbose=0)[0]
        idx = np.argmax(predictions)
        return self.class_names[idx], float(predictions[idx]), {self.class_names[i]: float(predictions[i]) for i in range(self.num_classes)}

    def save_model_info(self, save_path):
        model_info = {
            'class_names': self.class_names,
            'num_classes': self.num_classes,
            'input_shape': self.input_shape,
            'model_architecture': 'Enhanced CNN with Attention'
        }
        info_path = save_path.replace('.h5', '_info.json')
        with open(info_path, 'w') as f:
            json.dump(model_info, f, indent=2)
        logger.info(f"Model info saved to: {info_path}")
