"""
MNIST Training Script - Self-contained version
Downloads MNIST dataset automatically, no external data required.
Optimized for Auralis Cloud - outputs saved to ./output directory.
"""
import os
import json
import numpy as np
from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

from model import get_model

# Auralis Cloud output directory
OUTPUT_DIR = './output'


def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory ready: {OUTPUT_DIR}")


def save_training_log(history, test_accuracy, test_loss):
    """Save training metrics to a JSON file."""
    log_path = os.path.join(OUTPUT_DIR, 'training_log.json')
    training_log = {
        'epochs': len(history.history['loss']),
        'final_train_loss': float(history.history['loss'][-1]),
        'final_train_accuracy': float(history.history['accuracy'][-1]),
        'final_val_loss': float(history.history['val_loss'][-1]),
        'final_val_accuracy': float(history.history['val_accuracy'][-1]),
        'test_accuracy': float(test_accuracy),
        'test_loss': float(test_loss),
        'history': {
            'loss': [float(x) for x in history.history['loss']],
            'accuracy': [float(x) for x in history.history['accuracy']],
            'val_loss': [float(x) for x in history.history['val_loss']],
            'val_accuracy': [float(x) for x in history.history['val_accuracy']]
        }
    }
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)
    print(f"Training log saved to: {log_path}")


def main(epochs=1, batch_size=128):
    # Ensure output directory exists
    ensure_output_dir()
    
    # Download and load MNIST dataset (automatic, no external files needed)
    print("Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # Use subset of data for faster training (~1 minute total)
    train_samples = 10000  # Use 10k instead of 60k for speed
    x_train = x_train[:train_samples]
    y_train = y_train[:train_samples]
    
    # Preprocess the data
    # Reshape to add channel dimension and normalize to [0, 1]
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    
    # Convert labels to categorical (one-hot encoding)
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)
    
    print(f"Training samples: {len(x_train)}")
    print(f"Test samples: {len(x_test)}")
    
    # Build and compile model
    model = get_model()
    model.summary()
    
    # Train the model
    print("\nStarting training...")
    history = model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_test, y_test),
        verbose=1
    )
    
    # Evaluate the model
    print("\nEvaluating model...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")
    
    # Save the model weights to output directory (Keras 3 requires .weights.h5)
    weights_path = os.path.join(OUTPUT_DIR, 'model.weights.h5')
    model.save_weights(weights_path)
    print(f"\nModel weights saved to: {weights_path}")
    
    # Also save the full model to output directory
    model_path = os.path.join(OUTPUT_DIR, 'mnist_model.keras')
    model.save(model_path)
    print(f"Full model saved to: {model_path}")
    
    # Save training log
    save_training_log(history, test_accuracy, test_loss)
    
    print(f"\n✅ All outputs saved to: {OUTPUT_DIR}")
    return history


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        # Handle errors gracefully - save error log to output directory
        import traceback
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        error_log_path = os.path.join(OUTPUT_DIR, 'error.log')
        with open(error_log_path, 'w') as f:
            f.write(f"Error: {str(e)}\n\n")
            f.write("Traceback:\n")
            f.write(traceback.format_exc())
        print(f"❌ Error occurred. Error log saved to: {error_log_path}")
        raise
