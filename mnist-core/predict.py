"""
MNIST Prediction Script - Self-contained version
Uses TensorFlow's built-in MNIST dataset for testing.
Optimized for Auralis Cloud - loads/saves from ./output directory.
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


def main(num_samples=100):
    ensure_output_dir()
    
    # Load MNIST test dataset
    print("Loading MNIST test dataset...")
    (_, _), (x_test, y_test) = mnist.load_data()
    
    # Preprocess the data
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    
    # Build model and load weights
    model = get_model()
    model.summary()
    
    # Try to load weights from output directory
    weights_path = os.path.join(OUTPUT_DIR, 'model.weights.h5')
    try:
        model.load_weights(weights_path)
        print(f"Loaded weights from {weights_path}")
    except Exception as e:
        print(f"Could not load weights: {e}")
        print("Running predictions with untrained model...")
    
    # Make predictions on a subset of test data
    print(f"\nRunning predictions on {num_samples} samples...")
    x_sample = x_test[:num_samples]
    y_sample = y_test[:num_samples]
    
    predictions = model.predict(x_sample, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    
    # Calculate accuracy
    correct = np.sum(predicted_labels == y_sample)
    accuracy = correct / num_samples
    print(f"Accuracy: {accuracy:.4f} ({correct}/{num_samples})")
    
    # Save prediction results to output directory
    results = {
        'num_samples': num_samples,
        'correct': int(correct),
        'accuracy': float(accuracy),
        'predictions': predicted_labels.tolist(),
        'ground_truth': y_sample.tolist()
    }
    results_path = os.path.join(OUTPUT_DIR, 'prediction_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Prediction results saved to: {results_path}")
    
    # Show misclassified examples
    misclassified = np.where(predicted_labels != y_sample)[0]
    if len(misclassified) > 0:
        print(f"\nMisclassified samples: {len(misclassified)}")
        for idx in misclassified[:10]:  # Show first 10 errors
            print(f"  Sample {idx}: True={y_sample[idx]}, Predicted={predicted_labels[idx]}")
    else:
        print("\nAll samples classified correctly!")
    
    print(f"\n✅ All outputs saved to: {OUTPUT_DIR}")
    return accuracy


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
