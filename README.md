# MNIST Training Example for Auralis Cloud

<p align="center">
  <img src="https://img.shields.io/badge/Auralis%20Cloud-Ready-blueviolet?style=for-the-badge" alt="Auralis Cloud Ready">
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python" alt="Python 3.10">
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker" alt="Docker">
</p>

<p align="center">
  <b>A complete, working example of an AI training job for <a href="https://auraliscloud.xyz">Auralis Cloud</a></b>
</p>

---

This repository demonstrates how to structure and submit compute jobs to Auralis Cloud. It trains a CNN on the MNIST handwritten digit dataset and produces model weights you can download after completion.

## 📚 Documentation

For complete documentation on submitting jobs to Auralis Cloud, see:
- **[Submitting Jobs Guide](https://docs.auraliscloud.xyz/submitting-jobs)**
- **[Getting Started](https://docs.auraliscloud.xyz/getting-started)**

## 📁 Project Structure

```
mnist-docker-master/
├── Dockerfile              # ← Required for Auralis Cloud
├── README.md
├── .gitignore
└── mnist-learning/
    ├── model.py            # CNN model definition
    ├── train.py            # Training script (entry point)
    └── predict.py          # Prediction script
```

> **Important**: Every Auralis Cloud project must have a `Dockerfile` at the root.

## 📤 The Output Directory

Auralis Cloud collects files from the `./output` directory. Your code **must** save all results there:

```python
# ✅ Correct - files will be collected by Auralis Cloud
model.save('./output/model.keras')
results.to_csv('./output/results.csv')

# ❌ Wrong - files won't be collected
model.save('./model.keras')
results.to_csv('./results.csv')
```

This example automatically saves to `./output`:
| File | Description |
|------|-------------|
| `model.weights.h5` | Trained model weights |
| `mnist_model.keras` | Full Keras model |
| `training_log.json` | Training metrics & history |
| `error.log` | Error details (only if job fails) |

## 🚀 Submitting to Auralis Cloud

### Step 1: Download or Clone This Repo

```bash
git clone https://github.com/YOUR_USERNAME/mnist-auralis-example.git
cd mnist-auralis-example
```

### Step 2: Zip the Project

```bash
zip -r mnist-project.zip . -x "*.git*" -x "output/*"
```

### Step 3: Submit via Dashboard

1. Go to **[Dashboard → Submit](https://auraliscloud.xyz/dashboard/submit)**
2. **Select Platform:**
   - `AMD64` - Intel/AMD processors (most common)
   - `ARM64` - Apple Silicon, AWS Graviton
3. **Set max runtime:** 1-2 hours
4. **Upload** your `.zip` file
5. Click **Deploy Job**

### Step 4: Monitor & Download

1. Go to **Dashboard → Jobs** to track status
2. Status flow: `PENDING` → `RUNNING` → `COMPLETED`
3. Click the ⋮ menu to download outputs when ready

## 🧪 Test Locally First

Always test your Docker build before submitting:

```bash
# Build the image
docker build -t mnist-auralis .

# Run training (outputs saved to ./output)
docker run -v $(pwd)/output:/app/output mnist-auralis

# Verify outputs
ls -la output/
cat output/training_log.json
```

If it works locally, it will work on Auralis Cloud!

## 🐳 Dockerfile Explained

```dockerfile
# Use slim base image for faster builds (supports AMD64 & ARM64)
FROM python:3.10-slim

# Install dependencies
RUN pip install tensorflow keras pillow

# Copy your project code
COPY . /app
WORKDIR /app

# Create output directory (required!)
RUN mkdir -p /app/output

# Run your training script
CMD ["python3", "mnist-learning/train.py"]
```

### Best Practices

- ✅ Use `-slim` base images for smaller builds
- ✅ Create the output directory in Dockerfile
- ✅ Add error handling to save error logs
- ✅ Test locally before submitting

## 🧠 Model Architecture

Simple but effective CNN for MNIST:

```
Conv2D(32) → ReLU → Conv2D(64) → ReLU → Conv2D(96) → ReLU
    ↓
Flatten → Dense(32) → ReLU → Dropout(0.5) → Dense(10) → Softmax
```

- **Input**: 28×28 grayscale images
- **Output**: 10 classes (digits 0-9)
- **Expected accuracy**: ~95%+ on test set

## ⚙️ Configuration

You can modify training parameters in `mnist-learning/train.py`:

```python
def main(epochs=1, batch_size=128):  # Adjust these values
    train_samples = 10000  # Use more samples for better accuracy
    ...
```

## 🤝 Contributing

Found an issue or want to improve this example? Contributions are welcome!

1. Fork this repository
2. Create a feature branch
3. Submit a pull request

## 📄 License

This example is provided under the MIT License. Feel free to use it as a starting point for your own Auralis Cloud projects.

---

<p align="center">
  <b>Ready to run AI workloads on distributed compute?</b><br>
  <a href="https://auraliscloud.xyz">Get started with Auralis Cloud →</a>
</p>
