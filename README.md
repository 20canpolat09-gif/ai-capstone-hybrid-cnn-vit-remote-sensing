# Geospatial Land Classification: Hybrid CNN & Vision Transformer (Keras & PyTorch)

An end-to-end deep learning pipeline for classifying **agricultural vs. non-agricultural land** from satellite and geospatial imagery. Built as an AI Capstone Project, this repository benchmarks memory-efficient data pipelines, standard Convolutional Neural Networks (CNNs), and Hybrid CNN–Vision Transformer (ViT) architectures across both **Keras (TensorFlow)** and **PyTorch**.

---

## 🎯 Project Objectives
* **Scalable Data Pipelines:** Compare memory-based vs. generator-based loading, implementing image augmentation, caching, and prefetching for large-scale geospatial datasets.
* **Cross-Framework CNN Modeling:** Build, train, and evaluate binary image classifiers in both Keras and PyTorch.
* **Hybrid CNN-ViT Architecture:** Extract spatial feature maps from CNN backbones and feed them into Vision Transformers (ViT) to capture both local textures and global spatial context.
* **Comprehensive Evaluation:** Benchmark models using Accuracy, Precision, Recall, F1-Score, and ROC-AUC curves.

---

## 📂 Repository Structure

### Module 1: High-Performance Data Loading & Augmentation
* `01_memory_vs_generator_loading.ipynb` — Benchmarking RAM usage and throughput between in-memory arrays and custom/built-in data generators.
* `02_data_loading_augmentation_keras.ipynb` — Scalable `tf.data` / Keras pipelines with on-the-fly augmentation, caching, and prefetching.
* `03_data_loading_augmentation_pytorch.ipynb` — Custom PyTorch `Dataset` and `DataLoader` implementations with `torchvision.transforms`.

### Module 2: CNN Classification & Framework Comparison
* `04_train_evaluate_cnn_keras.ipynb` — Training and evaluating a CNN land classifier in Keras.
* `05_train_evaluate_cnn_pytorch.ipynb` — Implementing and testing an equivalent CNN architecture in PyTorch.
* `06_comparative_analysis_keras_pytorch.ipynb` — Side-by-side comparison of training efficiency, inference speed, and classification metrics across frameworks.

### Module 3: Vision Transformers & Hybrid Integration
* `07_vision_transformers_keras.ipynb` — Implementing patch embeddings, multi-head self-attention, and ViT classification in Keras.
* `08_vision_transformers_pytorch.ipynb` — Building and training a Vision Transformer model in PyTorch.
* `09_cnn_transformer_integration_evaluation.ipynb` — Extracting CNN feature maps as input tokens for ViT (Hybrid CNN-ViT) and evaluating final performance via ROC curves and F1-scores.

---

## 🛠️ Tech Stack
* **Frameworks:** TensorFlow / Keras, PyTorch, Torchvision
* **Data & Metrics:** NumPy, Pandas, Scikit-Learn (ROC-AUC, Precision, Recall, F1)
* **Visualization:** Matplotlib, Seaborn
* **Environment:** JupyterLab

