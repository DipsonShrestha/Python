# Module 6: Deep Learning - Homework Assignments

## Homework Set 1: Neural Network Basics

### Problem 1.1 (Medium): Sequential Model
Build a simple sequential model.

**Requirements:**
- Create dataset (or use sample)
- Build 3-layer dense network
- Compile with appropriate loss and optimizer
- Train model
- Evaluate on test data

### Problem 1.2 (Medium): Activation Functions
Compare different activation functions.

**Requirements:**
- Create models with: ReLU, sigmoid, tanh
- Compare training curves
- Compare final performance
- Analyze when to use each

### Problem 1.3 (Hard): Optimization Techniques
Compare optimizers.

**Requirements:**
- Use SGD, Adam, RMSprop
- Train models with each
- Compare convergence speed
- Compare final accuracy
- Analyze learning rate effects

---

## Homework Set 2: Image Classification

### Problem 2.1 (Medium): MNIST Digit Recognition
Classify handwritten digits.

**Requirements:**
- Load MNIST dataset
- Preprocess data
- Build CNN model
- Train and evaluate
- Make predictions on new images
- Visualize learned filters

### Problem 2.2 (Hard): CIFAR-10 Classification
Classify colored images.

**Requirements:**
- Load CIFAR-10 dataset
- Apply data augmentation
- Build deep CNN
- Train with callbacks
- Use early stopping
- Evaluate performance

### Problem 2.3 (Hard): Transfer Learning
Use pre-trained models.

**Requirements:**
- Load pre-trained model (VGG, ResNet)
- Fine-tune on new dataset
- Compare with training from scratch
- Evaluate transfer learning benefits

---

## Homework Set 3: Sequence Models

### Problem 3.1 (Medium): Time Series Prediction
Predict sequences.

**Requirements:**
- Create time series dataset
- Build LSTM model
- Train and evaluate
- Make multi-step predictions
- Compare with baseline

### Problem 3.2 (Hard): Text Generation
Generate text sequences.

**Requirements:**
- Load text data
- Build character-level model
- Train on text
- Generate new text
- Analyze generated output

### Problem 3.3 (Hard): Sequence-to-Sequence
Implement seq2seq model.

**Requirements:**
- Encoder-decoder architecture
- Attention mechanism (optional)
- Train on sequence task
- Evaluate predictions

---

## Homework Set 4: Training Techniques

### Problem 4.1 (Medium): Regularization
Prevent overfitting.

**Requirements:**
- Build model without regularization
- Add dropout and L2 regularization
- Compare training curves
- Compare final performance
- Analyze bias-variance tradeoff

### Problem 4.2 (Medium): Batch Normalization
Improve training.

**Requirements:**
- Build model with/without batch normalization
- Compare training speed
- Compare performance
- Visualize impact on convergence

### Problem 4.3 (Hard): Learning Rate Scheduling
Adjust learning rate dynamically.

**Requirements:**
- Implement learning rate callbacks
- Compare fixed vs dynamic rates
- Analyze convergence behavior
- Find optimal schedule

---

## Homework Set 5: Real-World Projects

### Project 1: Fashion MNIST Classification
**Requirements:**
- Load Fashion MNIST
- Build CNN model
- Achieve 90%+ accuracy
- Visualize predictions
- Analyze common mistakes

### Project 2: Stock Price Prediction
**Requirements:**
- Load stock data
- Create sequences
- Build LSTM model
- Predict future prices
- Evaluate with appropriate metrics

### Project 3: Sentiment Analysis
**Requirements:**
- Load text sentiment data
- Build embedding layer
- Add LSTM/GRU layers
- Train classifier
- Analyze predictions

---

## Homework Set 6: Advanced Topics

### Problem 6.1 (Hard): Autoencoders
Unsupervised feature learning.

**Requirements:**
- Build autoencoder
- Use for dimensionality reduction
- Use for anomaly detection
- Visualize learned features

### Problem 6.2 (Hard): GANs Introduction
Generative models.

**Requirements:**
- Build simple GAN
- Train generator and discriminator
- Generate synthetic data
- Visualize generated samples

### Problem 6.3 (Hard): Model Interpretability
Understand model decisions.

**Requirements:**
- Visualize feature importance
- Use activation maps for CNNs
- Analyze gradient-based methods
- Create explanation for predictions

---

## Submission Guidelines

1. **File Naming:** `homework_6_yourname.py` or Jupyter notebook
2. **Include:** Data loading, model building, training, evaluation
3. **Visualizations:** Training curves, confusion matrices, predictions
4. **Documentation:** Explain architecture and findings
5. **Save Models:** Save trained models for future use

## Bonus Challenges

1. Implement deep learning algorithm from scratch
2. Build ensemble of models
3. Deploy model as API
4. Optimize for inference speed

---

Great progress! Move to Module 7: Real-World Projects. 🚀
