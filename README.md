# EEG Motor Imagery Analysis with CNN and Mu-Band Interpretation

This repository implements an end-to-end EEG analysis pipeline for **motor imagery classification and interpretation**.  
It combines traditional EEG signal processing, deep learning, and large language model–based explanations.

The pipeline includes:
- EEG preprocessing using **MNE**
- **Mu-band (8–13 Hz)** power and suppression analysis
- A **Convolutional Neural Network (CNN)** for left vs. right motor imagery classification
- **GPT-based natural language interpretation** of motor-related EEG activity

---
## Requirements

Install dependencies:

```bash
pip install mne numpy scikit-learn tensorflow openai
```

Set your OpenAI API key as an environment variable:
```
export MY_OPENAI_API_KEY="your_api_key_here"
```
## EEG Data

EEG data is stored in EDF format

File naming pattern:
```
S001R*.edf
```

Motor imagery runs used:
```
R03, R04, R07, R08, R11, R12
```

Event annotations:

1 → Left motor imagery

2 → Right motor imagery

Motor cortex channels: C3, C4, FC3, FC4


This setup is compatible with common BCI2000 motor imagery datasets.

## Pipeline Overview
1. EEG Preprocessing (preprocess_eeg.py)

Loads EDF files using MNE, Selects motor imagery runs. Band-pass filters EEG (default: 8–30 Hz) and extracts events from annotations

Epochs data for motor imagery tasks
```
epochs = load_and_preprocess(DATA_PATH)
```

2. Mu-Band Analysis (mu_analysis.py)

Computes power spectral density (Welch method) and focuses on the mu band (8–13 Hz). Calculates power in decibels (dB)

Compares left vs. right motor imagery conditions
```
motor_chs, mu_left, mu_right = mu_suppression_analysis(epochs)
```
3. CNN Classification (cnn.py)

Input: EEG epochs (channels × time × 1). Three class classification: left vs. right motor imagery vs rest

Lightweight CNN optimized for EEG time-series data
```
X_train, X_test, y_train, y_test = prepare_data(epochs)
model, acc = train_model(X_train, X_test, y_train, y_test)
```
4. GPT-Based Interpretation (gpt_explanation.py)

Uses mu-band power from motor cortex and generates a  neuroscience-based explanation. Designed for interpretability rather than clinical diagnosis.
```
explanation = generate_explanation(mu_left, mu_right, "Motor Imagery")
```
5. Running the Full Pipeline (main.py)

Execute:
```
python main.py
```

Example output:

CNN Accuracy: 0.78

GPT Interpretation:
Reduced mu-band power over the contralateral motor cortex suggests
activation related to motor imagery intention.

