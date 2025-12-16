from preprocess_eeg import load_and_preprocess
from cnn_model import prepare_data, train_model
from mu_analysis import mu_suppression_analysis
from gpt_summary import generate_explanation

DATA_PATH = "/content/drive/MyDrive/bci2000_subj1"

epochs = load_and_preprocess(DATA_PATH)

# CNN
X_train, X_test, y_train, y_test = prepare_data(epochs)
model, acc = train_model(X_train, X_test, y_train, y_test)
print("CNN Accuracy:", acc)

# Mu analysis
motor_chs, mu_left, mu_right = mu_suppression_analysis(epochs)

# GPT explanation
explanation = generate_explanation(mu_left.mean(), mu_right.mean(), "Motor Imagery")
print("\nGPT Interpretation:\n", explanation)
