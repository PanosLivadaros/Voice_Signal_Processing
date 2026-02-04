from pre_proc import load_audio_dataset as load_dataset, extract_audio_features as fetch_features
from post_proc import smooth_label_sequence as smoothen, convert_frames_to_segments as to_segments, export_segments_to_csv as export_csv
from sklearn.model_selection import train_test_split as split_data
from sklearn.neural_network import MLPClassifier as NeuralNet
import numpy as np

# Load training data
features_all, labels_all = load_dataset("./train")

# Split dataset into training and testing sets
f_train, f_test, l_train, l_test = split_data(features_all, labels_all, test_size=0.2, random_state=42)

# Least Squares Classifier
xtx_inv = np.linalg.pinv(f_train.T @ f_train)
weights = xtx_inv @ f_train.T @ l_train

train_output = f_train @ weights
train_labels_predicted = (train_output >= 0.5).astype(int)
train_score_ls = np.mean(train_labels_predicted == l_train)
print(f"Least Squares Train Accuracy: {train_score_ls * 100:.3f}%")

test_output = f_test @ weights
test_labels_predicted = (test_output >= 0.5).astype(int)
test_score_ls = np.mean(test_labels_predicted == l_test)
print(f"Least Squares Test Accuracy: {test_score_ls * 100:.3f}%")

# MLP Classifier
neural_net = NeuralNet(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', batch_size=256, max_iter=300, random_state=42)
neural_net.fit(f_train, l_train)

mlp_train_score = neural_net.score(f_train, l_train)
print(f"MLP Train Accuracy: {mlp_train_score * 100:.3f}%")

mlp_test_score = neural_net.score(f_test, l_test)
print(f"MLP Test Accuracy: {mlp_test_score * 100:.3f}%")

# Process and Predict Test Audio
print("Starting test audio analysis...")

test_audio_features = fetch_features("./test/S01_U04.CH4.wav")
raw_predictions = neural_net.predict(test_audio_features)
refined_predictions = smoothen(raw_predictions)
segment_boundaries = to_segments(refined_predictions)
export_csv(segment_boundaries, "./test/S01_U04.CH4.wav", "./results.csv")
