"""
Step 2: Baseline Training Script
Trains:
1. Random Forest (RF)
2. Deep Neural Network (DNN)
3. 1D Convolutional Neural Network (CNN)
4. Long Short-Term Memory (LSTM)

Evaluates Clean-Data Parity:
- Accuracy (target >= 95%)
- Precision, Recall, F1-score
- Inference Latency (ms/sample) and Throughput (PPS)
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Ensure both local and parent directories are in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from architectures import get_random_forest, DNNModel, CNN1DModel, LSTMModel


def evaluate_torch_model(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_time = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            start_t = time.perf_counter()
            logits = model(x_batch)
            total_time += (time.perf_counter() - start_t)
            
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())
            total_samples += len(y_batch)
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    avg_latency_ms = (total_time / total_samples) * 1000.0
    throughput_pps = total_samples / total_time if total_time > 0 else 0.0
    
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "latency_ms_per_packet": float(avg_latency_ms),
        "throughput_pps": float(throughput_pps)
    }


def train_torch_model(model, train_loader, val_loader, device, epochs=10, lr=1e-3, grad_clip=None):
    """
    Train a torch model. `grad_clip` (max L2 norm) stabilises recurrent models,
    whose training was seed-sensitive without it.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            out = model(x_b)
            loss = criterion(out, y_b)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            running_loss += loss.item() * len(y_b)
            
    return model


def run_baseline_training(data_dir: str, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Compute Device: {device}")
    
    # 1. Load Data
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train_bin.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test_bin.npy"))
    
    input_dim = X_train.shape[1]
    num_classes = 2
    print(f"Data Loaded: Train {X_train.shape}, Test {X_test.shape}")
    
    results = {}
    
    # -------------------------------------------------------------
    # 1. Random Forest (RF)
    # -------------------------------------------------------------
    print("\n--- Training Baseline 1: Random Forest (RF) ---")
    rf = get_random_forest()
    start_train = time.time()
    rf.fit(X_train, y_train)
    rf_train_time = time.time() - start_train
    
    start_infer = time.perf_counter()
    rf_preds = rf.predict(X_test)
    rf_infer_time = time.perf_counter() - start_infer
    
    results["RandomForest"] = {
        "accuracy": float(accuracy_score(y_test, rf_preds)),
        "precision": float(precision_score(y_test, rf_preds, zero_division=0)),
        "recall": float(recall_score(y_test, rf_preds, zero_division=0)),
        "f1": float(f1_score(y_test, rf_preds, zero_division=0)),
        "train_time_sec": float(rf_train_time),
        "latency_ms_per_packet": float((rf_infer_time / len(y_test)) * 1000.0),
        "throughput_pps": float(len(y_test) / rf_infer_time if rf_infer_time > 0 else 0)
    }
    joblib.dump(rf, os.path.join(save_dir, "baseline_rf.joblib"))
    print(f"RF Test Acc: {results['RandomForest']['accuracy']*100:.2f}% | Latency: {results['RandomForest']['latency_ms_per_packet']:.4f} ms")
    
    # Torch Dataloaders
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    
    # -------------------------------------------------------------
    # 2. Deep Neural Network (DNN)
    # -------------------------------------------------------------
    print("\n--- Training Baseline 2: Deep Neural Network (DNN) ---")
    dnn = DNNModel(input_dim=input_dim, num_classes=num_classes)
    dnn = train_torch_model(dnn, train_loader, test_loader, device, epochs=10)
    metrics_dnn = evaluate_torch_model(dnn, test_loader, device)
    results["DNN"] = metrics_dnn
    torch.save(dnn.state_dict(), os.path.join(save_dir, "baseline_dnn.pt"))
    print(f"DNN Test Acc: {metrics_dnn['accuracy']*100:.2f}% | Latency: {metrics_dnn['latency_ms_per_packet']:.4f} ms")
    
    # -------------------------------------------------------------
    # 3. 1D-Convolutional Neural Network (CNN)
    # -------------------------------------------------------------
    print("\n--- Training Baseline 3: 1D-CNN ---")
    cnn = CNN1DModel(input_dim=input_dim, num_classes=num_classes)
    cnn = train_torch_model(cnn, train_loader, test_loader, device, epochs=10)
    metrics_cnn = evaluate_torch_model(cnn, test_loader, device)
    results["CNN"] = metrics_cnn
    torch.save(cnn.state_dict(), os.path.join(save_dir, "baseline_cnn.pt"))
    print(f"CNN Test Acc: {metrics_cnn['accuracy']*100:.2f}% | Latency: {metrics_cnn['latency_ms_per_packet']:.4f} ms")
    
    # -------------------------------------------------------------
    # 4. Long Short-Term Memory (LSTM)
    # -------------------------------------------------------------
    print("\n--- Training Baseline 4: LSTM ---")
    lstm = LSTMModel(input_dim=input_dim, hidden_dim=64, num_layers=1, num_classes=num_classes)
    lstm = train_torch_model(lstm, train_loader, test_loader, device, epochs=5)
    metrics_lstm = evaluate_torch_model(lstm, test_loader, device)
    results["LSTM"] = metrics_lstm
    torch.save(lstm.state_dict(), os.path.join(save_dir, "baseline_lstm.pt"))
    print(f"LSTM Test Acc: {metrics_lstm['accuracy']*100:.2f}% | Latency: {metrics_lstm['latency_ms_per_packet']:.4f} ms")
    
    # Save Results Summary
    summary_path = os.path.join(save_dir, "baseline_metrics.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=4)
        
    print("\n" + "="*60)
    print("Baseline Training Summary:")
    for model_name, metrics in results.items():
        print(f" - {model_name:<15}: Acc = {metrics['accuracy']*100:.2f}%, F1 = {metrics['f1']:.4f}, Latency = {metrics['latency_ms_per_packet']:.4f} ms, PPS = {metrics['throughput_pps']:.1f}")
    print(f"Saved evaluation metrics to {summary_path}")
    print("="*60)
    return results


if __name__ == "__main__":
    import sys
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/processed/nsl_kdd"))
    save_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models_saved"))
    run_baseline_training(data_path, save_path)
