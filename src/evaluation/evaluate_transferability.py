"""
Cross-Model Black-Box Transferability Evaluator
Computes attack transferability:
- Crafts adversarial samples on Source Model (e.g., DNN, CNN)
- Evaluates adversarial efficacy against other Target Models (RF, DNN, CNN, LSTM)
- Quantifies Black-Box Transferability Attack Success Rate (ASR)
- Generates a publication-quality Heatmap Visualization
"""

import os
import sys
import json
import joblib
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.models.architectures import DNNModel, CNN1DModel, LSTMModel
from src.attacks.generate_attacks import get_art_pytorch_classifier, generate_fgsm_attacks, generate_pgd_attacks
from src.evaluation.evaluate_pipeline import compute_metrics


def predict_model(model_obj, x_data: np.ndarray, model_type: str, device: torch.device) -> np.ndarray:
    """Helper to generate predictions across sklearn or PyTorch models."""
    if model_type == "rf":
        return model_obj.predict(x_data)
    else:
        model_obj.eval().to(device)
        with torch.no_grad():
            tensor_x = torch.from_numpy(x_data).float().to(device)
            logits = model_obj(tensor_x)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
        return preds


def compute_transferability_matrix(data_dir: str, models_dir: str, output_dir: str, sample_size: int = 1500):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("Computing Cross-Model Black-Box Transferability Matrix...")
    print(f"Device: {device}")
    
    # 1. Load Data
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test_bin.npy"))
    mutable_mask = np.load(os.path.join(data_dir, "mutable_mask.npy"))
    
    sub_x = X_test[:sample_size]
    sub_y = y_test[:sample_size]
    input_dim = sub_x.shape[1]
    
    # 2. Load Models
    rf = joblib.load(os.path.join(models_dir, "baseline_rf.joblib"))
    
    dnn = DNNModel(input_dim=input_dim, num_classes=2)
    dnn.load_state_dict(torch.load(os.path.join(models_dir, "baseline_dnn.pt"), map_location=device))
    
    cnn = CNN1DModel(input_dim=input_dim, num_classes=2)
    cnn.load_state_dict(torch.load(os.path.join(models_dir, "baseline_cnn.pt"), map_location=device))
    
    lstm = LSTMModel(input_dim=input_dim, hidden_dim=64, num_layers=1, num_classes=2)
    lstm.load_state_dict(torch.load(os.path.join(models_dir, "baseline_lstm.pt"), map_location=device))
    
    target_models = {
        "Random Forest": (rf, "rf"),
        "DNN": (dnn, "dnn"),
        "1D-CNN": (cnn, "cnn"),
        "LSTM": (lstm, "lstm")
    }
    
    # 3. Generate Attacks using Surrogate Source (DNN)
    print("Crafting adversarial transfer sets using Surrogate Source (DNN)...")
    dnn_art = get_art_pytorch_classifier(dnn, input_dim=input_dim, num_classes=2)
    
    fgsm_adv = generate_fgsm_attacks(dnn_art, sub_x, eps_list=[0.05, 0.10], mutable_mask=mutable_mask)
    pgd_adv = generate_pgd_attacks(dnn_art, sub_x, eps_list=[0.05, 0.10], mutable_mask=mutable_mask, max_iter=10)
    
    attack_sets = {
        "Clean Baseline": sub_x,
        "FGSM (ε=0.05)": fgsm_adv["fgsm_eps_0.05"],
        "FGSM (ε=0.10)": fgsm_adv["fgsm_eps_0.1"],
        "PGD (ε=0.05)": pgd_adv["pgd_eps_0.05"],
        "PGD (ε=0.10)": pgd_adv["pgd_eps_0.1"]
    }
    
    # 4. Evaluate Matrix
    matrix_acc = []
    matrix_asr = []
    attack_labels = list(attack_sets.keys())
    target_names = list(target_models.keys())
    
    detailed_results = {}
    
    for att_name, x_data in attack_sets.items():
        row_acc = []
        row_asr = []
        detailed_results[att_name] = {}
        
        for tgt_name, (m_obj, m_type) in target_models.items():
            preds = predict_model(m_obj, x_data, m_type, device)
            metrics = compute_metrics(sub_y, preds)
            
            row_acc.append(metrics["accuracy"] * 100.0)
            row_asr.append(metrics["attack_success_rate_percent"])
            detailed_results[att_name][tgt_name] = metrics
            
        matrix_acc.append(row_acc)
        matrix_asr.append(row_asr)
        
    matrix_acc = np.array(matrix_acc)
    matrix_asr = np.array(matrix_asr)
    
    # Save Matrix JSON
    matrix_json = os.path.join(output_dir, "transferability_matrix.json")
    with open(matrix_json, "w") as f:
        json.dump(detailed_results, f, indent=4)
        
    # 5. Plot Publication-Quality Heatmap
    plt.figure(figsize=(9, 6), dpi=300)
    sns.set_theme(style="white")
    
    ax = sns.heatmap(
        matrix_asr,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=target_names,
        yticklabels=attack_labels,
        cbar_kws={'label': 'Attack Success Rate (ASR %)'},
        linewidths=1.2,
        linecolor='white'
    )
    
    plt.title("Cross-Model Black-Box Attack Transferability Matrix\n(Attacks Crafted on Surrogate DNN)", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Target Deployed Model", fontsize=11, fontweight='bold')
    plt.ylabel("Crafted Adversarial Attack", fontsize=11, fontweight='bold')
    
    heatmap_path = os.path.join(output_dir, "transferability_heatmap.png")
    plt.tight_layout()
    plt.savefig(heatmap_path)
    plt.close()
    
    print(f"Transferability Heatmap saved to: {heatmap_path}")
    print(f"Transferability Data saved to: {matrix_json}")
    print("=" * 60)
    return heatmap_path, matrix_json


if __name__ == "__main__":
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/processed/nsl_kdd"))
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models_saved"))
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../results/plots"))
    compute_transferability_matrix(data_dir, models_dir, out_dir)
