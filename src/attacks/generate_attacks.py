"""
Step 3: Adversarial Attack Generation
Generates attacks using IBM ART:
- Fast Gradient Sign Method (FGSM)
- Projected Gradient Descent (PGD)
- Carlini & Wagner (C&W L_2)
- IDS-GAN (Feature-space Generative Adversarial Network for Black-Box / Gray-Box IDS Evasion)

Supports multiple epsilon values (eps in [0.01, 0.05, 0.1, 0.2]).
Applies traffic constraint masking so that immutable network protocol/flag features
remain functional and valid.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent, CarliniL2Method


class Generator(nn.Module):
    """Generator for IDS-GAN: generates perturbation vector for mutable features."""
    def __init__(self, noise_dim: int, num_mutable: int):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim + num_mutable, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, num_mutable),
            nn.Sigmoid()  # output scaled within valid feature bounds [0, 1]
        )

    def forward(self, z: torch.Tensor, original_mutable: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([z, original_mutable], dim=1)
        return self.net(inp)


def get_art_pytorch_classifier(model: nn.Module, input_dim: int, num_classes: int = 2):
    """Wraps PyTorch model into an IBM ART PyTorchClassifier."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    classifier = PyTorchClassifier(
        model=model,
        clip_values=(0.0, 1.0),
        loss=loss_fn,
        optimizer=optimizer,
        input_shape=(input_dim,),
        nb_classes=num_classes
    )
    return classifier


def apply_traffic_constraints(x_adv: np.ndarray, x_clean: np.ndarray, mutable_mask: np.ndarray) -> np.ndarray:
    """
    Project adversarial samples back to valid traffic constraints:
    - Immutable features (mask == 0) are strictly restored to clean values.
    - Mutable features are clipped to [0, 1].
    """
    x_valid = np.copy(x_adv)
    # Clip to valid feature range [0, 1]
    x_valid = np.clip(x_valid, 0.0, 1.0)
    # Restore immutable columns
    immutable_indices = np.where(mutable_mask == 0)[0]
    x_valid[:, immutable_indices] = x_clean[:, immutable_indices]
    return x_valid


def generate_fgsm_attacks(classifier, x_test: np.ndarray, eps_list: list, mutable_mask: np.ndarray):
    """Generate FGSM adversarial examples at specified epsilon levels."""
    fgsm_adv = {}
    for eps in eps_list:
        print(f"Generating FGSM with eps={eps}...")
        attack = FastGradientMethod(estimator=classifier, eps=eps, batch_size=256)
        x_adv = attack.generate(x=x_test)
        x_adv_valid = apply_traffic_constraints(x_adv, x_test, mutable_mask)
        fgsm_adv[f"fgsm_eps_{eps}"] = x_adv_valid
    return fgsm_adv


def generate_pgd_attacks(classifier, x_test: np.ndarray, eps_list: list, mutable_mask: np.ndarray, max_iter: int = 20):
    """Generate PGD adversarial examples at specified epsilon levels."""
    pgd_adv = {}
    for eps in eps_list:
        print(f"Generating PGD with eps={eps}, max_iter={max_iter}...")
        attack = ProjectedGradientDescent(
            estimator=classifier,
            eps=eps,
            eps_step=eps / 4.0,
            max_iter=max_iter,
            batch_size=256,
            verbose=False
        )
        x_adv = attack.generate(x=x_test)
        x_adv_valid = apply_traffic_constraints(x_adv, x_test, mutable_mask)
        pgd_adv[f"pgd_eps_{eps}"] = x_adv_valid
    return pgd_adv


def generate_cw_attacks(classifier, x_test: np.ndarray, mutable_mask: np.ndarray, max_iter: int = 20, sample_size: int = 1000):
    """
    Generate Carlini & Wagner (C&W L2) attacks.
    Because C&W is optimization-based and computationally intensive, sample subset is used.
    """
    print(f"Generating C&W L2 attack on {min(sample_size, len(x_test))} samples...")
    sub_x = x_test[:sample_size]
    attack = CarliniL2Method(
        classifier=classifier,
        confidence=0.8,
        max_iter=max_iter,
        batch_size=64,
        verbose=False
    )
    x_adv = attack.generate(x=sub_x)
    x_adv_valid = apply_traffic_constraints(x_adv, sub_x, mutable_mask)
    return {"cw_l2": x_adv_valid, "cw_sub_clean": sub_x}


def train_and_generate_ids_gan(blackbox_model, x_malicious: np.ndarray, mutable_mask: np.ndarray, epochs: int = 15, noise_dim: int = 16):
    """
    IDS-GAN Evasion Attack:
    Trains a generator to alter malicious traffic features to evade the NIDS black-box detector.
    """
    print("Training IDS-GAN Generator against blackbox detector...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mutable_indices = np.where(mutable_mask == 1)[0]
    num_mutable = len(mutable_indices)
    
    generator = Generator(noise_dim=noise_dim, num_mutable=num_mutable).to(device)
    optimizer = torch.optim.Adam(generator.parameters(), lr=1e-3)
    blackbox_model.eval().to(device)
    
    x_tensor = torch.tensor(x_malicious, dtype=torch.float32)
    dataset = torch.utils.data.TensorDataset(x_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)
    
    for epoch in range(epochs):
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            bs = batch_x.size(0)
            
            # Extract mutable features
            orig_mutable = batch_x[:, mutable_indices]
            z = torch.randn(bs, noise_dim, device=device)
            
            perturbed_mutable = generator(z, orig_mutable)
            
            # Combine back into full vector
            adv_batch = batch_x.clone()
            adv_batch[:, mutable_indices] = perturbed_mutable
            
            logits = blackbox_model(adv_batch)
            # Objective: Fool detector to predict Normal (class 0)
            target_normal = torch.zeros(bs, dtype=torch.long, device=device)
            loss = nn.CrossEntropyLoss()(logits, target_normal)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
    # Generate adversarial malicious set
    generator.eval()
    with torch.no_grad():
        x_mal_tensor = torch.tensor(x_malicious, dtype=torch.float32, device=device)
        z = torch.randn(len(x_malicious), noise_dim, device=device)
        orig_mut = x_mal_tensor[:, mutable_indices]
        gen_mut = generator(z, orig_mut)
        
        x_adv_idsgan = x_mal_tensor.clone()
        x_adv_idsgan[:, mutable_indices] = gen_mut
        x_adv_idsgan_np = x_adv_idsgan.cpu().numpy()
        
    x_adv_valid = apply_traffic_constraints(x_adv_idsgan_np, x_malicious, mutable_mask)
    return {"ids_gan": x_adv_valid}
