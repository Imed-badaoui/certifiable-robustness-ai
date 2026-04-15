import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from torch.nn.utils import spectral_norm

# --- CONFIGURATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
torch.manual_seed(42) # Fixe l'aléatoire pour comparer équitablement

EPSILON = 0.03
SIGMA = 0.1
EPOCHS = 25  # Convergence sur 25 époques

transform = transforms.Compose([transforms.ToTensor()])
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

# --- ARCHITECTURE ---
class Net(nn.Module):
    def __init__(self, use_spectral=False):
        super().__init__()
        conv = nn.Conv2d(3, 32, 3, padding=1)
        if use_spectral: conv = spectral_norm(conv)
        self.conv = conv
        self.fc = nn.Linear(32 * 32 * 32, 10)
        if use_spectral: self.fc = spectral_norm(self.fc)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        return self.fc(x.view(x.size(0), -1))

# --- FONCTIONS UTILES ---
def fgsm_attack(model, images, labels, eps):
    images.requires_grad = True
    outputs = model(images)
    loss = nn.CrossEntropyLoss()(outputs, labels)
    model.zero_grad()
    loss.backward()
    perturbed_images = images + eps * images.grad.data.sign()
    return torch.clamp(perturbed_images, 0, 1)

def ibp_forward(model, x, eps):
    x_L, x_U = x - eps, x + eps
    w = model.conv.weight
    b = model.conv.bias
    w_pos, w_neg = torch.clamp(w, min=0), torch.clamp(w, max=0)
    z_L = nn.functional.conv2d(x_L, w_pos, b, padding=1) + nn.functional.conv2d(x_U, w_neg, None, padding=1)
    z_U = nn.functional.conv2d(x_U, w_pos, b, padding=1) + nn.functional.conv2d(x_L, w_neg, None, padding=1)
    
    h_L, h_U = torch.relu(z_L), torch.relu(z_U)
    h_L, h_U = h_L.view(h_L.size(0), -1), h_U.view(h_U.size(0), -1)
    
    w_fc = model.fc.weight
    b_fc = model.fc.bias
    w_fc_pos, w_fc_neg = torch.clamp(w_fc, min=0), torch.clamp(w_fc, max=0)
    logits_L = nn.functional.linear(h_L, w_fc_pos, b_fc) + nn.functional.linear(h_U, w_fc_neg, None)
    return logits_L 

# --- ENTRAÎNEMENT ---
def train_model(model, loader, mode="standard"):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(EPOCHS):
        # 🔑 WARM-UP IBP : On augmente epsilon progressivement pour éviter l'explosion des bornes
        # Il atteindra son maximum (0.03) à l'époque 15
        current_eps = min(EPSILON, EPSILON * (epoch / 15.0)) if mode == "ibp" else EPSILON
        
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            if mode == "smoothing":
                # Entraînement avec Data Augmentation bruitée
                inputs = inputs + torch.randn_like(inputs) * SIGMA
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
            elif mode == "ibp":
                # Entraînement robuste IBP : on minimise la perte sur le pire cas
                outputs_std = model(inputs)
                loss_std = criterion(outputs_std, labels)
                
                # On utilise le current_eps qui grandit doucement
                logits_lower = ibp_forward(model, inputs, current_eps)
                loss_ibp = criterion(logits_lower, labels)
                
                # Mix 50% Standard / 50% Robuste pour aider la convergence
                loss = 0.5 * loss_std + 0.5 * loss_ibp
                
            else: # Standard / Lipschitz
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
            loss.backward()
            optimizer.step()
        print(f"[{mode.upper()}] Epoch {epoch+1}/{EPOCHS} terminée. (eps IBP = {current_eps:.4f})")

# --- ÉVALUATION ---
def predict_smoothed(model, x, sigma, n_samples=32):
    noise = torch.randn((n_samples,) + x.shape, device=device) * sigma
    repeated_x = x.unsqueeze(0).repeat(n_samples, 1, 1, 1, 1)
    noisy_x = (repeated_x + noise).view(-1, *x.shape[1:])
    with torch.no_grad():
        outputs = model(noisy_x)
    avg_preds = outputs.view(n_samples, x.size(0), -1).mean(0)
    return avg_preds.argmax(1)

def evaluate_model(model, loader, eps, mode="standard"):
    model.eval()
    correct_std, correct_rob, total = 0, 0, 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        total += labels.size(0)
        
        # 1. Précision Standard
        if mode == "smoothing":
            pred_std = predict_smoothed(model, images, SIGMA)
        else:
            with torch.no_grad():
                pred_std = model(images).argmax(1)
        correct_std += (pred_std == labels).sum().item()
        
        # 2. Précision Robuste (Attaque FGSM)
        with torch.enable_grad():
            adv_images = fgsm_attack(model, images, labels, eps)
            
        if mode == "smoothing":
            pred_rob = predict_smoothed(model, adv_images, SIGMA)
        else:
            with torch.no_grad():
                pred_rob = model(adv_images).argmax(1)
        correct_rob += (pred_rob == labels).sum().item()
            
    return correct_std / total, correct_rob / total

# --- SCRIPT PRINCIPAL ---
def run_benchmark():
    models = {
        "Lip_Std": Net(use_spectral=False).to(device),
        "Lip_Rob": Net(use_spectral=True).to(device),
        "IBP_Std": Net().to(device),
        "IBP_Rob": Net().to(device), 
        "Smooth_Std": Net().to(device),
        "Smooth_Rob": Net().to(device)
    }

    print("🚀 Début de l'entraînement (25 Époques)...")
    train_model(models["Lip_Std"], trainloader, "standard")
    train_model(models["Lip_Rob"], trainloader, "standard") # Lipschitz = contrainte spectrale dans la classe Net
    train_model(models["IBP_Std"], trainloader, "standard")
    train_model(models["IBP_Rob"], trainloader, "ibp")      # Utilise le WARM-UP
    train_model(models["Smooth_Std"], trainloader, "standard")
    train_model(models["Smooth_Rob"], trainloader, "smoothing")

    print("\n⚔️ Début de l'évaluation (Confrontation FGSM)...")
    results_std, results_rob = [], []
    labels_list = list(models.keys())

    for name, model in models.items():
        mode = "smoothing" if "Smooth" in name else "standard"
        acc_std, acc_rob = evaluate_model(model, testloader, EPSILON, mode)
        results_std.append(acc_std)
        results_rob.append(acc_rob)
        print(f"[{name}] Std: {acc_std:.1%} | Rob: {acc_rob:.1%}")

    # Visualisation
    x = np.arange(len(labels_list))
    plt.figure(figsize=(12, 6))
    plt.bar(x - 0.2, results_std, 0.4, label='Précision Standard')
    plt.bar(x + 0.2, results_rob, 0.4, label='Précision Robuste (FGSM)')
    plt.xticks(x, labels_list)
    plt.title(f"Benchmark Réel (25 Époques) : Précision vs Robustesse (eps={EPSILON})")
    plt.legend()
    plt.savefig("benchmark_final_vrai.png")
    print("\n📈 Graphique 'benchmark_final_vrai.png' généré !")

if __name__ == "__main__":
    run_benchmark()