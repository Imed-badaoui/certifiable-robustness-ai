import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import copy
from tqdm import tqdm
from scipy.stats import norm

# --- CONFIGURATION RTX 4060 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
torch.manual_seed(42)

# Paramètres de l'étude
SIGMAS = [0.05, 0.12, 0.25] # Les 3 niveaux de bruit à tester
EPSILON_L2 = 0.12           # La menace qu'on veut contrer
MAX_EPOCHS = 100
PATIENCE = 10

# Paramètres de certification
N_SAMPLES_CERTIFICATION = 100000 # 100k votes pour des stats en béton
CHUNK_SIZE = 10000               # Taille des paquets pour ne pas saturer la VRAM
NUM_TEST_IMAGES = 500            # Évaluation sur 500 images pour que ça tourne en ~10 min

# --- PRÉPARATION DES DONNÉES ---
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])
transform_test = transforms.Compose([transforms.ToTensor()])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
subset_indices = torch.randperm(len(testset))[:NUM_TEST_IMAGES]
testset_subset = torch.utils.data.Subset(testset, subset_indices)
testloader = torch.utils.data.DataLoader(testset_subset, batch_size=1, shuffle=False)

# --- ARCHITECTURE ---
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# --- ENTRAÎNEMENT SPÉCIFIQUE PAR SIGMA ---
def train_model_for_sigma(sigma):
    model = SimpleCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    
    print(f"\n🚀 Entraînement du modèle avec bruit SIGMA = {sigma}")
    epoch_pbar = tqdm(range(MAX_EPOCHS), desc=f"Train (sigma={sigma})")
    
    for epoch in epoch_pbar:
        model.train()
        correct_train, total_train = 0, 0
        
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            # Ajout du bruit spécifique à ce modèle
            inputs = inputs + torch.randn_like(inputs) * sigma
                
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            correct_train += (outputs.argmax(1) == labels).sum().item()
            total_train += labels.size(0)
            
        train_acc = correct_train / total_train
        
        # Validation
        model.eval()
        correct_val, total_val = 0, 0
        with torch.no_grad():
            for inputs, labels in testloader:
                inputs, labels = inputs.to(device), labels.to(device)
                inputs = inputs + torch.randn_like(inputs) * sigma
                outputs = model(inputs)
                correct_val += (outputs.argmax(1) == labels).sum().item()
                total_val += labels.size(0)
                
        val_acc = correct_val / total_val
        epoch_pbar.set_postfix({'Train Acc': f'{train_acc:.1%}', 'Val Acc': f'{val_acc:.1%}'})
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            
        if epochs_no_improve >= PATIENCE:
            print(f"\n🛑 Arrêt prématuré époque {epoch+1}. Meilleur modèle (Val Acc: {best_val_acc:.1%}) restauré.")
            break
            
    model.load_state_dict(best_weights)
    return model

# --- CERTIFICATION AVEC BATCHING ---
def certify_image_batched(model, x, sigma, n_samples, chunk_size):
    n_A, n_B, c_A = 0, 0, -1
    all_preds = []

    # On découpe les N votes en plusieurs petits paquets pour la RAM
    num_chunks = (n_samples + chunk_size - 1) // chunk_size
    
    with torch.no_grad():
        for _ in range(num_chunks):
            current_chunk = min(chunk_size, n_samples - len(all_preds))
            repeated_x = x.repeat(current_chunk, 1, 1, 1)
            noisy_x = repeated_x + torch.randn_like(repeated_x) * sigma
            
            outputs = model(noisy_x)
            preds = outputs.argmax(dim=1)
            all_preds.append(preds.cpu()) # On ramène sur CPU pour alléger la VRAM
            
    # Comptage global
    all_preds = torch.cat(all_preds)
    counts = torch.bincount(all_preds, minlength=10)
    top2_counts, top2_classes = torch.topk(counts, 2)
    
    c_A = top2_classes[0].item()
    n_A = top2_counts[0].item()
    n_B = top2_counts[1].item()
    
    p_A = min(max(n_A / n_samples, 1e-5), 1 - 1e-5)
    p_B = min(max(n_B / n_samples, 1e-5), 1 - 1e-5)
    
    if p_A > p_B:
        radius = (sigma / 2.0) * (norm.ppf(p_A) - norm.ppf(p_B))
    else:
        radius = 0.0
        
    return c_A, radius

def evaluate_certified(model, sigma):
    model.eval()
    correct_std = 0
    correct_certified = 0
    total = 0
    
    print(f"🛡️  Certification (sigma={sigma}) sur {NUM_TEST_IMAGES} images (N={N_SAMPLES_CERTIFICATION})...")
    for images, labels in tqdm(testloader, desc=f"Certif sigma={sigma}", leave=False):
        images, labels = images.to(device), labels.to(device)
        total += 1
        
        pred_class, radius = certify_image_batched(model, images, sigma, N_SAMPLES_CERTIFICATION, CHUNK_SIZE)
        
        if pred_class == labels.item():
            correct_std += 1
            if radius >= EPSILON_L2:
                correct_certified += 1
                
    return correct_std / total, correct_certified / total

# --- SCRIPT PRINCIPAL ---
def run_ablation():
    results_std = []
    results_cert = []
    
    for sigma in SIGMAS:
        # 1. On entraîne un modèle f(x) spécifique à ce niveau de bruit
        model = train_model_for_sigma(sigma)
        
        # 2. On évalue le classifieur lissé g(x) correspondant
        acc_std, acc_cert = evaluate_certified(model, sigma)
        results_std.append(acc_std)
        results_cert.append(acc_cert)
        
        print(f"\n✅ Bilan pour sigma={sigma} : Std Acc = {acc_std:.1%} | Cert Acc = {acc_cert:.1%}\n")
        print("-" * 50)

    # --- VISUALISATION DU COMPROMIS ---
    x = np.arange(len(SIGMAS))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, results_std, width, label='Précision Standard', color='royalblue')
    plt.bar(x + width/2, results_cert, width, label=f'Précision Certifiée (R > {EPSILON_L2})', color='forestgreen')
    
    plt.xticks(x, [f'$\sigma={s}$' for s in SIGMAS])
    plt.ylabel('Précision (0 à 1)')
    plt.title(f'Étude d\'Ablation : Impact de $\sigma$ sur la Certification (N={N_SAMPLES_CERTIFICATION})')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Ajout des valeurs au-dessus des barres pour plus de clarté
    for i, v in enumerate(results_std):
        plt.text(i - width/2, v + 0.01, f'{v:.1%}', ha='center', va='bottom', fontweight='bold', color='royalblue')
    for i, v in enumerate(results_cert):
        plt.text(i + width/2, v + 0.01, f'{v:.1%}', ha='center', va='bottom', fontweight='bold', color='forestgreen')

    plt.savefig('ablation_sigma.png', bbox_inches='tight')
    print("\n📈 Graphique 'ablation_sigma.png' généré avec succès !")

if __name__ == "__main__":
    run_ablation()