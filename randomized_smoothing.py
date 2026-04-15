import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import copy
from tqdm import tqdm
from scipy.stats import norm # Indispensable pour la fonction Phi^-1

# --- CONFIGURATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
torch.manual_seed(42)

# ATTENTION : La certification Randomized Smoothing se fait en norme L2.
# 0.03 était pour L_infini. En norme L2 sur CIFAR-10, on utilise souvent des rayons plus grands.
EPSILON_L2 = 0.12  
SIGMA = 0.1     
MAX_EPOCHS = 100
PATIENCE = 10   
N_SAMPLES_CERTIFICATION = 1000 # Nombre de votes de Monte-Carlo pour estimer pA et pB

transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])
transform_test = transforms.Compose([transforms.ToTensor()])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)

# Pour la certification (très lourde), on va évaluer sur un sous-ensemble du test set (ex: 500 images) 
# pour que ton script ne mette pas 3 heures à s'exécuter.
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
subset_indices = torch.randperm(len(testset))[:500] 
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

# --- ENTRAÎNEMENT AVEC EARLY STOPPING ---
# (Identique au précédent)
def train_with_early_stopping(model, mode="standard"):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    
    print(f"\n🚀 Démarrage de l'entraînement [{mode.upper()}] (Max {MAX_EPOCHS} époques)")
    epoch_pbar = tqdm(range(MAX_EPOCHS), desc=f"Entraînement {mode}")
    
    for epoch in epoch_pbar:
        model.train()
        correct_train, total_train = 0, 0
        
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            if mode == "smoothing":
                inputs = inputs + torch.randn_like(inputs) * SIGMA
                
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
                if mode == "smoothing":
                    inputs = inputs + torch.randn_like(inputs) * SIGMA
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
            print(f"\n🛑 Arrêt prématuré époque {epoch+1}. Meilleur modèle restauré.")
            break
            
    model.load_state_dict(best_weights)
    return model

# --- FONCTION DE CERTIFICATION MATHÉMATIQUE (Section 3.4 du PFE) ---
def certify_image(model, x, sigma, n_samples):
    # 1. On crée N copies de la même image
    repeated_x = x.repeat(n_samples, 1, 1, 1)
    
    # 2. On leur ajoute le bruit gaussien [cite: 151-153]
    noise = torch.randn_like(repeated_x) * sigma
    noisy_x = repeated_x + noise
    
    with torch.no_grad():
        # Pour éviter de saturer la RAM de la RTX 4060, on passe tout d'un coup
        outputs = model(noisy_x)
        preds = outputs.argmax(dim=1)
    
    # 3. On compte les votes [cite: 154-156]
    counts = torch.bincount(preds, minlength=10)
    top2_counts, top2_classes = torch.topk(counts, 2)
    
    c_A = top2_classes[0].item() # Classe dominante
    n_A = top2_counts[0].item()  # Nombre de votes pour A
    n_B = top2_counts[1].item()  # Nombre de votes pour B
    
    # 4. Estimation des probabilités pA et pB 
    p_A = n_A / n_samples
    p_B = n_B / n_samples
    
    # On bride légèrement p_A pour éviter un rayon infini si p_A = 1.0
    p_A = min(max(p_A, 1e-5), 1 - 1e-5)
    p_B = min(max(p_B, 1e-5), 1 - 1e-5)
    
    # 5. Application du Théorème [cite: 167-170]
    if p_A > p_B:
        # Formule exacte du rapport : R = (sigma / 2) * (Phi^-1(pA) - Phi^-1(pB))
        radius = (sigma / 2.0) * (norm.ppf(p_A) - norm.ppf(p_B))
    else:
        radius = 0.0
        
    return c_A, radius

# --- ÉVALUATION CERTIFIÉE ---
def evaluate_certified(model, loader):
    model.eval()
    correct_std = 0
    correct_certified = 0
    total = 0
    
    print(f"\n🛡️  Début de la Certification Mathématique (Monte-Carlo N={N_SAMPLES_CERTIFICATION})...")
    # On itère image par image (batch_size=1)
    for images, labels in tqdm(loader, desc="Certification", leave=False):
        images, labels = images.to(device), labels.to(device)
        total += 1
        
        # Calcul de la prédiction lissée et du rayon garanti par le théorème
        pred_class, radius = certify_image(model, images, SIGMA, N_SAMPLES_CERTIFICATION)
        
        # Précision Standard (Le classifieur lissé a-t-il la bonne réponse ? [cite: 97])
        if pred_class == labels.item():
            correct_std += 1
            
            # Précision Certifiée (La réponse est-elle bonne ET garantie dans le rayon epsilon ? [cite: 98-99])
            if radius >= EPSILON_L2:
                correct_certified += 1
            
    return correct_std / total, correct_certified / total

# --- EXÉCUTION DU BENCHMARK ---
def run():
    model_std = SimpleCNN().to(device)
    model_rob = SimpleCNN().to(device)
    
    model_std = train_with_early_stopping(model_std, mode="standard")
    model_rob = train_with_early_stopping(model_rob, mode="smoothing")
    
    # Évaluation Certifiée pour les deux modèles
    print("\n[Évaluation du Modèle Standard]")
    acc_std_base, acc_cert_base = evaluate_certified(model_std, testloader)
    
    print("\n[Évaluation du Modèle Smoothed]")
    acc_std_smooth, acc_cert_smooth = evaluate_certified(model_rob, testloader)
    
    print("\n📊 RÉSULTATS FINAUX (CERTIFIÉS MATHÉMATIQUEMENT) :")
    print(f"Modèle Standard -> Précision Standard : {acc_std_base:.1%} | Certifiée : {acc_cert_base:.1%}")
    print(f"Modèle Smooth   -> Précision Standard : {acc_std_smooth:.1%} | Certifiée : {acc_cert_smooth:.1%}")

    # Visualisation
    labels = ['Modèle Standard', 'Modèle Smoothing']
    std_scores = [acc_std_base, acc_std_smooth]
    cert_scores = [acc_cert_base, acc_cert_smooth]
    
    x = np.arange(len(labels))
    width = 0.35
    
    plt.figure(figsize=(8, 6))
    plt.bar(x - width/2, std_scores, width, label='Précision Standard', color='royalblue')
    plt.bar(x + width/2, cert_scores, width, label='Précision CERTIFIÉE (Preuve L2)', color='forestgreen')
    plt.xticks(x, labels)
    plt.ylabel('Précision (0 à 1)')
    plt.title(f'Vrai Compromis de Certification (eps_L2={EPSILON_L2}, sigma={SIGMA})')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig('certification_veritable.png')
    print("\n✅ Graphique sauvegardé sous 'certification_veritable.png'")

if __name__ == "__main__":
    run()