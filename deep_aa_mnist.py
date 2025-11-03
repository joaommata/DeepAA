import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt

# Set device to CPU for M2 MacBook
device = torch.device('cpu')

class ArchetypalAnalysisLayer(nn.Module):
    """
    Archetypal Analysis Layer that learns K archetypes
    X ≈ C * A where C are archetypes and A are simplex coefficients
    """
    def __init__(self, n_archetypes):
        super().__init__()
        self.n_archetypes = n_archetypes
        
    def forward(self, x, A, B):
        """
        x: input data (batch_size, features)
        A: archetype coefficients (batch_size, n_archetypes) - simplex
        B: data coefficients (batch_size, n_archetypes) - simplex for computing archetypes
        Returns: reconstruction and archetypes
        """
        # Normalize B across batch dimension to form proper convex combinations
        B_normalized = B / (B.sum(dim=0, keepdim=True) + 1e-8)  # (batch_size, n_archetypes)
        
        # Compute archetypes: C = X^T * B_normalized
        # Each archetype is a convex combination of data points
        archetypes = torch.matmul(x.t(), B_normalized)  # (features, n_archetypes)
        
        # Reconstruct: X_hat = A * C^T
        # Each data point is a convex combination of archetypes
        reconstruction = torch.matmul(A, archetypes.t())  # (batch_size, features)
        
        return reconstruction, archetypes.t()  # return (batch_size, features), (n_archetypes, features)


class DeepArchetypalAnalysis(nn.Module):
    """
    Deep Archetypal Analysis Network
    Encoder: X -> Z (latent space)
    AA Layer: learns archetypes in latent space
    Decoder: Z -> X_hat (reconstruction)
    """
    def __init__(self, input_dim=784, latent_dim=32, n_archetypes=10, hidden_dims=[512, 256]):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_archetypes = n_archetypes
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim)
            ])
            prev_dim = h_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim)
            ])
            prev_dim = h_dim
        decoder_layers.extend([
            nn.Linear(prev_dim, input_dim),
            nn.Sigmoid()
        ])
        self.decoder = nn.Sequential(*decoder_layers)
        
        # AA components - output simplex coefficients
        self.A_network = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_archetypes)
        )
        
        self.B_network = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, n_archetypes)
        )
        
        self.aa_layer = ArchetypalAnalysisLayer(n_archetypes)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # Encode
        z = self.encoder(x)
        
        # Compute simplex coefficients
        A_logits = self.A_network(z)
        A = torch.softmax(A_logits, dim=1)  # (batch_size, n_archetypes)
        
        B_logits = self.B_network(z)
        B = torch.softmax(B_logits, dim=0)  # (batch_size, n_archetypes) then normalized
        
        # AA in latent space
        z_recon, archetypes_latent = self.aa_layer(z, A, B)
        
        # Decode
        x_recon = self.decoder(z_recon)
        
        return x_recon, z, z_recon, archetypes_latent, A, B


def train_deep_aa(model, train_loader, epochs=20, lr=1e-3):
    """Train Deep AA model"""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    
    history = {'loss': [], 'recon_loss': [], 'aa_loss': []}
    
    for epoch in range(epochs):
        total_loss = 0
        total_recon = 0
        total_aa = 0
        
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.view(-1, 784).to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            x_recon, z, z_recon, archetypes, A, B = model(data)
            
            # Reconstruction loss
            recon_loss = nn.functional.mse_loss(x_recon, data)
            
            # AA loss (latent space reconstruction)
            aa_loss = nn.functional.mse_loss(z_recon, z)
            
            # Total loss
            loss = recon_loss + 0.5 * aa_loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_aa += aa_loss.item()
        
        avg_loss = total_loss / len(train_loader)
        avg_recon = total_recon / len(train_loader)
        avg_aa = total_aa / len(train_loader)
        
        history['loss'].append(avg_loss)
        history['recon_loss'].append(avg_recon)
        history['aa_loss'].append(avg_aa)
        
        print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Recon: {avg_recon:.4f}, AA: {avg_aa:.4f}')
    
    return history


def visualize_results(model, test_loader, n_samples=10):
    """Visualize reconstructions and archetypes"""
    model.eval()
    
    # Get a batch
    data, labels = next(iter(test_loader))
    data = data.view(-1, 784).to(device)
    
    with torch.no_grad():
        x_recon, z, z_recon, archetypes_latent, A, B = model(data)
        
        # Decode archetypes
        archetypes_decoded = model.decoder(archetypes_latent)
    
    # Plot original vs reconstruction
    fig, axes = plt.subplots(3, n_samples, figsize=(15, 5))
    
    for i in range(n_samples):
        # Original
        axes[0, i].imshow(data[i].cpu().reshape(28, 28), cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=10)
        
        # Reconstruction
        axes[1, i].imshow(x_recon[i].cpu().reshape(28, 28), cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=10)
    
    # Plot archetypes
    n_archetypes = min(n_samples, archetypes_decoded.size(0))
    for i in range(n_archetypes):
        axes[2, i].imshow(archetypes_decoded[i].cpu().reshape(28, 28), cmap='gray')
        axes[2, i].axis('off')
        if i == 0:
            axes[2, i].set_title('Archetypes', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('deep_aa_results.png', dpi=150, bbox_inches='tight')
    print("Results saved to 'deep_aa_results.png'")
    plt.show()


def main():
    # Load MNIST
    print("Loading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Create model
    print("\nInitializing Deep Archetypal Analysis model...")
    model = DeepArchetypalAnalysis(
        input_dim=784,
        latent_dim=32,
        n_archetypes=10,
        hidden_dims=[512, 256]
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    print("\nTraining...")
    history = train_deep_aa(model, train_loader, epochs=20, lr=1e-3)
    
    # Visualize
    print("\nGenerating visualizations...")
    visualize_results(model, test_loader)
    
    # Plot training history
    plt.figure(figsize=(10, 4))
    plt.plot(history['loss'], label='Total Loss')
    plt.plot(history['recon_loss'], label='Reconstruction Loss')
    plt.plot(history['aa_loss'], label='AA Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    print("Training history saved to 'training_history.png'")
    plt.show()
    
    return model, history


if __name__ == '__main__':
    model, history = main()