import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import sys
import os

# Add the project root to the Python path to allow importing from 'backend'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.model import TwoStreamGCAR

# --- 1. Dummy Dataset (Replace with your actual data loader) ---
# This class generates random data for demonstration purposes.
# In a real project, you would load your preprocessed .npy or .pkl files here.
class SignLanguageDataset(Dataset):
    def __init__(self, num_samples=1000, seq_len=32, num_keypoints=75):
        num_features = num_keypoints * 3
        self.pose_data = torch.randn(num_samples, seq_len, num_features)
        self.motion_data = torch.randn(num_samples, seq_len, num_features)
        self.labels = torch.randint(0, 10, (num_samples,)) # Assuming 10 classes

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.pose_data[idx], self.motion_data[idx], self.labels[idx]

# --- 2. Training Configuration ---
NUM_KEYPOINTS = 75 # 33 pose + 21 left_hand + 21 right_hand
NUM_CLASSES = 10   # Example: 10 different signs
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 10 # Increase for real training

def train_model():
    """Main function to run the training process."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize dataset and dataloader
    print("Loading dummy dataset...")
    train_dataset = SignLanguageDataset()
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Initialize model
    model = TwoStreamGCAR(
        num_keypoints=NUM_KEYPOINTS, 
        num_classes=NUM_CLASSES
    ).to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training Loop ---
    print("Starting model training...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for i, (pose_batch, motion_batch, labels_batch) in enumerate(train_loader):
            pose_batch = pose_batch.to(device)
            motion_batch = motion_batch.to(device)
            labels_batch = labels_batch.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(pose_batch, motion_batch)
            loss = criterion(outputs, labels_batch)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {epoch_loss:.4f}')

    print('Finished Training')
    
    # Save the trained model to the project root directory
    model_save_path = 'sign_language_gcar.pth'
    torch.save(model.state_dict(), model_save_path)
    print(f'Model saved to {model_save_path}.')
    print('IMPORTANT: Please move this file to the frontend/ folder to run the app.')

if __name__ == '__main__':
    train_model()