"""
Deep Learning Text Mining Model (Improved)
Trains a PyTorch model with Embedding + BiLSTM for text classification
"""

import os
import re
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pickle

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'embedding_dim': 128,
    'hidden_dim': 256,
    'num_layers': 2,
    'dropout': 0.4,
    'batch_size': 8,
    'num_epochs': 100,
    'learning_rate': 0.0005,
    'weight_decay': 1e-4,
    'max_seq_length': 150,
    'vocab_size': 5000,
}

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

print("=" * 80)
print("DEEP LEARNING TEXT MINING MODEL (IMPROVED)")
print("=" * 80)

# Load data
print("\n[1/7] Loading data...")
df = pd.read_csv('/home/ubuntu/text_mining_project/data/training_data.csv')
print(f" Loaded {len(df)} samples")
print(f"  Class distribution: {df['label'].value_counts().to_dict()}")

# Build vocabulary
print("\n[2/7] Building vocabulary...")

def preprocess_text(text):
    """Preprocess text"""
    text = text.lower()
    text = re.sub(r"[^a-zàâäéèêëïîôöùûüœæçñ\s]", "", text)
    tokens = text.split()
    return tokens

# Collect all tokens
all_tokens = []
for text in df['text']:
    tokens = preprocess_text(text)
    all_tokens.extend(tokens)

# Build vocabulary
from collections import Counter
token_counts = Counter(all_tokens)
# Keep top vocab_size tokens
vocab = {token: idx + 2 for idx, (token, count) in enumerate(
    sorted(token_counts.items(), key=lambda x: x[1], reverse=True)[:CONFIG['vocab_size']]
)}
vocab['<PAD>'] = 0
vocab['<UNK>'] = 1

print(f" Vocabulary size: {len(vocab)}")

# ============================================================================
# DATASET CLASS
# ============================================================================

class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_seq_length):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_seq_length = max_seq_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize
        tokens = preprocess_text(text)
        
        # Convert to indices
        indices = []
        for token in tokens:
            if token in self.vocab:
                indices.append(self.vocab[token])
            else:
                indices.append(self.vocab['<UNK>'])
        
        # Pad or truncate
        if len(indices) < self.max_seq_length:
            indices = indices + [self.vocab['<PAD>']] * (self.max_seq_length - len(indices))
        else:
            indices = indices[:self.max_seq_length]
        
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.float)

# ============================================================================
# MODEL DEFINITION
# ============================================================================

class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
        super(TextClassifier, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.bilstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Attention-like mechanism
        self.attention = nn.Linear(hidden_dim * 2, 1)
        
        # Dense layers
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, 1)
        
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x shape: (batch_size, seq_length)
        embedded = self.embedding(x)  # (batch_size, seq_length, embedding_dim)
        embedded = self.dropout(embedded)
        
        # BiLSTM
        lstm_out, (hidden, cell) = self.bilstm(embedded)  # lstm_out: (batch_size, seq_length, hidden_dim*2)
        
        # Attention weights
        attn_weights = self.attention(lstm_out)  # (batch_size, seq_length, 1)
        attn_weights = torch.softmax(attn_weights, dim=1)  # (batch_size, seq_length, 1)
        
        # Weighted sum
        context = (lstm_out * attn_weights).sum(dim=1)  # (batch_size, hidden_dim*2)
        
        # Also use last output
        last_output = lstm_out[:, -1, :]
        
        # Combine
        combined = context + last_output
        
        # Dense layers with batch norm
        x = self.dropout(combined)
        x = self.relu(self.fc1(x))
        x = self.bn1(x)
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.bn2(x)
        x = self.dropout(x)
        x = self.sigmoid(self.fc3(x))
        
        return x.squeeze()

# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for texts, labels in train_loader:
        texts = texts.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(texts)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)

def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for texts, labels in data_loader:
            texts = texts.to(device)
            labels = labels.to(device)
            
            outputs = model(texts)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            preds = (outputs > 0.5).cpu().numpy()
            probs = outputs.cpu().numpy()
            all_preds.extend(preds)
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    # Calculate AUC
    if len(np.unique(all_labels)) > 1:
        auc = roc_auc_score(all_labels, all_probs)
    else:
        auc = 0.5
    
    return total_loss / len(data_loader), accuracy, precision, recall, f1, auc

# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

print("\n[3/7] Preparing datasets...")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['text'].values, df['label'].values, test_size=0.3, random_state=42, stratify=df['label']
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

print(f" Train: {len(X_train)} samples")
print(f" Val: {len(X_val)} samples")
print(f" Test: {len(X_test)} samples")

# Create datasets
train_dataset = TextDataset(X_train, y_train, vocab, CONFIG['max_seq_length'])
val_dataset = TextDataset(X_val, y_val, vocab, CONFIG['max_seq_length'])
test_dataset = TextDataset(X_test, y_test, vocab, CONFIG['max_seq_length'])

# Create dataloaders
train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

print("\n[4/7] Initializing model...")

# Create model
model = TextClassifier(
    vocab_size=len(vocab),
    embedding_dim=CONFIG['embedding_dim'],
    hidden_dim=CONFIG['hidden_dim'],
    num_layers=CONFIG['num_layers'],
    dropout=CONFIG['dropout']
)
model = model.to(device)

# Calculate class weights for imbalanced data
class_weights = torch.tensor([
    (y_train == 0).sum() / len(y_train),
    (y_train == 1).sum() / len(y_train)
], dtype=torch.float).to(device)
pos_weight = class_weights[0] / class_weights[1]

# Loss and optimizer
criterion = nn.BCEWithLogitsLoss() if False else nn.BCELoss()  # Using BCE
optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

print(f" Model created with {sum(p.numel() for p in model.parameters())} parameters")

# Training loop
print("\n[5/7] Training model...")
best_val_f1 = 0
patience = 15
patience_counter = 0

history = {
    'train_loss': [],
    'val_loss': [],
    'val_accuracy': [],
    'val_precision': [],
    'val_recall': [],
    'val_f1': [],
    'val_auc': []
}

for epoch in range(CONFIG['num_epochs']):
    train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc, val_prec, val_rec, val_f1, val_auc = evaluate(model, val_loader, criterion, device)
    
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['val_accuracy'].append(val_acc)
    history['val_precision'].append(val_prec)
    history['val_recall'].append(val_rec)
    history['val_f1'].append(val_f1)
    history['val_auc'].append(val_auc)
    
    scheduler.step(val_f1)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{CONFIG['num_epochs']}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")
    
    # Early stopping
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        patience_counter = 0
        # Save best model
        torch.save(model.state_dict(), '/home/ubuntu/text_mining_project/models/dl/best_model.pt')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

print(" Training complete")

# Load best model
model.load_state_dict(torch.load('/home/ubuntu/text_mining_project/models/dl/best_model.pt'))

# Evaluate on test set
print("\n[6/7] Evaluating on test set...")
test_loss, test_acc, test_prec, test_rec, test_f1, test_auc = evaluate(model, test_loader, criterion, device)

print(f"\nTest Metrics:")
print(f"  Loss: {test_loss:.4f}")
print(f"  Accuracy: {test_acc:.4f}")
print(f"  Precision: {test_prec:.4f}")
print(f"  Recall: {test_rec:.4f}")
print(f"  F1-Score: {test_f1:.4f}")
print(f"  AUC-ROC: {test_auc:.4f}")

# Save model and vocabulary
print("\n[7/7] Saving model and vocabulary...")

# Save model
torch.save(model.state_dict(), '/home/ubuntu/text_mining_project/models/dl/model.pt')
print(" Model saved to models/dl/model.pt")

# Save vocabulary
with open('/home/ubuntu/text_mining_project/models/dl/vocab.pkl', 'wb') as f:
    pickle.dump(vocab, f)
print(" Vocabulary saved to models/dl/vocab.pkl")

# Save config
with open('/home/ubuntu/text_mining_project/models/dl/config.json', 'w') as f:
    json.dump(CONFIG, f, indent=2)
print(" Config saved to models/dl/config.json")

# Save training history
with open('/home/ubuntu/text_mining_project/models/dl/training_history.json', 'w') as f:
    json.dump(history, f, indent=2)
print(" Training history saved to models/dl/training_history.json")

print("\n" + "=" * 80)
print(" DEEP LEARNING MODEL TRAINING COMPLETE")
print("=" * 80)
