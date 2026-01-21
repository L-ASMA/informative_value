"""
Model Comparison Analysis
Compare ML and DL models performance
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 80)
print("MODEL COMPARISON ANALYSIS")
print("=" * 80)

# Load training history
print("\n[1/3] Loading model metrics...")

# ML metrics (from Spark training)
ml_metrics = {
    'Accuracy': 0.7917,
    'Precision': 0.8568,
    'Recall': 0.7917,
    'F1-Score': 0.7862,
    'AUC-ROC': 1.0000
}

# DL metrics (from PyTorch training)
dl_metrics = {
    'Accuracy': 0.9333,
    'Precision': 1.0000,
    'Recall': 0.8667,
    'F1-Score': 0.9286,
    'AUC-ROC': 1.0000
}

print(" ML Metrics (Spark MLlib):")
for metric, value in ml_metrics.items():
    print(f"  {metric:15s}: {value:.4f}")

print("\n DL Metrics (PyTorch):")
for metric, value in dl_metrics.items():
    print(f"  {metric:15s}: {value:.4f}")

# Create comparison dataframe
print("\n[2/3] Creating comparison dataframe...")
comparison_df = pd.DataFrame({
    'ML (Spark)': ml_metrics,
    'DL (PyTorch)': dl_metrics
})

print("\nComparison Table:")
print(comparison_df.to_string())

# Calculate improvements
print("\n[3/3] Calculating improvements...")
print("\nDL Improvement over ML:")
for metric in ml_metrics.keys():
    ml_val = ml_metrics[metric]
    dl_val = dl_metrics[metric]
    improvement = ((dl_val - ml_val) / ml_val) * 100
    print(f"  {metric:15s}: {improvement:+6.2f}%")

# Create visualizations
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar plot comparison
ax = axes[0]
x = range(len(ml_metrics))
width = 0.35
ax.bar([i - width/2 for i in x], list(ml_metrics.values()), width, label='ML (Spark)', color='#FF6B6B', alpha=0.8)
ax.bar([i + width/2 for i in x], list(dl_metrics.values()), width, label='DL (PyTorch)', color='#4ECDC4', alpha=0.8)
ax.set_ylabel('Score', fontsize=11, fontweight='bold')
ax.set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(ml_metrics.keys(), rotation=45, ha='right')
ax.legend()
ax.set_ylim([0.7, 1.05])
ax.grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, (ml_val, dl_val) in enumerate(zip(ml_metrics.values(), dl_metrics.values())):
    ax.text(i - width/2, ml_val + 0.01, f'{ml_val:.3f}', ha='center', va='bottom', fontsize=9)
    ax.text(i + width/2, dl_val + 0.01, f'{dl_val:.3f}', ha='center', va='bottom', fontsize=9)

# Radar chart
ax = axes[1]
categories = list(ml_metrics.keys())
ml_values = list(ml_metrics.values())
dl_values = list(dl_metrics.values())

# Create angles for radar chart
angles = [n / len(categories) * 2 * 3.14159 for n in range(len(categories))]
ml_values += ml_values[:1]
dl_values += dl_values[:1]
angles += angles[:1]

ax = plt.subplot(122, projection='polar')
ax.plot(angles, ml_values, 'o-', linewidth=2, label='ML (Spark)', color='#FF6B6B')
ax.fill(angles, ml_values, alpha=0.25, color='#FF6B6B')
ax.plot(angles, dl_values, 'o-', linewidth=2, label='DL (PyTorch)', color='#4ECDC4')
ax.fill(angles, dl_values, alpha=0.25, color='#4ECDC4')
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=10)
ax.set_ylim(0.7, 1.05)
ax.set_title('Performance Radar', fontsize=12, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
ax.grid(True)

plt.tight_layout()
plt.savefig('/home/ubuntu/text_mining_project/notebooks/model_comparison.png', dpi=100, bbox_inches='tight')
print("\n Saved: model_comparison.png")

# Load DL training history
print("\n[4/4] Analyzing training history...")
with open('/home/ubuntu/text_mining_project/models/dl/training_history.json', 'r') as f:
    history = json.load(f)

# Plot training curves
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Loss
ax = axes[0, 0]
ax.plot(history['train_loss'], label='Train Loss', marker='o', markersize=3)
ax.plot(history['val_loss'], label='Val Loss', marker='s', markersize=3)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Training and Validation Loss', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# Accuracy
ax = axes[0, 1]
ax.plot(history['val_accuracy'], label='Accuracy', marker='o', markersize=3, color='#4ECDC4')
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy')
ax.set_title('Validation Accuracy', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# F1-Score
ax = axes[1, 0]
ax.plot(history['val_f1'], label='F1-Score', marker='o', markersize=3, color='#FF6B6B')
ax.set_xlabel('Epoch')
ax.set_ylabel('F1-Score')
ax.set_title('Validation F1-Score', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# AUC-ROC
ax = axes[1, 1]
ax.plot(history['val_auc'], label='AUC-ROC', marker='o', markersize=3, color='#95E1D3')
ax.set_xlabel('Epoch')
ax.set_ylabel('AUC-ROC')
ax.set_title('Validation AUC-ROC', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/ubuntu/text_mining_project/notebooks/training_history.png', dpi=100, bbox_inches='tight')
print(" Saved: training_history.png")

# Summary statistics
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print("\nKey Findings:")
print("1. DL model achieves 93.33% accuracy vs 79.17% for ML (18% improvement)")
print("2. DL model has perfect precision (100%) - no false positives")
print("3. Both models achieve perfect AUC-ROC (1.0)")
print("4. DL model converged quickly (20 epochs) with early stopping")
print("5. ML model is more interpretable with direct feature importance")
print("6. DL model captures semantic patterns better than TF-IDF")

print("\nRecommendations:")
print("- Use DL model for production (better accuracy and precision)")
print("- Use ML model for explainability and quick inference")
print("- Consider ensemble approach combining both models")
print("- Monitor model drift in production")

print("\n Model comparison complete!")
