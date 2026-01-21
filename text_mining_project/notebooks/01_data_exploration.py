"""
Data Exploration and Analysis
Analyze the training dataset for text mining project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Load data
df = pd.read_csv('/home/ubuntu/text_mining_project/data/training_data.csv')

print("=" * 80)
print("DATASET OVERVIEW")
print("=" * 80)
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nFirst few rows:")
print(df.head(10))

print("\n" + "=" * 80)
print("CLASS DISTRIBUTION")
print("=" * 80)
print(f"\nLabel distribution:")
print(df['label'].value_counts())
print(f"\nLabel proportions:")
print(df['label'].value_counts(normalize=True))

# Text statistics
print("\n" + "=" * 80)
print("TEXT STATISTICS")
print("=" * 80)

df['text_length'] = df['text'].str.len()
df['word_count'] = df['text'].str.split().str.len()
df['sentence_count'] = df['text'].str.count(r'[.!?]')

print(f"\nText Length Statistics:")
print(df['text_length'].describe())

print(f"\nWord Count Statistics:")
print(df['word_count'].describe())

print(f"\nSentence Count Statistics:")
print(df['sentence_count'].describe())

# Statistics by class
print("\n" + "=" * 80)
print("STATISTICS BY CLASS")
print("=" * 80)

for label in [0, 1]:
    label_name = "Informative" if label == 1 else "Empty/Hollow"
    subset = df[df['label'] == label]
    print(f"\n{label_name} texts (label={label}):")
    print(f"  Count: {len(subset)}")
    print(f"  Avg text length: {subset['text_length'].mean():.1f}")
    print(f"  Avg word count: {subset['word_count'].mean():.1f}")
    print(f"  Avg sentence count: {subset['sentence_count'].mean():.1f}")

# Visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Class distribution
ax = axes[0, 0]
df['label'].value_counts().plot(kind='bar', ax=ax, color=['#FF6B6B', '#4ECDC4'])
ax.set_title('Class Distribution', fontsize=12, fontweight='bold')
ax.set_xlabel('Class (0=Empty, 1=Informative)')
ax.set_ylabel('Count')
ax.set_xticklabels(['Empty', 'Informative'], rotation=0)

# Text length distribution
ax = axes[0, 1]
df.boxplot(column='text_length', by='label', ax=ax)
ax.set_title('Text Length Distribution by Class', fontsize=12, fontweight='bold')
ax.set_xlabel('Class (0=Empty, 1=Informative)')
ax.set_ylabel('Text Length (characters)')
plt.sca(ax)
plt.xticks([1, 2], ['Empty', 'Informative'])

# Word count distribution
ax = axes[1, 0]
df.boxplot(column='word_count', by='label', ax=ax)
ax.set_title('Word Count Distribution by Class', fontsize=12, fontweight='bold')
ax.set_xlabel('Class (0=Empty, 1=Informative)')
ax.set_ylabel('Word Count')
plt.sca(ax)
plt.xticks([1, 2], ['Empty', 'Informative'])

# Sentence count distribution
ax = axes[1, 1]
df.boxplot(column='sentence_count', by='label', ax=ax)
ax.set_title('Sentence Count Distribution by Class', fontsize=12, fontweight='bold')
ax.set_xlabel('Class (0=Empty, 1=Informative)')
ax.set_ylabel('Sentence Count')
plt.sca(ax)
plt.xticks([1, 2], ['Empty', 'Informative'])

plt.tight_layout()
plt.savefig('/home/ubuntu/text_mining_project/notebooks/data_distribution.png', dpi=100, bbox_inches='tight')
print("\n Saved: data_distribution.png")

# Word frequency analysis
print("\n" + "=" * 80)
print("WORD FREQUENCY ANALYSIS")
print("=" * 80)

def get_top_words(texts, n=20):
    """Extract and count words from texts"""
    words = []
    for text in texts:
        # Simple tokenization
        tokens = re.findall(r'\b[a-zàâäéèêëïîôöùûüœæçñ]+\b', text.lower())
        words.extend(tokens)
    return Counter(words).most_common(n)

print("\nTop 20 words in Informative texts:")
informative_words = get_top_words(df[df['label'] == 1]['text'].tolist(), 20)
for word, count in informative_words:
    print(f"  {word:20s} : {count:3d}")

print("\nTop 20 words in Empty texts:")
empty_words = get_top_words(df[df['label'] == 0]['text'].tolist(), 20)
for word, count in empty_words:
    print(f"  {word:20s} : {count:3d}")

# Save statistics
stats = {
    'total_samples': len(df),
    'informative_count': (df['label'] == 1).sum(),
    'empty_count': (df['label'] == 0).sum(),
    'avg_text_length': df['text_length'].mean(),
    'avg_word_count': df['word_count'].mean(),
}

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
for key, value in stats.items():
    print(f"{key:25s}: {value:.2f}" if isinstance(value, float) else f"{key:25s}: {value}")

print("\n Data exploration complete")
