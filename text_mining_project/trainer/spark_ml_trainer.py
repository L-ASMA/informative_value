"""
Spark MLlib Text Mining Pipeline
Trains ML baseline model with TF-IDF and Logistic Regression
"""

import os
import sys
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, CountVectorizer, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql.functions import col, when
import pandas as pd

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("TextMiningML") \
    .config("spark.sql.shuffle.partitions", "4") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("=" * 80)
print("SPARK ML PIPELINE - TEXT MINING")
print("=" * 80)

# Load data
print("\n[1/6] Loading training data...")
csv_path = "/home/ubuntu/text_mining_project/data/training_data.csv"
df = spark.read.csv(csv_path, header=True, inferSchema=True)
print(f" Loaded {df.count()} samples")

# Display sample data
print("\nSample data:")
df.show(5, truncate=50)

# Convert label to numeric if needed
df = df.withColumn("label", col("label").cast("double"))

# Split data into train/val/test
print("\n[2/6] Splitting data (70% train, 15% val, 15% test)...")
train_df, val_test_df = df.randomSplit([0.7, 0.3], seed=42)
val_df, test_df = val_test_df.randomSplit([0.5, 0.5], seed=42)

print(f" Train: {train_df.count()} samples")
print(f" Val: {val_df.count()} samples")
print(f" Test: {test_df.count()} samples")

# Build Spark ML Pipeline
print("\n[3/6] Building Spark ML Pipeline...")

# Step 1: Tokenization
tokenizer = RegexTokenizer(
    inputCol="text",
    outputCol="tokens",
    pattern=r"\b[a-zàâäéèêëïîôöùûüœæçñ]+\b",
    gaps=False,
    toLowercase=True
)

# Step 2: Stop words removal (French)
french_stopwords = [
    "le", "la", "les", "de", "des", "un", "une", "et", "à", "au", "aux",
    "en", "du", "d", "l", "c", "est", "pour", "par", "avec", "sans",
    "sur", "dans", "ou", "mais", "donc", "car", "si", "que", "qui",
    "où", "quand", "comment", "pourquoi", "quel", "ce", "cet", "cette",
    "ces", "mon", "ton", "son", "notre", "votre", "leur", "je", "tu",
    "il", "nous", "vous", "ils", "elles", "moi", "toi", "lui", "nous",
    "vous", "eux", "elles"
]

stopwords_remover = StopWordsRemover(
    inputCol="tokens",
    outputCol="filtered",
    stopWords=french_stopwords
)

# Step 3: Count Vectorization (instead of HashingTF for interpretability)
count_vectorizer = CountVectorizer(
    inputCol="filtered",
    outputCol="tf",
    vocabSize=2**18,  # 262,144 features
    minDF=1,
    minTF=1
)

# Step 4: IDF
idf = IDF(
    inputCol="tf",
    outputCol="tfidf",
    minDocFreq=1
)

# Step 5: Logistic Regression
lr = LogisticRegression(
    featuresCol="tfidf",
    labelCol="label",
    maxIter=100,
    regParam=0.01,
    elasticNetParam=0.0,
    probabilityCol="probability",
    rawPredictionCol="rawPrediction"
)

# Create pipeline
pipeline = Pipeline(stages=[
    tokenizer,
    stopwords_remover,
    count_vectorizer,
    idf,
    lr
])

print(" Pipeline stages:")
for i, stage in enumerate(pipeline.getStages(), 1):
    print(f"  {i}. {stage.__class__.__name__}")

# Train pipeline
print("\n[4/6] Training Spark ML Pipeline...")
model = pipeline.fit(train_df)
print(" Pipeline trained successfully")

# Make predictions on validation set
print("\n[5/6] Evaluating model on validation set...")
val_predictions = model.transform(val_df)

# Show sample predictions
print("\nSample predictions:")
val_predictions.select("text", "label", "prediction", "probability").show(5, truncate=50)

# Evaluate model
binary_evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

multiclass_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction"
)

auc = binary_evaluator.evaluate(val_predictions)
accuracy = multiclass_evaluator.evaluate(val_predictions, {multiclass_evaluator.metricName: "accuracy"})
precision = multiclass_evaluator.evaluate(val_predictions, {multiclass_evaluator.metricName: "weightedPrecision"})
recall = multiclass_evaluator.evaluate(val_predictions, {multiclass_evaluator.metricName: "weightedRecall"})
f1 = multiclass_evaluator.evaluate(val_predictions, {multiclass_evaluator.metricName: "f1"})

print(f"\nValidation Metrics:")
print(f"  AUC-ROC: {auc:.4f}")
print(f"  Accuracy: {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall: {recall:.4f}")
print(f"  F1-Score: {f1:.4f}")

# Evaluate on test set
print("\n[6/6] Evaluating model on test set...")
test_predictions = model.transform(test_df)

test_auc = binary_evaluator.evaluate(test_predictions)
test_accuracy = multiclass_evaluator.evaluate(test_predictions, {multiclass_evaluator.metricName: "accuracy"})
test_precision = multiclass_evaluator.evaluate(test_predictions, {multiclass_evaluator.metricName: "weightedPrecision"})
test_recall = multiclass_evaluator.evaluate(test_predictions, {multiclass_evaluator.metricName: "weightedRecall"})
test_f1 = multiclass_evaluator.evaluate(test_predictions, {multiclass_evaluator.metricName: "f1"})

print(f"\nTest Metrics:")
print(f"  AUC-ROC: {test_auc:.4f}")
print(f"  Accuracy: {test_accuracy:.4f}")
print(f"  Precision: {test_precision:.4f}")
print(f"  Recall: {test_recall:.4f}")
print(f"  F1-Score: {test_f1:.4f}")

# Save model
print("\n[7/7] Saving model...")
model_path = "/home/ubuntu/text_mining_project/models/ml_spark/pipeline_model"
model.write().overwrite().save(model_path)
print(f" Model saved to {model_path}")

# Extract and save vocabulary and coefficients for interpretability
print("\nExtracting model interpretability information...")
cv_model = model.stages[2]  # CountVectorizer model
vocabulary = cv_model.vocabulary
lr_model = model.stages[4]  # LogisticRegression model
coefficients = lr_model.coefficients.toArray()
intercept = lr_model.intercept

# Create interpretability dataframe
top_features_count = 20
top_indices = coefficients.argsort()[-top_features_count:][::-1]
bottom_indices = coefficients.argsort()[:top_features_count]

interpretability_data = {
    'top_positive_features': [(vocabulary[i], float(coefficients[i])) for i in top_indices],
    'top_negative_features': [(vocabulary[i], float(coefficients[i])) for i in bottom_indices],
    'intercept': float(intercept),
    'vocabulary_size': len(vocabulary)
}

# Save interpretability data
import json
interpretability_path = "/home/ubuntu/text_mining_project/models/ml_spark/interpretability.json"
with open(interpretability_path, 'w') as f:
    json.dump(interpretability_data, f, indent=2, ensure_ascii=False)

print(f" Interpretability data saved to {interpretability_path}")

print("\n" + "=" * 80)
print("TOP 20 POSITIVE FEATURES (Informative indicators)")
print("=" * 80)
for feature, coef in interpretability_data['top_positive_features']:
    print(f"  {feature:20s} : {coef:8.4f}")

print("\n" + "=" * 80)
print("TOP 20 NEGATIVE FEATURES (Empty indicators)")
print("=" * 80)
for feature, coef in interpretability_data['top_negative_features']:
    print(f"  {feature:20s} : {coef:8.4f}")

print("\n" + "=" * 80)
print(" SPARK ML TRAINING COMPLETE")
print("=" * 80)

spark.stop()
