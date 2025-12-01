import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns

class GaussianGenerativeClassifier:
    def __init__(self, lambda_reg=1e-4):
        self.lambda_reg = lambda_reg
        self.priors = None
        self.means = None
        self.covariance = None
        self.covariance_reg = None
        self.classes = None
        self.cov_inv = None
        self.cov_logdet = None
    
    def fit(self, X, y):
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_features = X.shape[1]
        n_samples = len(y)
        
        self.priors = np.zeros(n_classes)
        for i, cls in enumerate(self.classes):
            self.priors[i] = np.sum(y == cls) / n_samples
        
        self.means = np.zeros((n_classes, n_features))
        for i, cls in enumerate(self.classes):
            self.means[i] = np.mean(X[y == cls], axis=0)
        
        self.covariance = np.zeros((n_features, n_features))
        for i in range(n_samples):
            cls_idx = np.where(self.classes == y[i])[0][0]
            diff = X[i] - self.means[cls_idx]
            self.covariance += np.outer(diff, diff)
        self.covariance /= n_samples
        
        self.covariance_reg = self.covariance + self.lambda_reg * np.eye(n_features)
        self.cov_inv = np.linalg.inv(self.covariance_reg)
        self.cov_logdet = np.log(np.linalg.det(self.covariance_reg))
        
        return self
    
    def predict(self, X):
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        n_features = X.shape[1]
        
        log_probs = np.zeros((n_samples, n_classes))
        
        for k in range(n_classes):
            log_probs[:, k] = np.log(self.priors[k])
            for i in range(n_samples):
                diff = X[i] - self.means[k]
                log_likelihood = -0.5 * (n_features * np.log(2 * np.pi) + 
                                        self.cov_logdet + 
                                        diff @ self.cov_inv @ diff.T)
                log_probs[i, k] += log_likelihood
        
        return self.classes[np.argmax(log_probs, axis=1)]
    
    def predict_proba(self, X):
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        n_features = X.shape[1]
        
        log_probs = np.zeros((n_samples, n_classes))
        
        for k in range(n_classes):
            log_probs[:, k] = np.log(self.priors[k])
            for i in range(n_samples):
                diff = X[i] - self.means[k]
                log_likelihood = -0.5 * (n_features * np.log(2 * np.pi) + 
                                        self.cov_logdet + 
                                        diff @ self.cov_inv @ diff.T)
                log_probs[i, k] += log_likelihood
        
        log_probs = log_probs - np.max(log_probs, axis=1, keepdims=True)
        exp_probs = np.exp(log_probs)
        return exp_probs / np.sum(exp_probs, axis=1, keepdims=True)

def load_and_prepare_digits():
    digits = load_digits()
    X, y = digits.data, digits.target
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=42
    )
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def evaluate_generative_model():
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare_digits()
    
    lambda_values = [1e-4, 1e-3, 1e-2, 1e-1]
    val_accuracies = []
    
    print("λ\tValidation Accuracy")
    print("-" * 30)
    
    best_lambda = None
    best_val_acc = 0
    
    for lambda_val in lambda_values:
        model = GaussianGenerativeClassifier(lambda_reg=lambda_val)
        model.fit(X_train, y_train)
        y_val_pred = model.predict(X_val)
        val_acc = accuracy_score(y_val, y_val_pred)
        val_accuracies.append(val_acc)
        
        print(f"{lambda_val}\t{val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_lambda = lambda_val
    
    print(f"\nBest lambda: {best_lambda}")
    
    X_combined = np.vstack([X_train, X_val])
    y_combined = np.concatenate([y_train, y_val])
    
    final_model = GaussianGenerativeClassifier(lambda_reg=best_lambda)
    final_model.fit(X_combined, y_combined)
    
    y_test_pred = final_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    macro_precision = precision_score(y_test, y_test_pred, average='macro', zero_division=0)
    macro_recall = recall_score(y_test, y_test_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_test_pred)
    
    print("\nTest Accuracy: {:.4f}".format(test_accuracy))
    print("Macro Precision: {:.4f}".format(macro_precision))
    print("Macro Recall: {:.4f}".format(macro_recall))
    print("Macro F1-score: {:.4f}".format(macro_f1))
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=final_model.classes, yticklabels=final_model.classes)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.show()
    
    return {
        'lambda_values': lambda_values,
        'val_accuracies': val_accuracies,
        'best_lambda': best_lambda,
        'test_accuracy': test_accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'confusion_matrix': conf_matrix,
        'model': final_model
    }

results_a = evaluate_generative_model()