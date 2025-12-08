import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report)
from numpy.linalg import inv, det, slogdet
class GaussianGenerativeClassifier:
    def __init__(self, lambda_reg=1e-4):
        self.lambda_reg = lambda_reg
        self.classes = None
        self.priors = None
        self.means = None
        self.cov = None
        self.cov_inv = None
        self.cov_logdet = None
        self.n_features = None
    
    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_samples, self.n_features = X.shape
        
        # Calc class priors
        self.priors = np.zeros(n_classes)
        for i, cls in enumerate(self.classes):
            self.priors[i] = np.sum(y == cls) / n_samples
        
        # Calc class means
        self.means = np.zeros((n_classes, self.n_features))
        for i, cls in enumerate(self.classes):
            self.means[i] = np.mean(X[y == cls], axis=0)
        
        # Calc shared cov matrix
        cov = np.zeros((self.n_features, self.n_features))
        for cls in self.classes:
            Xc = X[y == cls]
            diff = Xc - self.means[self.classes == cls][0]
            cov += diff.T @ diff
        cov /= n_samples
        
        # Reg cov matrix
        cov += self.lambda_reg * np.eye(self.n_features)
        
        # save covae matrix and cacl inv log det
        self.cov = cov
        self.cov_inv = inv(cov)
        self.cov_logdet = np.log(det(cov))
        
        return self
    
    def _log_likelihood(self, X):
        X = np.asarray(X)
        n_samples = X.shape[0]
        n_classes = len(self.classes)
        diff = X[:, None, :] - self.means[None, :, :]
        mdist = np.einsum('ijk,kl,ijl->ij', diff, self.cov_inv, diff)

        # Gauss log-likeli
        const = self.n_features * np.log(2 * np.pi) + self.cov_logdet
        log_likelihood = -0.5 * (const + mdist)
        return log_likelihood
    def predict(self, X):
        log_likelihood = self._log_likelihood(X)
        log_prior = np.log(self.priors)
        log_posterior = log_likelihood + log_prior
        class_indices = np.argmax(log_posterior, axis=1)
        return self.classes[class_indices]
    
    def predict_proba(self, X):

        log_likelihood = self._log_likelihood(X)
        log_prior = np.log(self.priors)
        log_posterior = log_likelihood + log_prior
        log_posterior -= np.max(log_posterior, axis=1, keepdims=True)
        exp_probs = np.exp(log_posterior)
        proba = exp_probs / np.sum(exp_probs, axis=1, keepdims=True)
        return proba

def run_part_a_complete():
    print("="*70)
    print("PART A: GAUSSIAN GENERATIVE CLASSIFIER ON DIGITS DATASET")
    print("="*70)
    print("\nLoading  dataset")
    digits = load_digits()
    X, y = digits.data, digits.target
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Number of classes: {len(np.unique(y))} (digits 0-9)")
    print("\n" + "="*70)
    print("DATA SPLITTING (70/15/15)")
    print("="*70)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )
    print(f"\nSplit sizes:")
    print(f"  Training set:   {X_train.shape[0]} samples ({X_train.shape[0]/len(y)*100:.1f}%)")
    print(f"  Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(y)*100:.1f}%)")
    print(f"  Test set:       {X_test.shape[0]} samples ({X_test.shape[0]/len(y)*100:.1f}%)")
    print("\nStandardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    
    print("\n" + "="*70)
    print("HYPERPARAMETER TUNING: COVARIANCE REGULARIZATION (λ)")
    print("="*70)
    lambda_values = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    val_accuracies = []
    print("\nλ\tValidation Accuracy")
    print("-" * 30)
    best_lambda = None
    best_val_acc = 0
    for lambda_val in lambda_values:
        model = GaussianGenerativeClassifier(lambda_reg=lambda_val)
        model.fit(X_train_scaled, y_train)
        y_val_pred = model.predict(X_val_scaled)
        val_acc = accuracy_score(y_val, y_val_pred)
        val_accuracies.append(val_acc)
        print(f"{lambda_val:.4f}\t{val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_lambda = lambda_val
    print(f"\n Best lambda: {best_lambda} with validation accuracy: {best_val_acc:.4f}")
    print("\n" + "="*70)
    print("TRAINING FINAL MODEL")
    print("="*70)
    X_combined = np.vstack([X_train_scaled, X_val_scaled])
    y_combined = np.concatenate([y_train, y_val])
    final_model = GaussianGenerativeClassifier(lambda_reg=best_lambda)
    final_model.fit(X_combined, y_combined)
    print(f"Final model trained on {X_combined.shape[0]} samples")
    print(f"Number of features: {final_model.n_features}")
    print(f"Classes: {final_model.classes}")
    print("\n" + "="*70)
    print("TEST Part Results")
    print("="*70)
    y_test_pred = final_model.predict(X_test_scaled)
    y_test_proba = final_model.predict_proba(X_test_scaled)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    macro_precision = precision_score(y_test, y_test_pred, average='macro', zero_division=0)
    macro_recall = recall_score(y_test, y_test_pred, average='macro', zero_division=0)
    macro_f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_test_pred)
    class_report = classification_report(y_test, y_test_pred, 
                                        target_names=[str(i) for i in final_model.classes])
    
    print(f"\nTest Accuracy:       {test_accuracy:.4f}")
    print(f"Macro Precision:     {macro_precision:.4f}")
    print(f"Macro Recall:        {macro_recall:.4f}")
    print(f"Macro F1-score:      {macro_f1:.4f}")
    
    # Plotting part
    print("\n" + "="*70)
    print("CONFIDENCE ANALYSIS WITH HISTOGRAMS")
    print("="*70)
    confidence_scores = np.max(y_test_proba, axis=1)
    correct_predictions = (y_test_pred == y_test)
    print(f"\nOverall Confidence Statistics:")
    print(f"  Mean confidence:                   {np.mean(confidence_scores):.4f}")
    print(f"  Median confidence:                 {np.median(confidence_scores):.4f}")
    print(f"  Standard deviation:                {np.std(confidence_scores):.4f}")
    print(f"  Min confidence:                    {np.min(confidence_scores):.4f}")
    print(f"  Max confidence:                    {np.max(confidence_scores):.4f}")
    print(f"\nConfidence by Prediction Correctness:")
    print(f"  Correct predictions (n={np.sum(correct_predictions)}):")
    print(f"    Mean confidence:                 {np.mean(confidence_scores[correct_predictions]):.4f}")
    print(f"    Median confidence:               {np.median(confidence_scores[correct_predictions]):.4f}")
    print(f"  Incorrect predictions (n={np.sum(~correct_predictions)}):")
    print(f"    Mean confidence:                 {np.mean(confidence_scores[~correct_predictions]):.4f}")
    print(f"    Median confidence:               {np.median(confidence_scores[~correct_predictions]):.4f}")
    print(f"\nConfidence Statistics by Digit Class:")
    print("Digit\tN\tAcc\tAvg Conf\tAvg Conf (Corr)\tAvg Conf (Incorr)")
    print("-" * 80)
    
    confidence_stats = {}
    for digit in range(10):
        class_mask = (y_test == digit)
        class_confidences = confidence_scores[class_mask]
        class_correct = correct_predictions[class_mask]
        n_samples = np.sum(class_mask)
        n_correct = np.sum(class_correct)
        n_incorrect = np.sum(~class_correct)
        avg_conf_all = np.mean(class_confidences) if n_samples > 0 else 0
        avg_conf_correct = np.mean(class_confidences[class_correct]) if n_correct > 0 else 0
        avg_conf_incorrect = np.mean(class_confidences[~class_correct]) if n_incorrect > 0 else 0
        accuracy = n_correct / n_samples if n_samples > 0 else 0
        confidence_stats[digit] = {
            'n_samples': n_samples,
            'accuracy': accuracy,
            'avg_conf_all': avg_conf_all,
            'avg_conf_correct': avg_conf_correct,
            'avg_conf_incorrect': avg_conf_incorrect
        }
        print(f"{digit}\t{n_samples}\t{accuracy:.3f}\t{avg_conf_all:.3f}\t\t{avg_conf_correct:.3f}\t\t{avg_conf_incorrect:.3f}")
    print("\n" + "="*70)
    print("Plots")
    print("="*70)
    fig = plt.figure(figsize=(18, 12))
    
    # 1. Hyperparameters testing
    ax1 = plt.subplot(2, 3, 1)
    ax1.semilogx(lambda_values, val_accuracies, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Regularization Strength (λ)')
    ax1.set_ylabel('Validation Accuracy')
    ax1.set_title('Hyperparameter Tuning: λ vs Accuracy')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(lambda_values)
    ax1.set_xticklabels([f'{val:.4f}' for val in lambda_values])
    
    # 2. Conf matx
    ax2 = plt.subplot(2, 3, 2)
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', ax=ax2,
                xticklabels=final_model.classes, yticklabels=final_model.classes)
    ax2.set_title(f'Confusion Matrix\nTest Accuracy: {test_accuracy:.3f}')
    ax2.set_xlabel('Predicted Label')
    ax2.set_ylabel('True Label')
    
    # 3. Overall confidence Histo
    ax3 = plt.subplot(2, 3, 3)
    n, bins, patches = ax3.hist(confidence_scores, bins=30, alpha=0.7, color='blue', edgecolor='black')
    ax3.axvline(x=np.mean(confidence_scores), color='red', linestyle='--', 
                linewidth=2, label=f'Mean: {np.mean(confidence_scores):.3f}')
    ax3.set_xlabel('Confidence Score')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Overall Confidence Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Confidence by correctness Histo
    ax4 = plt.subplot(2, 3, 4)
    ax4.hist(confidence_scores[correct_predictions], bins=30, alpha=0.7, 
             color='green', edgecolor='black', label='Correct Predictions')
    ax4.hist(confidence_scores[~correct_predictions], bins=30, alpha=0.7, 
             color='red', edgecolor='black', label='Incorrect Predictions')
    ax4.set_xlabel('Confidence Score')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Confidence Distribution by Prediction Correctness')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. each class confidence and acc
    ax5 = plt.subplot(2, 3, 5)
    conf_by_class = [confidence_stats[digit]['avg_conf_all'] for digit in range(10)]
    acc_by_class = [confidence_stats[digit]['accuracy'] for digit in range(10)]
    scatter = ax5.scatter(conf_by_class, acc_by_class, s=100, alpha=0.7)
    for digit in range(10):
        ax5.annotate(str(digit), (conf_by_class[digit], acc_by_class[digit]), fontsize=10)
    ax5.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Perfect Calibration')
    ax5.set_xlabel('Average Confidence')
    ax5.set_ylabel('Accuracy')
    ax5.set_title('Confidence vs Accuracy by Digit Class')
    ax5.grid(True, alpha=0.3)
    ax5.legend()
    
    
    ax6 = plt.subplot(2, 3, 6)
    composite_image = np.zeros((8, 24))
    for i in range(3):
        mean_image = final_model.means[i].reshape(8, 8)
        composite_image[:, i*8:(i+1)*8] = mean_image
    im = ax6.imshow(composite_image, cmap='gray', aspect='auto')
    ax6.set_title('Mean Images for Digits 0, 1, 2')
    ax6.set_xticks([4, 12, 20])
    ax6.set_xticklabels(['Digit 0', 'Digit 1', 'Digit 2'])
    ax6.set_yticks([])
    fig.colorbar(im, ax=ax6, orientation='vertical')
    plt.suptitle('Gaussian Generative Classifier: Complete Analysis', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()
    print("\n histogram for each digit...")
    
    fig, axes = plt.subplots(5, 2, figsize=(15, 20))
    axes = axes.flatten()
    for digit in range(10):
        ax = axes[digit]
        class_mask = (y_test == digit)
        class_confidences = confidence_scores[class_mask]
        class_correct = correct_predictions[class_mask]
        if np.sum(class_correct) > 0:
            ax.hist(class_confidences[class_correct], bins=20, alpha=0.7, 
                   color='green', edgecolor='black', label=f'Correct (n={np.sum(class_correct)})')
        if np.sum(~class_correct) > 0:
            ax.hist(class_confidences[~class_correct], bins=20, alpha=0.7, 
                   color='red', edgecolor='black', label=f'Incorrect (n={np.sum(~class_correct)})')
        ax.set_xlabel('Confidence')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Digit {digit} (Total: {np.sum(class_mask)})')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.suptitle('Confidence Distributions for All 10 Digits\n(Green=Correct, Red=Incorrect)', 
                fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()
   
    print("\n calibration curve")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    bins = np.linspace(0.5, 1.0, 11)
    bin_accuracies = []
    bin_means = []
    bin_counts = []
    for i in range(len(bins)-1):
        bin_mask = (confidence_scores >= bins[i]) & (confidence_scores < bins[i+1])
        if np.sum(bin_mask) > 0:
            bin_accuracy = np.mean(correct_predictions[bin_mask])
            bin_accuracies.append(bin_accuracy)
            bin_counts.append(np.sum(bin_mask))
            bin_means.append((bins[i] + bins[i+1]) / 2)
    ax1.plot(bin_means, bin_accuracies, 'bo-', linewidth=2, markersize=8, label='Actual Accuracy')
    ax1.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Calibration')
    ax1.set_xlabel('Predicted Confidence (Bin Center)')
    ax1.set_ylabel('Actual Accuracy in Bin')
    ax1.set_title('Confidence Calibration Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ece = 0
    total_samples = len(confidence_scores)
    for i in range(len(bin_accuracies)):
        ece += (bin_counts[i] / total_samples) * abs(bin_accuracies[i] - bin_means[i])

    bars = ax2.bar(bin_means, bin_counts, width=0.045, alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Confidence Bin Center')
    ax2.set_ylabel('Number of Samples')
    ax2.set_title(f'Distribution of Confidence Scores\nECE: {ece:.4f}')
    ax2.grid(True, alpha=0.3, axis='y')
    for bar, count in zip(bars, bin_counts):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + max(bin_counts)*0.01,
                f'{count}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.show()
    
 
    print("\n" + "="*70)
    print(" CONFUSION PATTERN")
    print("="*70)
    confusion_pairs = []
    for i in range(10):
        for j in range(10):
            if i != j and conf_matrix[i, j] > 0:
                confusion_pairs.append((i, j, conf_matrix[i, j]))
    confusion_pairs.sort(key=lambda x: x[2], reverse=True)
    print(f"\nTop 5 Most Confused Digit Pairs (True → Predicted):")
    print("Pair\tMisclassifications\tAvg Confidence")
    print("-" * 50)
    
    for i, j, count in confusion_pairs[:5]:
        misclass_mask = (y_test == i) & (y_test_pred == j)
        if np.sum(misclass_mask) > 0:
            avg_conf = np.mean(confidence_scores[misclass_mask])
            print(f"{i} → {j}\t{count}\t\t\t{avg_conf:.3f}")
        else:
            print(f"{i} → {j}\t{count}")
    print("\n confusion pattern plots")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    im1 = ax1.imshow(conf_matrix, cmap='YlOrRd')
    ax1.set_title('Confusion Matrix Heatmap')
    ax1.set_xlabel('Predicted Digit')
    ax1.set_ylabel('True Digit')
    ax1.set_xticks(range(10))
    ax1.set_yticks(range(10))
    ax1.set_xticklabels(range(10))
    ax1.set_yticklabels(range(10))
    fig.colorbar(im1, ax=ax1, label='Count')

    for i in range(10):
        for j in range(10):
            if conf_matrix[i, j] > 0:
                ax1.text(j, i, str(conf_matrix[i, j]),
                        ha='center', va='center', color='black', fontsize=8)
    conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
    im2 = ax2.imshow(conf_matrix_norm, cmap='YlOrRd')
    ax2.set_title('Normalized Confusion Matrix (by row)')
    ax2.set_xlabel('Predicted Digit')
    ax2.set_ylabel('True Digit')
    ax2.set_xticks(range(10))
    ax2.set_yticks(range(10))
    ax2.set_xticklabels(range(10))
    ax2.set_yticklabels(range(10))
    fig.colorbar(im2, ax=ax2, label='Proportion')

    for i in range(10):
        for j in range(10):
            if conf_matrix_norm[i, j] > 0.01:  # Only show if > 1%
                ax2.text(j, i, f'{conf_matrix_norm[i, j]:.2f}',
                        ha='center', va='center', color='black', fontsize=8)
    
    plt.suptitle('Digit Confusion Analysis', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()

    print("\n" + "="*70)
    print("MODEL DISCUSSION AND INSIGHTS")
    print("="*70)
    print(f"\n1. REGULARIZATION IMPACT (λ={best_lambda}):")
    print(f"   • λ too small ({min(lambda_values)}): May cause numerical instability")
    print(f"   • λ too large ({max(lambda_values)}): May underfit by oversmoothing")
    print(f"   • Optimal λ: {best_lambda} balances stability and performance")
    print(f"\n2. CONFIDENCE-ACCURACY RELATIONSHIP:")
    conf_acc_gap = np.mean(confidence_scores) - test_accuracy
    if conf_acc_gap > 0.05:
        print(f"   • Model is overconfident (gap: {conf_acc_gap:.3f})")
    elif conf_acc_gap < -0.05:
        print(f"   • Model is underconfident (gap: {conf_acc_gap:.3f})")
    else:
        print(f"   • Model is well-calibrated (gap: {conf_acc_gap:.3f})")
    print(f"\n3. MOST CONFIDENT DIGITS:")
    sorted_digits_by_conf = sorted([(d, stats['avg_conf_all']) for d, stats in confidence_stats.items()], 
                                  key=lambda x: x[1], reverse=True)
    for digit, conf in sorted_digits_by_conf[:3]:
        print(f"   • Digit {digit}: avg confidence = {conf:.3f}, accuracy = {confidence_stats[digit]['accuracy']:.3f}")
    print(f"\n4. LEAST CONFIDENT DIGITS:")
    for digit, conf in sorted_digits_by_conf[-3:]:
        print(f"   • Digit {digit}: avg confidence = {conf:.3f}, accuracy = {confidence_stats[digit]['accuracy']:.3f}")
    print(f"\n5. CONFUSION ANALYSIS:")
    if len(confusion_pairs) > 0:
        print(f"   • Most confused pair: {confusion_pairs[0][0]} → {confusion_pairs[0][1]}")
        print(f"   • Possible reasons: Similar shapes (e.g., 3↔8, 1↔7, 5↔6)")
    else:
        print(f"   • No significant confusion patterns detected")
    print(f"\n6. COVARIANCE REGULARIZATION EFFECT:")
    print(f"   • λ = {best_lambda} prevents singularity in covariance matrix")
    print(f"   • Ensures numerical stability during matrix inversion")
    print(f"   • Controls model complexity and prevents overfitting")
 
    print("\n" + "="*70)
    print(" SUMMARY")
    print("="*70)
    print(f"\n Model Type: Gaussian Generative Classifier with shared covariance")
    print(f" Best Regularization: λ = {best_lambda}")
    print(f" Test Performance:")
    print(f"  - Accuracy:  {test_accuracy:.4f}")
    print(f"  - Precision: {macro_precision:.4f}")
    print(f"  - Recall:    {macro_recall:.4f}")
    print(f"  - F1-Score:  {macro_f1:.4f}")
    print(f" Confidence Analysis:")
    print(f"  - ECE (Expected Calibration Error): {ece:.4f}")
    print(f"  - Overconfidence on errors: {np.mean(confidence_scores[~correct_predictions]) > 0.7}")
    print(f" Confusion Analysis:")
    if len(confusion_pairs) > 0:
        print(f"  - Most confused: {confusion_pairs[0][0]} → {confusion_pairs[0][1]}")
    print(f"  - Total misclassifications: {np.sum(~correct_predictions)}")
    print("\n" + "="*70)
    print("DETAILED CLASSIFICATION REPORT")
    print("="*70)
    print("\n" + class_report)
    return {
        'lambda_values': lambda_values,
        'val_accuracies': val_accuracies,
        'best_lambda': best_lambda,
        'test_metrics': {
            'accuracy': test_accuracy,
            'precision': macro_precision,
            'recall': macro_recall,
            'f1': macro_f1
        },
        'confusion_matrix': conf_matrix,
        'confusion_matrix_norm': conf_matrix_norm,
        'confidence_scores': confidence_scores,
        'correct_predictions': correct_predictions,
        'confidence_stats': confidence_stats,
        'confusion_pairs': confusion_pairs[:10],
        'ece': ece,
        'model': final_model,
        'class_report': class_report,
        'scaled_data': {
            'X_train': X_train_scaled,
            'X_val': X_val_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        }
    }

if __name__ == "__main__":
    print(" Gaussian Generative Classifier Implementation")
    print("="*70)
    results_a = run_part_a_complete()
    print("\n" + "="*70)
    print("PART A COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nKey results for your report:")
    print(f"• Best lambda (λ): {results_a['best_lambda']}")
    print(f"• Test Accuracy: {results_a['test_metrics']['accuracy']:.4f}")
    print(f"• Test F1-Score: {results_a['test_metrics']['f1']:.4f}")
    print(f"• Expected Calibration Error (ECE): {results_a['ece']:.4f}")
    if len(results_a['confusion_pairs']) > 0:
        print(f"• Most confused digits: {results_a['confusion_pairs'][0][0]} → {results_a['confusion_pairs'][0][1]}")
    print("Starting Part A: Gaussian Generative Classifier Implementation")
    print("="*70)
    results_a = run_part_a_complete()
    print("\n" + "="*70)
    print("PART A COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nKey results saved")
    print(f"• Best lambda (λ): {results_a['best_lambda']}")
    print(f"• Test Accuracy: {results_a['test_metrics']['accuracy']:.4f}")
    print(f"• Test F1-Score: {results_a['test_metrics']['f1']:.4f}")
    print(f"• Expected Calibration Error (ECE): {results_a['ece']:.4f}")
    print(f"• Most confused digits: {results_a['confusion_pairs'][0][0]} → {results_a['confusion_pairs'][0][1]}")

