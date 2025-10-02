"""
Homomorphic Neural Network using real RLWE-based encryption.
This neural network can perform both normal training and fully encrypted inference.
"""

import numpy as np
from he_mac import HomomorphicEncryption, get_he_system

class HomomorphicNeuralNetwork:
    """
    A neural network that supports homomorphic operations for encrypted inference.
    Uses RLWE-based homomorphic encryption for secure computation.
    """
    
    def __init__(self, input_size=784, output_size=10):
        """
        Initialize the neural network.
        
        Args:
            input_size: Number of input features (784 for flattened MNIST)
            output_size: Number of output classes (10 for digits)
        """
        self.input_size = input_size
        self.output_size = output_size
        
        # Initialize weights and biases with smaller values for better HE compatibility
        # Use smaller weights to avoid overflow in homomorphic operations
        self.weights = np.random.normal(0, 0.1, (input_size, output_size))
        self.biases = np.zeros((1, output_size))
        
        # Get the homomorphic encryption system
        self.he_system = get_he_system()
        
        # Store encrypted weights and biases for encrypted inference
        self.encrypted_weights = None
        self.encrypted_biases = None
        
        # Training history
        self.training_history = {'loss': [], 'accuracy': []}
        
        print(f"Homomorphic Neural Network initialized:")
        print(f"  Input size: {input_size}")
        print(f"  Output size: {output_size}")
        print(f"  Using RLWE-based homomorphic encryption")
    
    def _sigmoid(self, z):
        """Standard sigmoid function for normal training."""
        z = np.clip(z, -500, 500)  # Prevent overflow
        return 1 / (1 + np.exp(-z))
    
    def _sigmoid_derivative(self, z):
        """Derivative of sigmoid function."""
        return z * (1 - z)
    
    def forward_pass_normal(self, X):
        """
        Normal forward pass using standard operations.
        Used during training for efficiency.
        """
        z = np.dot(X, self.weights) + self.biases
        return self._sigmoid(z)
    
    def forward_pass_encrypted(self, encrypted_X):
        """
        Encrypted forward pass using homomorphic operations.
        
        Args:
            encrypted_X: Matrix of encrypted input features
            
        Returns:
            Encrypted output activations
        """
        if self.encrypted_weights is None or self.encrypted_biases is None:
            self._encrypt_model_parameters()
        
        print("Performing encrypted matrix multiplication...")
        # Encrypted matrix multiplication: X * W
        encrypted_z = self.he_system.homomorphic_matmul(encrypted_X, self.encrypted_weights)
        
        print("Adding encrypted biases...")
        # Add biases (broadcast across batch)
        rows, cols = encrypted_z.shape
        for i in range(rows):
            for j in range(cols):
                encrypted_z[i][j] = self.he_system.homomorphic_add(
                    encrypted_z[i][j], self.encrypted_biases[0][j])
        
        # For simplicity, we'll return the pre-activation values
        # In a full implementation, you'd apply homomorphic sigmoid here
        print("Encrypted forward pass completed")
        return encrypted_z
    
    def _encrypt_model_parameters(self):
        """Encrypt the trained weights and biases."""
        print("Encrypting model parameters...")
        
        # Quantize weights to integers for HE compatibility
        # Scale and round weights to integers in a reasonable range
        scale_factor = 100
        quantized_weights = np.round(self.weights * scale_factor).astype(int)
        quantized_biases = np.round(self.biases * scale_factor).astype(int)
        
        # Limit values to prevent overflow in HE operations
        quantized_weights = np.clip(quantized_weights, -50, 50)
        quantized_biases = np.clip(quantized_biases, -50, 50)
        
        # Encrypt weights
        self.encrypted_weights = self.he_system.encrypt_matrix(quantized_weights)
        self.encrypted_biases = self.he_system.encrypt_matrix(quantized_biases)
        
        print(f"Encrypted weights matrix: {self.encrypted_weights.shape}")
        print(f"Encrypted biases matrix: {self.encrypted_biases.shape}")
    
    def predict_normal(self, X):
        """Make predictions using normal operations."""
        activations = self.forward_pass_normal(X)
        return np.argmax(activations, axis=1)
    
    def predict_encrypted(self, X, batch_size=1):
        """
        Make predictions using homomorphic encryption.
        
        Args:
            X: Input data (will be encrypted)
            batch_size: Process data in small batches for efficiency
            
        Returns:
            Decrypted predictions
        """
        print(f"Starting encrypted prediction on {len(X)} samples...")
        predictions = []
        
        # Process in small batches due to computational intensity
        for i in range(0, len(X), batch_size):
            batch_end = min(i + batch_size, len(X))
            X_batch = X[i:batch_end]
            
            print(f"Processing batch {i//batch_size + 1} (samples {i+1}-{batch_end})...")
            
            # Quantize and encrypt input batch
            scale_factor = 100
            quantized_X = np.round(X_batch * scale_factor).astype(int)
            quantized_X = np.clip(quantized_X, -50, 50)
            
            print("  Encrypting input data...")
            encrypted_X = self.he_system.encrypt_matrix(quantized_X)
            
            print("  Performing encrypted inference...")
            encrypted_output = self.forward_pass_encrypted(encrypted_X)
            
            print("  Decrypting results...")
            decrypted_output = self.he_system.decrypt_matrix(encrypted_output)
            
            # Find max along each row for classification
            batch_predictions = np.argmax(decrypted_output, axis=1)
            predictions.extend(batch_predictions)
            
            print(f"  Batch completed. Predictions: {batch_predictions}")
        
        return np.array(predictions)
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=5, learning_rate=0.01, batch_size=32, verbose=True):
        """
        Train the neural network using normal operations.
        """
        print("Training neural network using normal operations...")
        
        # Convert labels to one-hot encoding
        y_train_onehot = self._to_onehot(y_train)
        if y_val is not None:
            y_val_onehot = self._to_onehot(y_val)
        
        n_samples = X_train.shape[0]
        n_batches = n_samples // batch_size
        
        for epoch in range(epochs):
            epoch_loss = 0
            epoch_accuracy = 0
            
            # Shuffle training data
            indices = np.random.permutation(n_samples)
            X_train_shuffled = X_train[indices]
            y_train_shuffled = y_train_onehot[indices]
            
            for batch in range(n_batches):
                start_idx = batch * batch_size
                end_idx = start_idx + batch_size
                
                X_batch = X_train_shuffled[start_idx:end_idx]
                y_batch = y_train_shuffled[start_idx:end_idx]
                
                # Forward pass
                activations = self.forward_pass_normal(X_batch)
                
                # Compute loss
                loss = self._compute_loss(y_batch, activations)
                epoch_loss += loss
                
                # Compute accuracy
                predictions = np.argmax(activations, axis=1)
                true_labels = np.argmax(y_batch, axis=1)
                accuracy = np.mean(predictions == true_labels)
                epoch_accuracy += accuracy
                
                # Backward pass
                self._backward_pass(X_batch, y_batch, activations, learning_rate)
            
            # Average metrics over batches
            avg_loss = epoch_loss / n_batches
            avg_accuracy = epoch_accuracy / n_batches
            
            self.training_history['loss'].append(avg_loss)
            self.training_history['accuracy'].append(avg_accuracy)
            
            if verbose:
                print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {avg_accuracy:.4f}", end="")
                
                # Validation metrics
                if X_val is not None and y_val is not None:
                    val_predictions = self.predict_normal(X_val)
                    val_accuracy = np.mean(y_val == val_predictions)
                    print(f" - Val Accuracy: {val_accuracy:.4f}")
                else:
                    print()
    
    def _compute_loss(self, y_true, y_pred):
        """Compute cross-entropy loss."""
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
        return loss
    
    def _backward_pass(self, X, y_true, y_pred, learning_rate):
        """Perform backward pass and update weights."""
        m = X.shape[0]  # batch size
        
        # Compute gradients
        dZ = y_pred - y_true
        dW = (1/m) * np.dot(X.T, dZ)
        db = (1/m) * np.sum(dZ, axis=0, keepdims=True)
        
        # Update parameters
        self.weights -= learning_rate * dW
        self.biases -= learning_rate * db
    
    def _to_onehot(self, labels):
        """Convert integer labels to one-hot encoding."""
        onehot = np.zeros((len(labels), self.output_size))
        onehot[np.arange(len(labels)), labels] = 1
        return onehot
    
    def save_weights(self, filepath):
        """Save model weights to file."""
        np.savez(filepath, weights=self.weights, biases=self.biases)
        print(f"Weights saved to {filepath}")
    
    def load_weights(self, filepath):
        """Load model weights from file."""
        data = np.load(filepath)
        self.weights = data['weights']
        self.biases = data['biases']
        # Clear encrypted parameters to force re-encryption with new weights
        self.encrypted_weights = None
        self.encrypted_biases = None
        print(f"Weights loaded from {filepath}")


def compare_normal_vs_encrypted_prediction(model, X_test, y_test, n_samples=50):
    """
    Compare normal vs encrypted predictions.
    
    Args:
        model: Trained HomomorphicNeuralNetwork
        X_test: Test data
        y_test: Test labels
        n_samples: Number of samples to test (small due to computational cost)
    """
    print(f"\n{'='*70}")
    print("COMPARING NORMAL VS ENCRYPTED PREDICTION")
    print(f"{'='*70}")
    
    # Select random samples
    indices = np.random.choice(len(X_test), n_samples, replace=False)
    X_sample = X_test[indices]
    y_sample = y_test[indices]
    
    print(f"Testing on {n_samples} samples...")
    
    # Normal prediction
    print("\n1. Normal prediction (fast):")
    normal_predictions = model.predict_normal(X_sample)
    for i in range(n_samples):
        print(f"   Sample {i+1}: True={y_sample[i]}, Predicted={normal_predictions[i]}, "
              f"Correct={'✓' if y_sample[i] == normal_predictions[i] else '✗'}")
    
    # Encrypted prediction
    print(f"\n2. Encrypted prediction (using RLWE homomorphic encryption):")
    print("   This demonstrates fully encrypted inference...")
    
    try:
        encrypted_predictions = model.predict_encrypted(X_sample, batch_size=1)
        
        print("   Results:")
        for i in range(n_samples):
            print(f"   Sample {i+1}: True={y_sample[i]}, Encrypted={encrypted_predictions[i]}, "
                  f"Normal={normal_predictions[i]}")
        
        # Calculate agreement
        agreement = np.mean(normal_predictions == encrypted_predictions)
        print(f"\n   Agreement between normal and encrypted: {agreement:.2f}")
        
        return normal_predictions, encrypted_predictions
        
    except Exception as e:
        print(f"   Error during encrypted prediction: {e}")
        print("   This is expected due to the complexity of homomorphic operations")
        return normal_predictions, None


def calculate_accuracy(y_true, y_pred):
    """Calculate accuracy score."""
    return np.mean(y_true == y_pred)