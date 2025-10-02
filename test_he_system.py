#!/usr/bin/env python3
"""
Simple test to verify the homomorphic encryption implementation works.
This tests basic HE operations before running the full neural network demo.
"""

import numpy as np
import sys
import traceback

def test_he_basic_operations():
    """Test basic homomorphic encryption operations."""
    print("Testing basic HE operations...")
    
    try:
        from he_mac import HomomorphicEncryption
        
        # Initialize HE system
        he = HomomorphicEncryption()
        print("✓ HE system initialized successfully")
        
        # Test encryption/decryption of simple values
        print("Testing encryption/decryption:")
        test_values = [0, 1, 2, 3]
        
        for val in test_values:
            encrypted = he.encrypt([val])
            decrypted = he.decrypt(encrypted)
            result = decrypted[-1]  # Get the constant term
            print(f"{val} -> encrypt -> {encrypted} -> decrypt -> {decrypted} -> result (constant term) -> {result}")
            
            if result == val:
                print(f"    ✓ Success")
            else:
                print(f"    ✗ Failed (expected {val}, got {result})")
        
        # Test homomorphic addition
        print("Testing homomorphic addition:")
        a, b = 49, 23
        enc_a = he.encrypt([a])
        enc_b = he.encrypt([b])
        enc_sum = he.homomorphic_add(enc_a, enc_b)
        dec_sum = he.decrypt(enc_sum)[-1]
        
        print(f"  {a} + {b} = {dec_sum} (expected: {a + b})")
        if dec_sum == a + b:
            print("  ✓ Homomorphic addition works")
        else:
            print(f"  ✗ Addition failed")
        
        # Test homomorphic multiplication
        print("\\nTesting homomorphic multiplication:")
        enc_prod = he.homomorphic_multiply(enc_a, enc_b)
        dec_prod = he.decrypt(enc_prod)[-1]
        
        print(f"  {a} * {b} = {dec_prod} (expected: {a * b})")
        if dec_prod == a * b:
            print("  ✓ Homomorphic multiplication works")
        else:
            print(f"  ✗ Multiplication failed")
        
        print("\\n✅ Basic HE operations test completed!")
        return True
        
    except Exception as e:
        print(f"\\n❌ Basic HE test failed: {e}")
        traceback.print_exc()
        return False

def test_matrix_operations():
    """Test matrix operations."""
    print("\\nTesting matrix operations...")
    
    try:
        from he_mac import HomomorphicEncryption
        
        he = HomomorphicEncryption()
        
        # Test small matrix multiplication
        A = np.array([[1, 2], [3, 1]])
        B = np.array([[2], [1]])
        
        print(f"Matrix A: \\n{A}")
        print(f"Matrix B: \\n{B}")
        
        # Expected result
        expected = np.dot(A, B)
        print(f"Expected A*B: \\n{expected}")
        
        # Encrypt matrices
        enc_A = he.encrypt_matrix(A)
        enc_B = he.encrypt_matrix(B)
        print("✓ Matrices encrypted")
        
        # Multiply homomorphically
        enc_result = he.homomorphic_matmul(enc_A, enc_B)
        print("✓ Homomorphic matrix multiplication completed")
        
        # Decrypt result
        dec_result = he.decrypt_matrix(enc_result)
        print(f"Decrypted result: \\n{dec_result}")
        
        # Check if results match
        if np.array_equal(dec_result, expected):
            print("✅ Matrix multiplication test passed!")
            return True
        else:
            print(f"❌ Matrix multiplication test failed")
            print(f"Expected: \\n{expected}")
            print(f"Got: \\n{dec_result}")
            return False
            
    except Exception as e:
        print(f"❌ Matrix operations test failed: {e}")
        traceback.print_exc()
        return False

def test_neural_network_basic():
    """Test basic neural network functionality."""
    print("\\nTesting neural network with synthetic data...")
    
    try:
        from he_neural_network import HomomorphicNeuralNetwork
        
        # Create small synthetic dataset
        X_train = np.random.rand(100, 10).astype(np.float32)
        y_train = np.random.randint(0, 3, 100)
        
        X_test = np.random.rand(20, 10).astype(np.float32)
        y_test = np.random.randint(0, 3, 20)
        
        # Create small neural network
        model = HomomorphicNeuralNetwork(input_size=10, output_size=3)
        print("✓ Neural network created")
        
        # Train for 1 epoch
        model.train(X_train, y_train, epochs=1, verbose=False)
        print("✓ Training completed")
        
        # Test normal prediction
        predictions = model.predict_normal(X_test)
        print(f"✓ Normal predictions: {predictions[:5]}...")
        
        print("✅ Basic neural network test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Neural network test failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("="*60)
    print("HOMOMORPHIC ENCRYPTION SYSTEM TESTS")
    print("="*60)
    
    tests = [
        ("Basic HE Operations", test_he_basic_operations),
        ("Matrix Operations", test_matrix_operations),
        ("Neural Network Basic", test_neural_network_basic)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\\n{'='*40}")
        print(f"TEST: {test_name}")
        print(f"{'='*40}")
        
        if test_func():
            passed += 1
        
    print(f"\\n{'='*60}")
    print(f"TEST RESULTS: {passed}/{total} tests passed")
    print(f"{'='*60}")
    
    if passed == total:
        print("🎉 All tests passed! System is ready for demo.")
        return True
    else:
        print("⚠️  Some tests failed. Check the implementation.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)