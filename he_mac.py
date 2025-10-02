"""
Real Homomorphic Encryption MAC operations using RLWE-based encryption.
This module provides actual homomorphic encryption functions that can operate on encrypted data.
"""

import numpy as np
import math
import random
from typing import Tuple

class HomomorphicEncryption:
    """
    Homomorphic Encryption system based on RLWE (Ring Learning With Errors).
    Supports addition and multiplication on encrypted polynomials.
    """
    
    def __init__(self):
        # System parameters
        self.n = 13  # Security parameter
        self.q = (2**self.n) - 1  # Modulus over Integer
        self.p = self.q**3  # Modulus switching (New Modulus)
        self.t = 127  # Plain text domain (increased to handle larger values)
        self.k = 2
        self.d = 2**self.k  # Degree of monic irreducible polynomial
        self.length = self.d  # Length of all polynomials generated
        self.T = 2  # Base value for relinearization
        
        # Create polynomial f(x) = x^d + 1
        zeros = np.zeros(self.length-1, dtype=int)
        f_x_1 = np.insert(zeros, [0], [1])
        self.f_x = np.insert(f_x_1, [self.length], [1])
        
        # Noise parameters
        self.q_neg = math.ceil(-self.q/2)
        self.q_pos = math.floor(self.q/2)
        self.mean = 0
        self.std = 1
        self.std1 = 1
        self.std2 = 1
        
        # Generate keys
        self.secret_key = self._gen_binary_poly(self.length)
        self.public_key = self._keygen()
        self.relinearization_keys = self._evaluate_keygen_v2()
        
        print(f"HE System initialized with parameters:")
        print(f"  q = {self.q}, d = {self.d}, t = {self.t}")
        print(f"  Polynomial f(x) = {np.poly1d(self.f_x)}")
    
    def _modular(self, a, q):
        """Bring polynomial coefficients into (-q/2, q/2) range."""
        b = a % q
        if b > math.floor(q/2):
            b = b - q
        return b
    
    def _gen_binary_poly(self, length):
        """Generate binary polynomial (coefficients 0 or 1)."""
        return np.random.randint(0, 2, length)
    
    def _gen_uniform_poly(self, length, q):
        """Generate uniform polynomial in range (-q/2, q/2)."""
        return np.round(random.sample(range(self.q_neg, self.q_pos), length))
    
    def _gen_normal_poly(self, length, mean, std):
        """Generate normal polynomial (Gaussian noise)."""
        return np.random.normal(mean, std, length)
    
    def _SK_Multiply(self, a, b, q, f_x):
        """Multiply two polynomials in Rq."""
        integer, decimal = divmod((np.polymul((np.polydiv(b, q+1)[0]), a)), 1)
        final = (integer + (decimal*(q+1))) % q
        final_list = []
        mod_list = []
        for i in final:
            final_list.append(i)
        for i in range(0, len(final_list)):
            mod_list.append(self._modular(final_list[i], q))
        modlist_f_x = np.polydiv(mod_list, f_x)[1]
        return np.array(modlist_f_x)
    
    def _Ring_poly_add(self, x, y, q, f_x):
        """Add two polynomials in Z_q[x]/f(x)."""
        temp = (np.round(np.polydiv(np.polyadd(x, y) % q, f_x)[1] % q))
        temp_list = []
        mod_list = []
        for i in temp:
            temp_list.append(i)
        for i in range(0, len(temp_list)):
            mod_list.append(self._modular(temp_list[i], q))
        return np.array(mod_list)
    
    def _polymul_wm(self, x, y, f_x):
        """Polynomial multiplication with modular reduction."""
        return np.polydiv(np.polymul(x, y), f_x)[1]
    
    def _polyadd_wm(self, x, y, f_x):
        """Polynomial addition with modular reduction."""
        return np.polydiv(np.polyadd(x, y), f_x)[1]
    
    def _keygen(self):
        """Generate public key from secret key."""
        a = self._gen_uniform_poly(self.length, self.q)
        e = self._gen_normal_poly(self.length, 0, self.std)
        b = self._Ring_poly_add(self._SK_Multiply(-a, self.secret_key, self.q, self.f_x), 
                               -e, self.q, self.f_x)
        return (b, a)  # (pk_0, pk_1)
    
    def _evaluate_keygen_v2(self):
        """Generate relinearization keys using modulus switching."""
        new_modulus = self.q * self.p
        a = self._gen_uniform_poly(self.length, new_modulus)
        e = self._gen_normal_poly(self.length, 0, self.std2)
        secret_part = self.p * np.polymul(self.secret_key, self.secret_key)
        
        b = np.int64(self._polyadd_wm(
            self._polymul_wm(-a, self.secret_key, self.f_x),
            self._polyadd_wm(-e, secret_part, self.f_x), self.f_x)) % new_modulus
        return (b, a)
    
    def encrypt(self, message):
        """
        Encrypt a message (integer or array of integers).
        
        Args:
            message: Integer or array of integers to encrypt
            
        Returns:
            Ciphertext tuple (ct0, ct1)
        """
        # Convert message to polynomial representation
        m = np.atleast_1d(np.array(message, dtype=int))
        
        # Pad message to required length
        pad_length = self.length - len(m)
        zeros_pad = np.zeros(pad_length, dtype=int)
        m = np.concatenate((zeros_pad, m))
        
        # Scale message
        delta = math.ceil(self.q / self.t)
        scaled_m = delta * m
        
        # Generate random polynomials for encryption
        e1 = self._gen_normal_poly(self.length, 0, self.std1)
        e2 = self._gen_normal_poly(self.length, 0, self.std2)
        u = self._gen_binary_poly(self.length)
        
        # Compute ciphertext
        ct0 = self._Ring_poly_add(
            self._Ring_poly_add(
                self._SK_Multiply(self.public_key[0], u, self.q, self.f_x),
                e1, self.q, self.f_x),
            scaled_m, self.q, self.f_x)
        ct1 = self._Ring_poly_add(
            self._SK_Multiply(self.public_key[1], u, self.q, self.f_x),
            e2, self.q, self.f_x)
        
        return (ct0, ct1)
    
    def decrypt(self, ciphertext):
        """
        Decrypt a ciphertext.
        
        Args:
            ciphertext: Tuple (ct0, ct1)
            
        Returns:
            Decrypted message as numpy array
        """
        ct0, ct1 = ciphertext
        scaled_pt = self._Ring_poly_add(
            self._SK_Multiply(ct1, self.secret_key, self.q, self.f_x),
            ct0, self.q, self.f_x)
        decrypted_poly = np.round(self.t * scaled_pt / self.q) % self.t
        return np.int64(decrypted_poly)
    
    def homomorphic_add(self, ct1, ct2):
        """
        Add two ciphertexts homomorphically.
        
        Args:
            ct1, ct2: Ciphertext tuples
            
        Returns:
            Resulting ciphertext
        """
        new_ct0 = self._Ring_poly_add(ct1[0], ct2[0], self.q, self.f_x)
        new_ct1 = self._Ring_poly_add(ct1[1], ct2[1], self.q, self.f_x)
        return (new_ct0, new_ct1)
    
    def _multiplication_coeffs(self, ct1, ct2):
        """Compute multiplication coefficients."""
        c_0 = np.int64(np.round(self._polymul_wm(ct1[0], ct2[0], self.f_x) * self.t / self.q)) % self.q
        c_1 = np.int64(np.round(self._polyadd_wm(
            self._polymul_wm(ct1[0], ct2[1], self.f_x), 
            self._polymul_wm(ct1[1], ct2[0], self.f_x), self.f_x) * self.t / self.q)) % self.q
        c_2 = np.int64(np.round(self._polymul_wm(ct1[1], ct2[1], self.f_x) * self.t / self.q)) % self.q
        return c_0, c_1, c_2
    
    def homomorphic_multiply(self, ct1, ct2):
        """
        Multiply two ciphertexts homomorphically using relinearization.
        
        Args:
            ct1, ct2: Ciphertext tuples
            
        Returns:
            Resulting ciphertext
        """
        c_0, c_1, c_2 = self._multiplication_coeffs(ct1, ct2)
        rlk0, rlk1 = self.relinearization_keys
        
        c_20 = (np.round(self._polymul_wm(c_2, rlk0, self.f_x) / self.p)) % self.q
        c_21 = (np.round(self._polymul_wm(c_2, rlk1, self.f_x) / self.p)) % self.q
        
        new_c0 = (self._polyadd_wm(c_0, c_20, self.f_x)) % self.q
        new_c1 = (self._polyadd_wm(c_1, c_21, self.f_x)) % self.q
        
        return (new_c0, new_c1)
    
    def multiply_and_accumulate(self, enc_a, enc_b, enc_c):
        """
        Compute a*b + c homomorphically.
        
        Args:
            enc_a, enc_b, enc_c: Encrypted values
            
        Returns:
            Encrypted result of a*b + c
        """
        mult_result = self.homomorphic_multiply(enc_a, enc_b)
        return self.homomorphic_add(mult_result, enc_c)
    
    def homomorphic_matmul(self, enc_matrix_A, enc_matrix_B):
        """
        Perform homomorphic matrix multiplication.
        
        Args:
            enc_matrix_A, enc_matrix_B: Encrypted matrices
            
        Returns:
            Encrypted result matrix
        """
        rows_A, cols_A = enc_matrix_A.shape
        rows_B, cols_B = enc_matrix_B.shape
        
        if cols_A != rows_B:
            raise ValueError("Matrix dimensions incompatible for multiplication")
        
        result = np.empty((rows_A, cols_B), dtype=object)
        
        for i in range(rows_A):
            for j in range(cols_B):
                # Initialize accumulator with encrypted zero
                acc = self.encrypt([0])
                
                for k in range(cols_A):
                    # Multiply corresponding elements
                    prod = self.homomorphic_multiply(enc_matrix_A[i][k], enc_matrix_B[k][j])
                    # Add to accumulator
                    acc = self.homomorphic_add(acc, prod)
                
                result[i][j] = acc
        
        return result
    
    def encrypt_matrix(self, matrix):
        """
        Encrypt an entire matrix.
        
        Args:
            matrix: NumPy array to encrypt
            
        Returns:
            Matrix of encrypted elements
        """
        rows, cols = matrix.shape
        encrypted_matrix = np.empty((rows, cols), dtype=object)
        
        for i in range(rows):
            for j in range(cols):
                encrypted_matrix[i][j] = self.encrypt([matrix[i][j]])
        
        return encrypted_matrix
    
    def decrypt_matrix(self, encrypted_matrix):
        """
        Decrypt an entire matrix.
        
        Args:
            encrypted_matrix: Matrix of encrypted elements
            
        Returns:
            Decrypted NumPy array
        """
        rows, cols = encrypted_matrix.shape
        decrypted_matrix = np.zeros((rows, cols), dtype=int)
        
        for i in range(rows):
            for j in range(cols):
                decrypted_value = self.decrypt(encrypted_matrix[i][j])
                # Extract the constant term (last coefficient)
                decrypted_matrix[i][j] = decrypted_value[self.d-1]
        
        return decrypted_matrix


# Global instance for backward compatibility
_he_system = None

def get_he_system():
    """Get or create the global HE system."""
    global _he_system
    if _he_system is None:
        _he_system = HomomorphicEncryption()
    return _he_system

# Wrapper functions for compatibility with existing neural network code
def homomorphic_add(a, b):
    """Add two encrypted values."""
    he = get_he_system()
    return he.homomorphic_add(a, b)

def homomorphic_multiply(a, b):
    """Multiply two encrypted values."""
    he = get_he_system()
    return he.homomorphic_multiply(a, b)

def homomorphic_matmul(A, B):
    """Multiply two encrypted matrices."""
    he = get_he_system()
    return he.homomorphic_matmul(A, B)

def homomorphic_scalar_multiply(scalar, encrypted_matrix):
    """Multiply encrypted matrix by scalar (requires encrypting scalar first)."""
    he = get_he_system()
    enc_scalar = he.encrypt([scalar])
    
    # For matrices
    if hasattr(encrypted_matrix, 'shape') and len(encrypted_matrix.shape) == 2:
        rows, cols = encrypted_matrix.shape
        result = np.empty((rows, cols), dtype=object)
        for i in range(rows):
            for j in range(cols):
                result[i][j] = he.homomorphic_multiply(enc_scalar, encrypted_matrix[i][j])
        return result
    else:
        # For single encrypted value
        return he.homomorphic_multiply(enc_scalar, encrypted_matrix)

def homomorphic_scalar_add(scalar, encrypted_matrix):
    """Add scalar to encrypted matrix (requires encrypting scalar first)."""
    he = get_he_system()
    enc_scalar = he.encrypt([scalar])
    
    # For matrices
    if hasattr(encrypted_matrix, 'shape') and len(encrypted_matrix.shape) == 2:
        rows, cols = encrypted_matrix.shape
        result = np.empty((rows, cols), dtype=object)
        for i in range(rows):
            for j in range(cols):
                result[i][j] = he.homomorphic_add(enc_scalar, encrypted_matrix[i][j])
        return result
    else:
        # For single encrypted value
        return he.homomorphic_add(enc_scalar, encrypted_matrix)