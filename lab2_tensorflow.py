import tensorflow as tf

print("TensorFlow version:", tf.__version__)

t_const = tf.constant([[1, 2], [3, 4]])
t_zeros = tf.zeros([3, 3])
t_ones = tf.ones([2, 4])
t_random = tf.random.uniform([3, 3], minval=0, maxval=10, dtype=tf.int32)

tensors = {
    "Constant": t_const,
    "Zeros": t_zeros,
    "Ones": t_ones,
    "Random": t_random
}

print("\n=== Tensor Properties ===")
for name, t in tensors.items():
    print(f"\n{name}:")
    print("Tensor:\n", t.numpy())
    print("dtype:", t.dtype)
    print("shape:", t.shape)
    print("rank:", len(t.shape))

print("\n=== Casting, Reshape, Expand_dims, Squeeze ===")

t = tf.constant([1, 2, 3, 4], dtype=tf.int32)

t_cast = tf.cast(t, tf.float32)

t_reshaped = tf.reshape(t, (2, 2))

t_expanded = tf.expand_dims(t, axis=0)

t_squeezed = tf.squeeze(t_expanded)

print("Original:", t.numpy())
print("Cast → float32:", t_cast.numpy())
print("Reshaped 2×2:", t_reshaped.numpy())
print("Expand dims:", t_expanded.numpy())
print("Squeezed:", t_squeezed.numpy())

print("\n=== Tensor Calculator ===")

a = tf.constant([10, 20, 30], dtype=tf.float32)
b = tf.constant([5, 3, 2], dtype=tf.float32)

print("a + b =", tf.add(a, b).numpy())
print("a - b =", tf.subtract(a, b).numpy())
print("a * b =", tf.multiply(a, b).numpy())
print("a / b =", tf.divide(a, b).numpy())

matrix = tf.constant([
    [1, 4, 9, 4, 1, 7],
    [5, 3, 4, 3, 2, 5],
    [8, 6, 9, 7, 7, 7],
    [8, 5, 2, 9, 7, 7],
    [8, 3, 7, 4, 3, 1],
    [5, 3, 8, 10, 6, 6]
], dtype=tf.int32)

print("\n=== Matrix Transpose ===")
print("Original:\n", matrix.numpy())
print("Transposed:\n", tf.transpose(matrix).numpy())

matrix1 = tf.constant([
    [10, 4, 4, 6],
    [5, 10, 1, 1],
    [5, 1, 4, 5],
    [1, 6, 7, 5]
], dtype=tf.int32)

matrix2 = tf.constant([
    [6, 6, 6, 7],
    [2, 5, 10, 4],
    [5, 8, 8, 8],
    [3, 5, 5, 3]
], dtype=tf.int32)

print("\n=== Matrix Multiplication ===")

left_mult = tf.matmul(matrix1, matrix2)

right_mult = tf.matmul(matrix2, matrix1)

print("Matrix1 × Matrix2:\n", left_mult.numpy())
print("\nMatrix2 × Matrix1:\n", right_mult.numpy())

print("\n=== Solving Linear Equation: 3x + 7 = 0 ===")

A = tf.constant([[3]], dtype=tf.float32)
b = tf.constant([[-7]], dtype=tf.float32)

# Розв’язання: x = A^{-1} * b
solution = tf.linalg.solve(A, b)

print("Solution x =", solution.numpy())
