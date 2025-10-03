# Automatic Differentiation Framework with Transformers

An implementation of a custom automatic differentiation system from scratch, featuring standard operations, transformer components, and fused operators for deep learning.

## Overview

This project implements a computational graph-based automatic differentiation system similar to TensorFlow v1. The framework includes:

- Core autodiff operations (arithmetic, matrix operations, activations)
- Transformer architecture components (attention, encoder layers)
- Fused operations for performance optimization
- Training capabilities for neural networks

## Background

Automatic differentiation forms the core technique for training machine learning models. This implementation uses a computational graph approach where each node represents a computation step. The graph consists of:

- **Operations (op)**: The type of computation the node performs
- **Input nodes**: Sources of input for the computation
- **Attributes**: Additional operation-specific parameters

### How It Works

The framework separates graph definition from execution (like TensorFlow v1):

```python
import auto_diff as ad
import numpy as np

# Define computational graph
x1 = ad.Variable(name="x1")
x2 = ad.Variable(name="x2")
y = x1 * x2 + x1

# Execute graph with actual values
evaluator = ad.Evaluator(eval_nodes=[y])
x1_value = np.array(2)
x2_value = np.array(3)
y_value = evaluator.run(input_dict={x1: x1_value, x2: x2_value})
# Result: 2 * 3 + 2 = 8
```

## Project Structure

### Part 1: Core Operators

Implement the `compute` (forward pass) and `gradient` (backward pass) functions for:

**Basic Operations:**
- `DivOp` - Division operation
- `DivByConstOp` - Division by constant
- `TransposeOp` - Matrix transpose
- `ReLUOp` - Rectified Linear Unit activation
- `SqrtOp` - Square root operation
- `PowerOp` - Power operation

**Advanced Operations:**
- `MeanOp` - Mean along specified dimensions
- `MatMulOp` - Matrix multiplication
- `SoftmaxOp` - Softmax activation
- `LayerNormOp` - Layer normalization

### Part 2: Evaluator Class

Complete the `Evaluator` class that:
- Performs topological sort of computational graph
- Executes forward pass to compute node values
- Constructs backward graph for gradient computation
- Computes gradients via backpropagation

The `gradients(output_node, nodes)` function builds the backward graph:

```python
# Compute gradients
x1_grad, x2_grad = ad.gradients(output_node=y, nodes=[x1, x2])

# Evaluate both output and gradients
evaluator = ad.Evaluator(eval_nodes=[y, x1_grad, x2_grad])
y_val, grad_x1, grad_x2 = evaluator.run(input_dict={x1: x1_value, x2: x2_value})
```

### Part 3: Transformer Components

Implement a simplified Transformer architecture using only the custom autodiff operations:

**Linear Layer:**
Performs linear transformation: `output = input @ weight + bias`

**Single-Head Attention:**
Implements scaled dot-product attention:
```
Q = input @ W_Q
K = input @ W_K  
V = input @ W_V
A = Softmax(Q @ K^T / sqrt(d_k))
output = A @ V
```

**Encoder Layer:**
Combines self-attention and feed-forward networks

**Training Functions:**
- `transformer()` - Complete forward pass of transformer layer
- `softmax_loss()` - Computes cross-entropy loss
- `sgd_epoch()` - Performs one epoch of SGD training

Train a single-layer Vision Transformer (ViT) on MNIST:
```bash
python transformer.py
```

Expected test accuracy: **≥50%** (Note: No residual connections or multi-head attention implemented)

### Part 4: Fused Operations

Implement fused operators that combine multiple operations for improved efficiency:

**MatMulLayerNormOp:**
- Fuses matrix multiplication with layer normalization
- Reduces memory bandwidth and kernel launch overhead
- Complete `compute()` and `gradient()` methods

**MatMulSoftmaxOp (Optional):**
- Fuses matrix multiplication with softmax
- Optimizes attention mechanism computation
- Complete `compute()` and `gradient()` methods

**BroadcastOp Deep Dive:**
The provided `BroadcastOp` expands tensors to match larger target shapes:

```python
# Expand [1, 5] to [3, 5]
broadcast(x, input_shape=[1, 5], target_shape=[3, 5])
# Forward: repeats row to create [3, 5]
# Backward: sums gradients along expanded dimension back to [1, 5]
```

## Testing

Run the comprehensive test suite:

```bash
# Test individual operators (forward pass)
pytest tests/test_auto_diff_node_forward.py

# Test operator gradients (backward pass)
pytest tests/test_auto_diff_node_backward.py

# Test graph evaluation (forward pass)
pytest tests/test_auto_diff_graph_forward.py

# Test gradient computation (backward pass)
pytest tests/test_auto_diff_graph_backward.py

# Test fused operations
pytest tests/test_fused_ops.py

# Test fused operations performance
python tests/test_fused_ops_perf.py

# Test custom testcases 
python tests/self_test.py
python tests/self_test2.py
```


## Key Concepts

### Computational Graph
A visual representation of the sequence of operations needed to compute an expression. Each node stores the operation type, input nodes, and optional attributes.

### Forward and Backward Pass
- **Forward Pass**: `Op.compute()` calculates node values from inputs
- **Backward Pass**: `Op.gradient()` computes partial derivatives for backpropagation

### Operator Fusion
Combines multiple operations into a single kernel to:
- Reduce memory bandwidth usage
- Minimize kernel launch overhead
- Improve computational efficiency

This is particularly important in transformer architectures where operations like matrix multiplication followed by normalization or softmax are common.

### Thoughts 

When I was starting the implementation, I thought that we need to implement the fused kernel ourselves. 
Here is a pseudo code of my implementation.

```
def matmul_layernorm_fused(
    input_data: np.ndarray,     # Shape: [batch_size, input_dim]
    weights: np.ndarray,        # Shape: [input_dim, hidden_dim]
    gamma: np.ndarray,          # Shape: [hidden_dim]
    beta: np.ndarray,          # Shape: [hidden_dim]
    epsilon: float = 1e-5
) -> np.ndarray:
    batch_size = input_data.shape[0]
    hidden_dim = weights.shape[1]
    
    output = np.zeros((batch_size, hidden_dim))
    
    local_sum = np.zeros(hidden_dim)
    local_squared_sum = np.zeros(hidden_dim)
    
    for i in range(batch_size):
        for j in range(hidden_dim):
            tmp = 0.0
            for k in range(input_data.shape[1]):
                tmp += input_data[i, k] * weights[k, j]
            output[i, j] = tmp
            
            local_sum[j] += tmp
            local_squared_sum[j] += tmp * tmp
    
    mean = local_sum / batch_size
    variance = (local_squared_sum / batch_size) - (mean * mean)
    inv_std = 1.0 / np.sqrt(variance + epsilon)
    
    for i in range(batch_size):
        for j in range(hidden_dim):
            normalized = (output[i, j] - mean[j]) * inv_std[j]
            output[i, j] = gamma[j] * normalized + beta[j]
    
    return output
```

This results in a super slow run time, which is due to us computing the results element wise and not vectorizing the calculations. 

When operations are executed separately, each op must read its inputs from and write its output to memory.
This creates a memeory bandwidth bottleneck. As we fuse the ops, we can keep the intermediate results in registers or cache, reducing memory traffic.

For example, in MatMulLayerNorm, , instead of performing matrix multiplication, writing the result to memory, then reading it back for layer normalization, we can compute the matrix multiplication and immediately normalize the results while they're still in cache.
This results in reducing memory bandwith usage, decreases kernel launch overhead (we launch 1 instead of 2).
In our transformers implementations, these ops occur very frequently and could provide significant improvements.

For potential improvements, I think we could try and implement the fused kernel from scratch, not by calling the same calls but in the same function.
Then, we might be able to perform vectorization, further improving the speed.
We could also look at fusing more than 2 ops. MatMul, Add, and Layernorm might be able to be fused into one op.


