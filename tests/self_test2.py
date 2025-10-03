"""
Extended test cases for the AutoDiff library focusing on edge cases and different matrix sizes.
"""
from typing import Dict, List
import torch
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
import auto_diff as ad

# Helper functions from original tests
def check_evaluator_output(
    evaluator: ad.Evaluator,
    input_values: Dict[ad.Node, torch.Tensor],
    expected_outputs: List[torch.Tensor],
) -> None:
    output_values = evaluator.run(input_values)
    assert len(output_values) == len(expected_outputs)
    for output_val, expected_val in zip(output_values, expected_outputs):
        torch.testing.assert_close(output_val, expected_val, atol=1e-4, rtol=1e-4)

def check_compute_output(
    node: ad.Node, 
    input_values: List[torch.Tensor], 
    expected_output: torch.Tensor
) -> None:
    output = node.op.compute(node, input_values)
    torch.testing.assert_close(output, expected_output, atol=1e-4, rtol=1e-4)

# Extended test cases for node forward operations
def test_matmul_large_matrices():
    x1 = ad.Variable("x1")
    x2 = ad.Variable("x2")
    y = ad.matmul(x1, x2)

    # Test with 100x50 @ 50x75 matrices
    x1_val = torch.randn(100, 50)
    x2_val = torch.randn(50, 75)
    expected = torch.matmul(x1_val, x2_val)
    
    check_compute_output(y, [x1_val, x2_val], expected)

def test_matmul_different_batch_shapes():
    x1 = ad.Variable("x1")
    x2 = ad.Variable("x2")
    y = ad.matmul(x1, x2)
    
    # Test case with A shape (2,3,3) and B shape (3,4)
    x1_val = torch.tensor([
        [[1.0, 2.0, 3.0],
         [4.0, 5.0, 6.0],
         [7.0, 8.0, 9.0]],
        [[9.0, 8.0, 7.0],
         [6.0, 5.0, 4.0],
         [3.0, 2.0, 1.0]]
    ])  # Shape: (2,3,3)
    
    x2_val = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0]
    ])  # Shape: (3,4)
    
    # Expected output should be shape (2,3,4)
    expected = torch.tensor([
        [[38.0, 44.0, 50.0, 56.0],
         [83.0, 98.0, 113.0, 128.0],
         [128.0, 152.0, 176.0, 200.0]],
        [[112., 136., 160., 184.],
         [ 67.,  82.,  97., 112.],
         [ 22.,  28.,  34.,  40.]]
    ])
    
    check_compute_output(y, [x1_val, x2_val], expected)

def test_matmul_batch_dimension():
    x1 = ad.Variable("x1")
    x2 = ad.Variable("x2")
    y = ad.matmul(x1, x2)

    # Test with batch dimension: (32, 10, 20) @ (32, 20, 30)
    x1_val = torch.randn(32, 10, 20)
    x2_val = torch.randn(32, 20, 30)
    expected = torch.matmul(x1_val, x2_val)
    
    check_compute_output(y, [x1_val, x2_val], expected)

def test_layernorm_different_shapes():
    x = ad.Variable("x")
    
    # Test 1: 3D tensor with last dim normalization
    y1 = ad.layernorm(x, normalized_shape=[64])
    input1 = torch.randn(32, 10, 64)
    expected1 = torch.nn.functional.layer_norm(input1, [64])
    check_compute_output(y1, [input1], expected1)
    
    # Test 2: 4D tensor with last 2 dims normalization
    y2 = ad.layernorm(x, normalized_shape=[16, 16])
    input2 = torch.randn(8, 4, 16, 16)
    expected2 = torch.nn.functional.layer_norm(input2, [16, 16])
    check_compute_output(y2, [input2], expected2)

def test_softmax_edge_cases():
    x = ad.Variable("x")
    y = ad.softmax(x)

    # Test 1: Very large values
    input1 = torch.tensor([[1000., 1000., 1000.], [-1000., -1000., -1000.]])
    expected1 = torch.nn.functional.softmax(input1, dim=-1)
    check_compute_output(y, [input1], expected1)
    
    # Test 2: Mixed large and small values
    input2 = torch.tensor([[1e5, 1e-5, 1e2], [-1e5, -1e-5, -1e2]])
    expected2 = torch.nn.functional.softmax(input2, dim=-1)
    check_compute_output(y, [input2], expected2)

def test_matmul_backward_different_sizes():
    x1 = ad.Variable("x1")
    x2 = ad.Variable("x2")
    y = ad.matmul(x1, x2)
    y_grad = ad.Variable("y_grad")
    x1_grad, x2_grad = y.op.gradient(y, y_grad)
    evaluator = ad.Evaluator(eval_nodes=[x1_grad, x2_grad])

    # Test with rectangular matrices
    x1_val = torch.randn(30, 40)
    x2_val = torch.randn(40, 20)
    y_grad_val = torch.ones(30, 20)

    # Expected gradients
    x1_grad_expected = torch.matmul(y_grad_val, x2_val.t())
    x2_grad_expected = torch.matmul(x1_val.t(), y_grad_val)

    check_evaluator_output(
        evaluator,
        input_values={x1: x1_val, x2: x2_val, y_grad: y_grad_val},
        expected_outputs=[x1_grad_expected, x2_grad_expected]
    )

def test_relu_edge_cases():
    x = ad.Variable("x")
    y = ad.relu(x)

    # Test with mixed positive/negative/zero values
    input_val = torch.tensor([
        [1e-7, -1e-7, 0.0],
        [float('inf'), -float('inf'), 1e5],
        [-1e5, 1e-10, -0.0]
    ])
    expected = torch.relu(input_val)
    check_compute_output(y, [input_val], expected)

def test_broadcast_complex_shapes():
    x = ad.Variable("x")
    
    # Test broadcasting from 2D to 4D
    input_shape = [3, 4]
    target_shape = [2, 5, 3, 4]
    y = ad.broadcast(x, input_shape=input_shape, target_shape=target_shape)
    
    input_val = torch.randn(3, 4)
    expected = input_val.expand(2, 5, 3, 4)
    check_compute_output(y, [input_val], expected)

def test_layernorm_backward_large():
    x = ad.Variable("x")
    y = ad.layernorm(x, normalized_shape=[128])
    y_grad = ad.Variable("y_grad")
    x_grad = y.op.gradient(y, y_grad)[0]
    evaluator = ad.Evaluator(eval_nodes=[x_grad])

    # Test with larger batch and feature dimensions
    x_val = torch.randn(64, 32, 128)
    y_grad_val = torch.randn(64, 32, 128)

    # Compare with PyTorch's layer norm gradient
    torch_ln = torch.nn.LayerNorm([128])
    torch_x = torch.tensor(x_val, requires_grad=True)
    torch_out = torch_ln(torch_x)
    torch_out.backward(y_grad_val)
    expected_grad = torch_x.grad

    check_evaluator_output(
        evaluator,
        input_values={x: x_val, y_grad: y_grad_val},
        expected_outputs=[expected_grad]
    )

def test_softmax_backward_edge_cases():
    x = ad.Variable("x")
    y = ad.softmax(x)
    y_grad = ad.Variable("y_grad")
    x_grad = y.op.gradient(y, y_grad)[0]
    evaluator = ad.Evaluator(eval_nodes=[x_grad])

    # Test with extreme values
    x_val = torch.tensor([
        [1e3, -1e3, 0.0],
        [-1e3, 1e3, 0.0]
    ])
    y_grad_val = torch.ones_like(x_val)

    # Compare with PyTorch's softmax gradient
    torch_x = torch.tensor(x_val, requires_grad=True)
    torch_out = torch.nn.functional.softmax(torch_x, dim=-1)
    torch_out.backward(y_grad_val)
    expected_grad = torch_x.grad

    check_evaluator_output(
        evaluator,
        input_values={x: x_val, y_grad: y_grad_val},
        expected_outputs=[expected_grad]
    )

def test_matmul_backward_different_shapes():
    x1 = ad.Variable("x1")
    x2 = ad.Variable("x2")
    y = ad.matmul(x1, x2)
    y_grad = ad.Variable("y_grad")
    x1_grad, x2_grad = y.op.gradient(y, y_grad)
    evaluator = ad.Evaluator(eval_nodes=[x1_grad, x2_grad])

    # Test with A shape (2,3,3) and B shape (3,4)
    x1_val = torch.tensor([
        [[1.0, 2.0, 3.0],
         [4.0, 5.0, 6.0],
         [7.0, 8.0, 9.0]],
        [[9.0, 8.0, 7.0],
         [6.0, 5.0, 4.0],
         [3.0, 2.0, 1.0]]
    ], dtype=torch.float32)
    
    x2_val = torch.tensor([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0]
    ], dtype=torch.float32)
    
    y_grad_val = torch.ones((2, 3, 4), dtype=torch.float32)

    # Calculate expected gradients using PyTorch
    torch_x1 = torch.tensor(x1_val, requires_grad=True)
    torch_x2 = torch.tensor(x2_val, requires_grad=True)
    torch_out = torch.matmul(torch_x1, torch_x2)
    torch_out.backward(y_grad_val)
    expected_grad_x1 = torch_x1.grad
    expected_grad_x2 = torch_x2.grad

    check_evaluator_output(
        evaluator,
        input_values={x1: x1_val, x2: x2_val, y_grad: y_grad_val},
        expected_outputs=[expected_grad_x1, expected_grad_x2]
    )

def test_matmul_backward_batch():
    x1 = ad.Variable("x1")
    x2 = ad.Variable("x2")
    y = ad.matmul(x1, x2)
    y_grad = ad.Variable("y_grad")
    x1_grad, x2_grad = y.op.gradient(y, y_grad)
    evaluator = ad.Evaluator(eval_nodes=[x1_grad, x2_grad])

    # Test with batch dimensions
    batch_size = 16
    x1_val = torch.randn(batch_size, 10, 20)
    x2_val = torch.randn(batch_size, 20, 30)
    y_grad_val = torch.ones(batch_size, 10, 30)

    # Compare with PyTorch's gradient
    torch_x1 = torch.tensor(x1_val, requires_grad=True)
    torch_x2 = torch.tensor(x2_val, requires_grad=True)
    torch_out = torch.bmm(torch_x1, torch_x2)
    torch_out.backward(y_grad_val)
    expected_grad_x1 = torch_x1.grad
    expected_grad_x2 = torch_x2.grad

    check_evaluator_output(
        evaluator,
        input_values={x1: x1_val, x2: x2_val, y_grad: y_grad_val},
        expected_outputs=[expected_grad_x1, expected_grad_x2]
    )

# Add the new tests to the main execution
if __name__ == "__main__":
    test_matmul_different_batch_shapes()
    test_matmul_backward_different_shapes()
    # Run all test cases
    test_matmul_large_matrices()
    test_matmul_batch_dimension()
    test_layernorm_different_shapes()
    test_softmax_edge_cases()
    test_matmul_backward_different_sizes()
    test_relu_edge_cases()
    test_broadcast_complex_shapes()
    test_layernorm_backward_large()
    test_softmax_backward_edge_cases()
    test_matmul_backward_batch()
