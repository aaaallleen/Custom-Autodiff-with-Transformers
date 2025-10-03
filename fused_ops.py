from typing import Any, Dict, List
import torch
from auto_diff import *

class MatMulLayerNormOp(Op):
    """Fused matrix multiplication and layer normalization operation."""

    def __call__(
        self, 
        node_A: Node, 
        node_B: Node, 
        normalized_shape: List[int], 
        eps: float = 1e-5
    ) -> Node:
        """
        Args:
            node_A: The first input node.
            node_B: The second input node.
            normalized_shape: The shape of the normalization axes.
            eps: The epsilon value to avoid division by zero.
        """
        return Node(
            inputs=[node_A, node_B],
            op=self,
            attrs={
                "normalized_shape": normalized_shape,
                "eps": eps
            },
            name=f"MatMulLayerNorm({node_A.name}@{node_B.name})",
        )

    def compute(self, node: Node, input_values: List[torch.Tensor]) -> torch.Tensor:
        """Return the fused matmul and layer normalization result."""
        assert len(input_values) == 2
        """TODO: your code here"""
        x = input_values[0] @ input_values[1]

        eps = node.attrs["eps"]
        dims = tuple(range(len(x.shape) - len(node.attrs["normalized_shape"]), len(x.shape)))

        mean = x.mean(dim=dims, keepdim=True)
        var = x.var(dim=dims, keepdim=True, unbiased=False)

        return (x - mean) / torch.sqrt(var + eps)
    
    def gradient(self, node: Node, output_grad: Node) -> List[Node]:
        """Given gradient of fused node, return partial adjoints to each input."""
        """TODO: your code here"""
        x, w = node.inputs
        eps = node.attrs["eps"]
        normalized_shape = node.attrs["normalized_shape"]  

        matmul_output = matmul(x, w)

        input_rank = len(normalized_shape)
        dims = tuple(range(-input_rank, 0))

        mean_val = mean(matmul_output, dims, keepdim=True)
        centered = sub(matmul_output, mean_val)
        var = mean(power(centered, 2.0), dims, keepdim=True)
        std = sqrt(add_by_const(var, eps))
        normalized = div(centered, std)

        term1 = div(output_grad, std)
        term2 = mean(term1, dims, keepdim=True)
        term3 = mul(normalized, mean(mul(term1, normalized), dims, keepdim=True))

        dx_norm = sub(sub(term1, term2), term3)

        grad_A = matmul(dx_norm, transpose(w, -1, -2))
        grad_B = matmul(transpose(x, -1, -2), dx_norm)

        return [grad_A, grad_B]

class MatMulSoftmaxOp(Op):
    """Fused matrix multiplication and softmax operation."""

    def __call__(
        self, 
        node_A: Node, 
        node_B: Node, 
        dim: int = -1
    ) -> Node:
        return Node(
            inputs=[node_A, node_B],
            op=self,
            attrs={
                "dim": dim
            },
            name=f"MatMulSoftmax({node_A.name}@{node_B.name})",
        )

    def compute(self, node: Node, input_values: List[torch.Tensor]) -> torch.Tensor:
        """Return the fused matmul and softmax result."""
        assert len(input_values) == 2
        """TODO: your code here"""
        x = input_values[0] @ input_values[1]

        dim = node.attrs["dim"]

        x_max = torch.max(x, dim=dim, keepdim=True)[0]
        x_exp = torch.exp(x - x_max)
        sum_x_exp = torch.sum(x_exp, dim=dim, keepdim=True)

        return x_exp / sum_x_exp
    


    def gradient(self, node: Node, output_grad: Node) -> List[Node]:
        """Given gradient of fused node, return partial adjoints to each input."""
        # First compute the forward pass result we need for softmax gradient
        """TODO: your code here"""
        A, B = node.inputs
        dim = node.attrs["dim"]

        matmul_output = matmul(A, B)

        softmax_output = softmax(matmul_output, dim)

        grad_sum = sum_op(softmax_output * output_grad, dim, keepdim=True)
        dx = softmax_output * (output_grad - grad_sum)

        grad_A = matmul(dx, transpose(B, -1, -2))
        grad_B = matmul(transpose(A, -1, -2), dx)

        return [grad_A, grad_B]

# Create global instances of the fused ops
matmul_layernorm = MatMulLayerNormOp()
matmul_softmax = MatMulSoftmaxOp()