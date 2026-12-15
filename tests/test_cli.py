import unittest

from modelshrink import metrics
from modelshrink.cli import _pruned_bytes, _quant_bytes, _weight_counts
from modelshrink.nn import MLP
from modelshrink.prune import prune_model


class TestCliSizeHelpers(unittest.TestCase):
    def test_quantized_size_keeps_biases_fp32(self):
        # A single linear layer is the smallest supported MLP architecture.
        model = MLP([2, 3], seed=0)
        weights, biases = _weight_counts(model)

        for bits in (4, 8, 16):
            expected = (
                metrics.dense_bytes(weights, bits) + metrics.dense_bytes(biases, 32)
            )
            self.assertEqual(_quant_bytes(model, bits), expected)

    def test_pruned_quantized_size_keeps_biases_fp32(self):
        model = MLP([2, 3], seed=0)
        prune_model(model, sparsity=0.5)
        weights, biases = _weight_counts(model)
        nonzero = sum(int(lin.mask.sum()) for lin in model.linears)

        expected = (
            metrics.sparse_coo_bytes(nonzero, weights, value_bits=8)
            + metrics.dense_bytes(biases, 32)
        )
        self.assertEqual(_pruned_bytes(model, value_bits=8), expected)


if __name__ == "__main__":
    unittest.main()
