import unittest

import torch

from src.models import TriangularLinearShapeNN2D


class TriangularGradientTest(unittest.TestCase):
    def test_affine_displacement_on_skewed_triangle(self):
        coords = torch.tensor(
            [[0.2, 0.1], [1.3, 0.4], [0.5, 1.7]], dtype=torch.float64
        )
        connectivity = torch.tensor([[0, 1, 2]])
        model = TriangularLinearShapeNN2D(
            coords, connectivity, u_fixed=0.0
        ).double()
        A = torch.tensor([[0.31, 0.17], [-0.23, 0.42]], dtype=torch.float64)
        with torch.no_grad():
            model.u_free.copy_(coords @ A.T)
        points = torch.tensor([[0.2, 0.3], [0.1, 0.7]], dtype=torch.float64)
        _, _, grad = model(points, torch.tensor([0, 0]))
        torch.testing.assert_close(
            grad, A.expand_as(grad), rtol=0.0, atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
