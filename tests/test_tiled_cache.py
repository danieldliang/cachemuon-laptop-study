"""Check interpolation, full-matrix acceptance, fallback and checkpoint replay."""
import copy
import math
import unittest
from unittest.mock import patch

import torch

from cachemuon import optimizers as opt


class TiledCacheTest(unittest.TestCase):
    def setUp(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.enterContext(patch.object(opt, "USE_CUSTOM_KERNELS", False))

    def run_diagonal(self, scale, gamma, transpose, asynchronous):
        rows = 7
        m = torch.eye(rows, 24, device=self.device)
        p = torch.nn.Parameter(torch.zeros_like(m.T if transpose else m))
        optimizer = opt.Muon([p], "cache_tiled", gamma=gamma, lr=1, momentum=0,
                             weight_decay=0, async_gate=asynchronous, tile_rows=4, tile_blend=.5)
        q = torch.eye(rows, device=self.device, dtype=opt.DTYPE) * math.sqrt(rows)
        q[4:] *= scale
        optimizer.state[p]["cache"] = q.clone()
        p.grad = m.T.contiguous() if transpose else m.clone()
        optimizer.step()
        return optimizer, p, m, q

    def test_hit_repair_and_fallback(self):
        for transpose in (False, True):
            for asynchronous in (False, True):
                for scale, result in [(1, "hit"), (4, "interpolated"), (30, "miss")]:
                    with self.subTest(transpose=transpose, asynchronous=asynchronous, result=result):
                        optimizer, p, m, q = self.run_diagonal(scale, 5., transpose, asynchronous)
                        self.assertEqual(optimizer.log[0][1], result)
                        expected = q @ opt.normalize(m)
                        if result == "interpolated":
                            tile = optimizer.tile_log[p]
                            self.assertEqual((tile["start"], tile["stop"]), (4, 7))
                            self.assertGreater(tile["before"], 5.)
                            self.assertLessEqual(tile["after"], 5.)
                            local = opt.newton_schulz(m[4:]).float()
                            expected[4:] = (0.5 * expected[4:].float() + 0.5 * local).to(opt.DTYPE)
                        if result == "miss":
                            self.assertGreater(optimizer.tile_log[p]["after"], 5.)
                            expected = opt.newton_schulz(m)
                            self.assertTrue(torch.equal(optimizer.state[p]["cache"], opt.last_transform()))
                        else:
                            self.assertTrue(torch.equal(optimizer.state[p]["cache"], q))
                        self.assertTrue(torch.equal(-p, expected.T if transpose else expected))

    def test_cross_tile_correlations_count(self):
        # Each tile consists of orthonormal rows. The two tiles duplicate one
        # another, so a tile-only check would incorrectly report zero error.
        rows = torch.eye(2, 9, device=self.device).repeat(2, 1)
        q = torch.eye(4, device=self.device, dtype=opt.DTYPE) * rows.norm()
        candidate, probe = opt.check_with_tiles(q, rows, 2)
        self.assertAlmostEqual(probe[0].item(), 1.)
        self.assertAlmostEqual(opt.residual(candidate[:2]).item(), 0.)

    def test_single_tile_fallback_and_reload(self):
        p = torch.nn.Parameter(torch.zeros(3, 10, device=self.device))
        kwargs = dict(method="cache_tiled", gamma=-1., tile_rows=4)
        optimizer = opt.Muon([p], **kwargs)
        p.grad = torch.ones_like(p)
        optimizer.step()
        self.assertEqual(optimizer.log[0][1], "fresh")
        other = torch.nn.Parameter(p.detach().clone())
        resumed = opt.Muon([other], **kwargs)
        resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        other.grad = p.grad.clone()
        optimizer.step()
        resumed.step()
        self.assertEqual(optimizer.log[0][1], "miss")
        self.assertFalse(optimizer.tile_log)
        self.assertTrue(torch.equal(p, other))
        self.assertEqual(resumed.state[other]["cache"].dtype, opt.DTYPE)

    def test_irreparable_error_outside_selected_tile(self):
        rows = 16
        m = torch.eye(rows, 32, device=self.device)
        p = torch.nn.Parameter(torch.zeros_like(m))
        optimizer = opt.Muon([p], "cache_tiled", gamma=5., lr=1., weight_decay=0.,
                             momentum=0., tile_rows=4)
        q = torch.eye(rows, device=self.device, dtype=opt.DTYPE) * 4 * math.sqrt(rows)
        candidate, (_, tile, floor) = opt.check_with_tiles(q, m, 4)
        keep = torch.arange(rows, device=self.device) // 4 != int(tile)
        fixed_rows = candidate[keep]
        unchanged_error = (fixed_rows @ fixed_rows.T).float() - torch.eye(12, device=m.device)
        self.assertLessEqual(floor.item(), unchanged_error.norm().item() / math.sqrt(rows))
        self.assertGreater(floor.item(), optimizer.gamma)
        optimizer.state[p]["cache"] = q
        p.grad = m
        optimizer.step()
        self.assertEqual(optimizer.tile_skips, 1)
        self.assertFalse(optimizer.tile_log)
        self.assertTrue(torch.equal(-p, opt.newton_schulz(m)))


if __name__ == "__main__":
    unittest.main()
