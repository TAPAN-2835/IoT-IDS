import torch

from src.models import UnifiedCNNGRU


def test_unified_cnn_gru_shapes_and_order():
    torch.manual_seed(0)
    m = UnifiedCNNGRU(d_packet=41, d_cic=36, num_classes=20, d_agg=53).eval()
    seq, agg, cic = torch.randn(4, 10, 41), torch.randn(4, 53), torch.randn(3, 36)
    out = m(seq, agg, cic)
    assert out.shape == (7, 20)
    # Edge rows first, then CICIoT2023 rows; each branch on its own gives the same logits
    assert torch.allclose(out[:4], m(seq, agg, None), atol=1e-6)
    assert torch.allclose(out[4:], m(None, None, cic), atol=1e-6)


def test_unified_cnn_gru_uses_packet_order():
    torch.manual_seed(0)
    m = UnifiedCNNGRU(d_packet=5, d_cic=8, num_classes=3).eval()
    seq = torch.randn(2, 10, 5)
    assert not torch.allclose(m(seq), m(seq.flip(1)))  # the GRU reads packets in order
