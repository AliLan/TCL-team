"""Checks for the CECS 551 changes. Run from the repo root: python tests/test_colab_changes.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from taa.model.taa_yolov10 import AdaLEA, ObjectSelfAttention  # noqa: E402


def fake_batch(T=100, B=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    risk = [torch.randn(B, 2, generator=g, requires_grad=True) for _ in range(T)]
    preds = {'risk_score': risk, 'obj_attns': [[torch.zeros(0)] * B] * T,
             'detections': [(torch.zeros(B, 20, 6), torch.zeros(B, dtype=torch.long))] * T}
    batch = {'is_positive': torch.tensor([1, 0, 1][:B]), 'toa': torch.tensor([90., 101., 90.][:B])}
    return preds, batch


def test_focal_zero_is_adalea():
    preds, batch = fake_batch()
    base = AdaLEA(lambda_temporal=0., lambda_attn=0., fps=20., gamma=5.0)
    base.last_mtta = 1.5
    foc0 = AdaLEA(lambda_temporal=0., lambda_attn=0., fps=20., gamma=5.0, focal_gamma=0.0)
    foc0.last_mtta = 1.5
    a = base(preds, batch)['total_loss']
    preds2, batch2 = fake_batch()
    b = foc0(preds2, batch2)['total_loss']
    assert torch.equal(a, b), (a, b)


def test_focal_two_reduces_loss_and_has_grad():
    preds, batch = fake_batch()
    base = AdaLEA(lambda_temporal=0., lambda_attn=0., fps=20., gamma=5.0)(preds, batch)['total_loss']
    preds2, batch2 = fake_batch()
    foc = AdaLEA(lambda_temporal=0., lambda_attn=0., fps=20., gamma=5.0, focal_gamma=2.0)(preds2, batch2)['total_loss']
    assert 0 < foc.item() < base.item()
    foc.backward()
    assert preds2['risk_score'][0].grad is not None


def test_prev_mtta_is_used():
    preds, batch = fake_batch()
    l0 = AdaLEA(lambda_temporal=0., lambda_attn=0., fps=20., gamma=5.0)(preds, batch)['total_loss']
    crit = AdaLEA(lambda_temporal=0., lambda_attn=0., fps=20., gamma=5.0)
    crit.last_mtta = 2.0
    preds2, batch2 = fake_batch()
    l2 = crit(preds2, batch2)['total_loss']
    assert l2.item() > l0.item()  # earlier frames get weight once Phi(e-1) > 0


def test_self_attn_identity_and_masking():
    torch.manual_seed(0)
    sa = ObjectSelfAttention(280, num_heads=4)
    x = torch.randn(3, 20, 280)
    valid = torch.zeros(3, 20, dtype=torch.bool)
    valid[0, :5] = True
    valid[1, :20] = True          # clip 2 has no objects
    x = x * valid.unsqueeze(-1)
    y = sa(x, valid)
    assert torch.allclose(y, x, atol=1e-6)
    assert torch.isfinite(y).all()
    # after a change to W_o, a clip's output must not depend on another clip's objects
    torch.nn.init.normal_(sa.attn.out_proj.weight)
    x2 = x.clone()
    x2[1] = torch.randn(20, 280)
    y1, y2 = sa(x, valid), sa(x2, valid)
    assert torch.allclose(y1[0], y2[0], atol=1e-6)
    assert torch.all(y1[2] == 0)


def test_checkpoint_branch_same_grads_and_bn():
    """Gradient checkpointing of the object branch: same output, same grads, BN stats updated once."""
    import copy
    if not torch.cuda.is_available():
        print('  (skip checkpoint test: no GPU)')
        return
    from taa.model.taa_yolov10 import YOLOv10TAADetectionModel
    torch.manual_seed(0)
    m = YOLOv10TAADetectionModel(obj_feats_mode='all').cuda()
    m.train()
    feats = {0: torch.randn(1, 640, 20, 20, device='cuda'), 1: torch.randn(1, 320, 80, 80, device='cuda'),
             2: torch.randn(1, 640, 40, 40, device='cuda'), 3: torch.randn(1, 640, 20, 20, device='cuda')}
    rois = torch.tensor([[0, 10., 20., 200., 220.], [0, 300., 300., 420., 380.], [0, 5., 5., 60., 90.]],
                        device='cuda')
    m2 = copy.deepcopy(m)
    out1 = m._object_branch(feats, rois)
    out1.square().sum().backward()
    out2 = m2._checkpointed_object_branch(feats, rois)
    out2.square().sum().backward()
    assert torch.allclose(out1, out2, atol=1e-5)
    for (n, p1), (_, p2) in zip(m.named_parameters(), m2.named_parameters()):
        if 'detector' in n or p1.grad is None:
            continue
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3), n
    for b1, b2 in zip(m._branch_bns, m2._branch_bns):
        assert torch.allclose(b1.running_mean, b2.running_mean, atol=1e-6)
        assert torch.allclose(b1.running_var, b2.running_var, atol=1e-6)


def test_list_file_filter(tmp_root=None):
    from taa.dataset.DAD import DADDataset
    root = os.environ.get('DAD_ROOT')
    if not root:
        print('  (skip list-file test: set DAD_ROOT)')
        return
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tr = DADDataset(root, 'training', list_file=os.path.join(here, 'taa/data_splits/dad_train.txt'))
    va = DADDataset(root, 'training', list_file=os.path.join(here, 'taa/data_splits/dad_val.txt'), augment=False)
    assert (tr.n_pos_videos, tr.n_neg_videos) == (387, 704), (tr.n_pos_videos, tr.n_neg_videos)
    assert (va.n_pos_videos, va.n_neg_videos) == (68, 125)
    assert not va.transform.is_train and tr.transform.is_train
    assert all(p for _, p in tr.videos[:tr.n_pos_videos]) and not any(p for _, p in tr.videos[tr.n_pos_videos:])


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
