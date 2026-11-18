"""CPU contracts of the contact-window HOI (HOI@K) metric."""
import torch

from utils.hoi_metrics import compute_hoi_error_at_gt_contact, dilate_mask, hoi_window_errors


def test_dilate_mask_grows_runs_and_clips_at_ends():
    m = torch.tensor([0, 0, 0, 1, 1, 0, 0, 0, 0, 1], dtype=torch.bool)
    assert dilate_mask(m, 0).tolist() == m.tolist()
    assert dilate_mask(m, 2).int().tolist() == [0, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    assert dilate_mask(torch.zeros(5, dtype=torch.bool), 3).sum() == 0


def test_window_zero_reproduces_contact_hoi():
    torch.manual_seed(0)
    T = 50
    pred_obj, gt_obj = torch.randn(T, 3), torch.randn(T, 3)
    pred_hand, gt_hand = torch.randn(T, 2, 3), torch.randn(T, 2, 3)
    left = torch.zeros(T, dtype=torch.bool); left[10:20] = True
    right = torch.zeros(T, dtype=torch.bool); right[15:30] = True
    reference = compute_hoi_error_at_gt_contact(pred_obj, gt_obj, pred_hand, gt_hand, left, right)
    rel = torch.stack([torch.linalg.norm((pred_obj - pred_hand[:, h]) - (gt_obj - gt_hand[:, h]), dim=-1)
                       for h in (0, 1)], dim=-1) * 100.0
    obs = hoi_window_errors(rel, left, right, windows=(0, 5))
    assert abs(obs['win0'].mean().item() - reference) < 1e-4
    assert obs['trans0'].numel() == 0
    # Window 5 adds 5 frames on each side of each hand's single contact run.
    assert obs['trans5'].numel() == 20 and obs['win5'].numel() == 10 + 15 + 20


def test_transition_frames_exclude_contact_and_count_each_hand():
    rel = torch.stack([torch.full((12,), 1.0), torch.full((12,), 2.0)], dim=-1)
    left = torch.zeros(12, dtype=torch.bool); left[4:6] = True
    right = torch.zeros(12, dtype=torch.bool)
    obs = hoi_window_errors(rel, left, right, windows=(3,))
    assert obs['trans3'].tolist() == [1.0] * 6      # frames 1-3 and 6-8 of the left hand only
    assert obs['win3'].numel() == 8
