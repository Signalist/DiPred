import torch

from .oracles import PARTITIONS, optimum, summarize


def test_single_coefficient_keeps_bounded_and_free_gains():
    got = optimum(torch.tensor(3.), torch.tensor(2.))
    torch.testing.assert_close(got, torch.tensor([4., 4.5]))


def test_fine_groups_do_not_cancel_opposite_alignment():
    a = torch.tensor([-4., 3.])
    q = torch.tensor([2., 2.])
    torch.testing.assert_close(optimum(a,q),torch.tensor([4., 12.5]))
    torch.testing.assert_close(optimum(a.sum(),q.sum()),torch.tensor([0., .25]))


def test_scope_normalizes_all_oracles_by_the_same_field_size():
    a,q = torch.tensor(3.),torch.tensor(2.)
    values = {key: optimum(a,q) if key=='window' else torch.stack((a,q))
              for key in PARTITIONS}
    assert summarize([values],2.) == {key:[2.,2.25] for key in PARTITIONS}
