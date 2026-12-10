"""Local exact adjacent-time interpolation and its odd/even decomposition."""

import torch

from learned_basis import field_from, tiles


def vectors(field):
    # [sample, tile-row, tile-column, lead, local velocity coordinate]
    return tiles(field).transpose(3, 4).flatten(4)


def field(blocks):
    return field_from(blocks.unflatten(-1, (2, 8, 16)).transpose(3, 4))


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def remove_component(value, direction):
    return value - dot(value, direction) / dot(direction, direction).clamp_min(1e-16) * direction


def adjacent(last, point):
    previous = torch.cat((last, point[:, :, :-1]), dim=2)
    following = torch.cat((point[:, :, 1:], point[:, :, -1:]), dim=2)
    left = vectors(previous - point)
    right = vectors(following - point)
    return (right - left) * .5, (right + left) * .5


def spatial(point, odd):
    horizontal = vectors(torch.cat((point[..., 1:], point[..., -1:]), -1) -
                         torch.cat((point[..., :1], point[..., :-1]), -1)) * .5
    vertical = vectors(torch.cat((point[..., 1:, :], point[..., -1:, :]), -2) -
                       torch.cat((point[..., :1, :], point[..., :-1, :]), -2)) * .5
    vertical = remove_component(vertical, horizontal)
    remainder = remove_component(remove_component(odd, horizontal), vertical)
    return horizontal, vertical, remainder


def shift(direction, even, coefficient):
    return coefficient * direction + coefficient.abs() * even


def optimal_coefficient(y, v, lower=-1.):
    return (dot(y, v) / dot(v, v).clamp_min(1e-16)).clamp(min=lower, max=1.)


def oracle_shift(y, odd, even):
    forward = odd + even
    backward = even - odd
    ahead = optimal_coefficient(y, forward, lower=0.)
    behind = optimal_coefficient(y, backward, lower=0.)
    a = ahead * forward
    b = behind * backward
    return torch.where(dot(a, a) - 2 * dot(y, a) <= dot(b, b) - 2 * dot(y, b), ahead, -behind)
