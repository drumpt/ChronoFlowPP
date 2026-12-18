"""Vectorize execution while retaining the original microbatch loss weights."""


def masked_group_mean(numerator, denominator, group_size=None):
    if group_size is None:
        return numerator.sum() / denominator.sum().clamp(min=1.)
    batch = numerator.shape[0]
    if batch % group_size or denominator.shape[0] != batch:
        raise ValueError('Physical batch must contain complete virtual loss groups')
    groups = batch // group_size
    sums = numerator.reshape(groups, group_size, -1).sum((1, 2))
    counts = denominator.reshape(groups, group_size, -1).sum((1, 2)).clamp(min=1.)
    return (sums/counts).mean()


def set_virtual_loss_groups(model, group_size):
    for module in model.modules():
        module.virtual_loss_batch = group_size
