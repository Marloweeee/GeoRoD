"""Partition one optimizer budget without dividing any rollout group."""


def microbatches(count, accumulation, batch_size=None):
    if not count or accumulation < 1:
        raise ValueError("A nonempty update requires positive accumulation")
    # In SFT the fixed student batch size is measured in queries. In RLHF
    # the indivisible unit is one group, even when fewer groups are available.
    chunk = batch_size or (count + accumulation - 1) // accumulation
    if chunk * accumulation < count:
        raise ValueError("SFT batch exceeds the configured capacity")
    for start in range(0, count, chunk):
        yield range(start, min(count, start+chunk))
