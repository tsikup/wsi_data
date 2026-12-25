"""Small helper functions used by several modules."""
def to_tuple(x, shape=3):
    """
    Repeat a single value. The result is a list, not a tuple.

    :param x: one value, a list or a tuple
    :param shape: number of repeats for one value; not used for a list or tuple
    :return: a list with the values
    """
    if isinstance(x, (tuple, list)):
        return list(x)
    else:
        return [
            x,
        ] * shape


def check_resolution_names(names):
    """
    Raise if a name could be confused with the names that images and masks have in a transform.

    :param names: names of the resolutions
    :raises ValueError: if a name is "image" or "mask", or contains "_mask"
    """
    reserved = [name for name in names if name in ("image", "mask") or "_mask" in str(name)]
    if reserved:
        raise ValueError(
            "These names are not allowed for several resolutions, because tiles and masks could be mixed up "
            f"(`image`, `mask` and names containing `_mask`): {reserved}"
        )
