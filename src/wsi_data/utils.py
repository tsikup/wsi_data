def to_tuple(x, shape=3):
    if isinstance(x, (tuple, list)):
        return list(x)
    else:
        return [
            x,
        ] * shape


def check_resolution_names(names):
    """Raise if a name could be confused with the names that images and masks have in a transform."""
    reserved = [name for name in names if name in ("image", "mask") or "_mask" in str(name)]
    if reserved:
        raise ValueError(
            "These names are not allowed for several resolutions, because tiles and masks could be mixed up "
            f"(`image`, `mask` and names containing `_mask`): {reserved}"
        )
