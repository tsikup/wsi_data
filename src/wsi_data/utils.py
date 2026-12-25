def to_tuple(x, shape=3):
    if isinstance(x, (tuple, list)):
        return list(x)
    else:
        return [
            x,
        ] * shape
