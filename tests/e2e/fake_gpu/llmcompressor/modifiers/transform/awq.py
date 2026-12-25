class AWQModifier:
    def __init__(self, **kwargs):
        if kwargs:
            raise TypeError(f"AWQModifier takes no quantization arguments: {sorted(kwargs)}")
