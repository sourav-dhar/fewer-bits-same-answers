from types import SimpleNamespace


def preset_name_to_scheme(name, targets):
    return SimpleNamespace(weights=SimpleNamespace(group_size=128), input_activations=None)
