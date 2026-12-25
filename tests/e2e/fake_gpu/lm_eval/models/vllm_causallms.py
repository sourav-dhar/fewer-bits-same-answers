from fake_scenario import profile


class VLLM:
    def __init__(self, pretrained, **kwargs):
        self.behaviour = profile(pretrained)
