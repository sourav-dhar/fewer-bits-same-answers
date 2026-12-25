"""Fake datasets: a tiny calibration set."""


class Dataset:
    column_names = ["messages"]

    def __len__(self):
        return 1000

    def shuffle(self, seed=0):
        return self

    def select(self, rows):
        return self

    def map(self, func, remove_columns=None):
        return self


def load_dataset(name, split=None):
    return Dataset()
