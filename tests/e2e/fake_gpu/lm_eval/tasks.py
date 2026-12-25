from types import SimpleNamespace

from . import DOCS, GROUPS, _leaves


class TaskManager:
    def load(self, names):
        leaves = {
            leaf: SimpleNamespace(eval_docs=range(DOCS)) for n in names for leaf in _leaves(n)
        }
        return {"tasks": leaves, "group_map": {n: GROUPS[n] for n in names if n in GROUPS}}
