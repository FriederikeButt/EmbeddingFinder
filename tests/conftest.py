import json
import os

import pytest

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INV = os.path.join(DATA, "inventory")
KEYS = ["B%d" % i for i in range(1, 10)] + ["F%d" % i for i in range(1, 6)]


@pytest.fixture(scope="session")
def expected():
    return json.load(open(os.path.join(INV, "expected.json")))["embeddings"]


def inventory(key):
    from embedfind import Embedding
    return Embedding.load(os.path.join(INV, key + ".json"))
