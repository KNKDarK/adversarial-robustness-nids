import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


@pytest.fixture()
def synthetic_raw_nsl_kdd(tmp_path):
    """
    Build two small, valid NSL-KDD-format files (43 columns, one-hot encodable
    categoricals) so the preprocessing/attack tests do not depend on the real
    dataset (which is not committed).
    """
    from src.preprocessing.nsl_kdd import COL_NAMES, CATEGORICAL_VOCABULARY

    rng = np.random.default_rng(0)

    def make_frame(n_rows, offset):
        rows = []
        services = CATEGORICAL_VOCABULARY["service"][:20]
        protocols = CATEGORICAL_VOCABULARY["protocol_type"]
        flags = CATEGORICAL_VOCABULARY["flag"]
        for i in range(n_rows):
            row = []
            for col in COL_NAMES:
                if col == "protocol_type":
                    row.append(protocols[i % len(protocols)])
                elif col == "service":
                    row.append(services[i % len(services)])
                elif col == "flag":
                    row.append(flags[i % len(flags)])
                elif col in ("label", "difficulty_level"):
                    row.append("")
                elif col == "src_bytes":
                    # strictly increasing -> the validation split always contains
                    # values above the train maximum
                    row.append(str(1000 + offset + i))
                elif col in ("duration", "dst_bytes", "count", "srv_count"):
                    row.append(str(int(rng.integers(0, 500))))
                else:
                    row.append(str(float(rng.random())))
            rows.append(row)
        df = np.array(rows, dtype=object)
        # alternating labels so the stratified split has both classes
        df[:, COL_NAMES.index("label")] = ["normal" if i % 2 == 0 else "neptune" for i in range(n_rows)]
        df[:, COL_NAMES.index("difficulty_level")] = ["20"] * n_rows
        return df

    train = make_frame(200, 0)
    test = make_frame(100, 10000)

    train_path = tmp_path / "KDDTrain+.txt"
    test_path = tmp_path / "KDDTest+.txt"
    np.savetxt(train_path, train, delimiter=",", fmt="%s")
    np.savetxt(test_path, test, delimiter=",", fmt="%s")
    return train_path, test_path
