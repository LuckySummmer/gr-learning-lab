import numpy as np
import sklearn as sk
import yaml
import pytest
import sys


def main() -> None:
    print(sys.executable, sys.version)
    print(
        np.__version__, sk.__version__, yaml.__version__, pytest.__version__
    )
    X = np.array(
        [1,2,3], dtype=np.float32
    )
    result = 2 * X
    print(result)


if __name__ == "__main__":
    main()