"""Customer repurchase prediction.

Who among your existing customers will buy again in the next N days, and how much?
The package knows nothing about any company: data comes in through a `TransactionSource`.
"""

from repurchase.features import FEATURES, snapshot, snapshots
from repurchase.model import RepurchaseModel
from repurchase.transactions import prepare_transactions

__version__ = "0.1.0"
__all__ = ["FEATURES", "RepurchaseModel", "prepare_transactions", "snapshot", "snapshots", "__version__"]
