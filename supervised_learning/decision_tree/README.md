# Decision trees and random forests

The numbered Python modules build classifiers and outlier detectors with
NumPy. Each row of the input matrix describes one observation. For a split
on feature `j`, values greater than the threshold go left. Values at or
below the threshold go right.

| Files | Behavior |
|---|---|
| 0–3 | Measure depth, count nodes, print branches and enumerate leaves. |
| 4–6 | Track feature bounds and use them to classify a batch of rows. |
| 7–8 | Fit trees using random thresholds or weighted Gini impurity. |
| 9 | Vote across randomized trees to choose a class for each row. |
| 10–11 | Average isolation depths and rank the shortest paths first. |

If all remaining rows have the same features, no threshold can separate
them. A classifier returns the most frequent label at that leaf. An
isolation tree returns the depth reached. A constant feature is excluded
from the Gini comparison while other features can still split the data.

Run this example from this directory with NumPy 1.25.2 installed.

```python
import numpy as np

Decision_Tree = __import__("8-build_decision_tree").Decision_Tree
samples = np.array([[0, 1], [0, 2], [0, 3], [0, 4]])
labels = np.array([0, 0, 1, 1])
tree = Decision_Tree(split_criterion="Gini")
tree.fit(samples, labels)
assert tree.predict(samples).tolist() == [0, 0, 1, 1]
```
