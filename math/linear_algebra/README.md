# Linear algebra

The introductory exercises cover slicing, shapes, transposition,
elementwise operations, concatenation and matrix multiplication.

The advanced functions work across any number of dimensions.

- `np_slice` accepts a NumPy array and a dictionary mapping each selected
  axis to the arguments of a Python slice. It returns an independent copy.
- `add_matrices` adds rectangular nested lists of the same shape.
- `cat_matrices` joins two nested lists whose dimensions agree outside
  the chosen axis. Negative axes count from the last dimension.

Both list operations return `None` for incompatible shapes. The input
lists are assumed to be rectangular and nonempty.
