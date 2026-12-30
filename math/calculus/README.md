# Calculus

The numbered exercises cover finite sums and products, differentiation,
partial derivatives, and integration. Files without extensions contain the
selected answer number for a multiple-choice exercise.

| Python module | Function | Result |
|---|---|---|
| `9-sum_total.py` | `summation_i_squared(n)` | Sum of the squares from 1 through `n` |
| `10-matisse.py` | `poly_derivative(poly)` | Coefficients of the derivative |
| `17-integrate.py` | `poly_integral(poly, C=0)` | Coefficients of a primitive with constant `C` |

Polynomial coefficients are ordered by increasing power. For example,
`[5, 3, 0, 1]` represents 5 + 3x + x³. Its derivative is 3 + 3x².
The functions use Python 3 and require no third-party packages.

Run this example from the project directory.

```python
total = __import__("9-sum_total").summation_i_squared
differentiate = __import__("10-matisse").poly_derivative
integrate = __import__("17-integrate").poly_integral

assert total(5) == 55
coefficients = [5, 3, 0, 1]
assert differentiate(coefficients) == [3, 0, 3]
assert integrate(coefficients) == [0, 5, 1.5, 0, 0.25]
assert differentiate(integrate(coefficients, 4)) == coefficients
```
