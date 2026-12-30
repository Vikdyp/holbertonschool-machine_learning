# Recurrent neural networks

NumPy implementations of recurrent forward passes. Sequences use
`(time, batch, features)` order. Each example has its own distribution
over the output classes at each step.

| Modules | Operation |
| --- | --- |
| `0-rnn_cell.py`, `1-rnn.py` | Apply a tanh cell over an input sequence. |
| `2-gru_cell.py` | Reset past context and gate the update to a candidate state. |
| `3-lstm_cell.py` | Track long-term memory and the exposed hidden state. |
| `4-deep_rnn.py` | Feed each layer's hidden state into the layer above it. |
| `5-bi_forward.py`, `6-bi_backward.py`, `7-bi_output.py` | Build up a bidirectional cell in three independent modules. |
| `8-bi_rnn.py` | Align both directions and predict from their concatenation. |

The simple and stacked networks include the initial state at index zero.
The bidirectional network returns one pair of states per input, excluding
the initial states at the two boundaries. The modules use only NumPy.
