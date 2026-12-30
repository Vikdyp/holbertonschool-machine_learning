# Classification Using Neural Networks

The numbered modules build binary and multiclass classifiers from
scratch with NumPy. Each feature matrix has one example per column.

- Modules 0–7 cover a single neuron. Modules 8–15 add a hidden layer.
- Modules 16–23 implement a variable-depth network with He initialization,
  sigmoid activations, binary cross-entropy, backpropagation and training.
- Modules 24–25 convert between integer labels and one-hot columns.
- Module 26 saves and loads a complete binary classifier. Only load
  pickle files from a trusted source.
- Modules 27–28 use a softmax output with categorical cross-entropy.
  Module 28 supports `'sig'` and `'tanh'` in the hidden layers.

The plotting option needs Matplotlib. Pass `verbose=False, graph=False`
to train silently in the modules with progress reporting. Each training
call returns predictions and the loss after the final weight update.
