# Autograd

A tiny autograd engine and neural net library, written from scratch to understand how PyTorch's `backward()` actually works. Inspired by Karpathy's [micrograd](https://github.com/karpathy/micrograd).

No dependencies, just plain Python.

## Files

- `engine.py`: the `Value` class. It wraps a single number, remembers how it was computed, and can backpropagate gradients through the whole graph with `backward()`. Supports `+`, `-`, `*`, `/`, `**`, `tanh` and `relu`.
- `nn.py`: `Neuron`, `Layer` and `MLP`, built on top of `Value`. They all inherit `zero_grad()` from `Module`.
- `train.py`: trains a small MLP on a 4-example toy dataset with plain gradient descent.

## Run

```
python train.py
```

The loss should drop from around 5 to almost 0 within 50 rounds.

## Example

```python
from engine import Value

a = Value(2.0)
b = Value(-3.0)
L = a * b + a
L.backward()

print(a.grad)  # -2.0
print(b.grad)  # 2.0
```

## What I learned

- Every operation only needs to know its own local derivative. The chain rule does the rest.
- Gradients use `+=`, because a value used in several places gets a share from each.
- `backward()` is just a topological sort, then calling each node's `_backward` in reverse.
- That's also why `zero_grad()` exists.
