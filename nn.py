import random
from engine import Value

class Module:
    def parameters(self):
        return []

    def zero_grad(self):
        for param in self.parameters():
            param.grad = 0

class Neuron(Module):
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0)

    def __call__(self, x):
        paired = zip(x, self.w)
        z = sum(xi * wi for xi, wi in paired) + self.b
        return z.tanh()

    def parameters(self):
        b = [self.b]
        return self.w + b

class Layer(Module):
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        out = [neuron(x) for neuron in self.neurons]
        return out if len(out) != 1 else out[0]

    def parameters(self):
        return [params for neuron in self.neurons for params in neuron.parameters()]

class MLP(Module):
    def __init__(self, nin, nouts):
        self.layer_dims = [nin] + nouts
        self.layers = []

        for i in range(len(self.layer_dims) - 1):
            fan_in, fan_out = self.layer_dims[i], self.layer_dims[i + 1]
            self.layers.append(Layer(fan_in, fan_out))

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [params for layer in self.layers for params in layer.parameters()]
