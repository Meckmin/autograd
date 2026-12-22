from nn import MLP

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]

ys = [1.0, -1.0, -1.0, 1.0]

model = MLP(3, [4, 4, 1])

for i in range(50):
    loss = 0
    for x, y in zip(xs, ys):
        prediction = model(x)
        loss += (prediction - y) ** 2
    model.zero_grad()
    loss.backward()
    for param in model.parameters():
        param.data -= 0.05 * param.grad
    print(f"Round: {i + 1}, Loss: {loss.data:.2f}")