import torch

# initializing no. of data points 
N = 10

D_in = 1
D_out = 1

X = torch.randn(N, D_in)

true_W = torch.tensor([[2.0]])
true_B = torch.tensor(1.0)

y_true = X @ true_W + true_B + torch.randn(N, D_out) * 0.1

print(y_true)

# initializing model's weights and biases
W = torch.randn(1,1, requires_grad=True)
b = torch.randn(1, requires_grad=True)

print("Initial Weights : ", {W})
print("Initial Bias : ", {b})

def model(X_train, W, b) :

    return X @ W + b 

y_hat = model(X, W, b)

print(y_hat)

lr, epochs = 0.01, 1000

for i in range(1,epochs+1):

    y_hat = X @ W + b

    loss = torch.mean((y_true-y_hat)**2)

    loss.backward()

    with torch.no_grad():
        W -= lr * W.grad
        b -= lr * b.grad

    W.grad.zero_(); b.grad.zero_()

    print(f"Epochs : {i} | Loss : {loss}")







