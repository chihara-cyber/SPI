# Let's generate and display the gradient descent trajectory on a contour map.
import numpy as np
import matplotlib.pyplot as plt

class ConjugateGradientDescent:
    def __init__(self, f, df, eta=0.05, eps=1e-6):
        self.f = f  # objective
        self.df = df  # gradient
        self.eta = eta  # learning rate
        self.eps = eps  # stopping threshold
        self.path_ = None

    def solve(self, x):
        """
        Params:
        x : Initial point.x
        """
        path = []
        objective_function = 
        residual = 

class GradientDescent:
    def __init__(self, f, df, eta=0.05, eps=1e-6):
        self.f = f  # objective
        self.df = df  # gradient
        self.eta = eta  # learning rate
        self.eps = eps  # stopping threshold
        self.path_ = None

    def solve(self, x):
        path = []
        grad = self.df(x)
        path.append(x.copy())
        while np.sum(grad**2) > self.eps**2:
            x = x - self.eta * grad
            grad = self.df(x)
            path.append(x.copy())
        self.path_ = np.array(path)
        self.x_ = x
        self.opt_ = self.f(x)   # fixed: use self.f
        self.grad_ = grad

def f(xy):
    x = xy[0]
    y = xy[1]
    return 6*x**2 - x*y + y**2 + x + 2*y

def df(xy):
    x = xy[0]
    y = xy[1]
    return np.array([12*x - y + 1, -x + 2*y + 2])

# Run GD
gd = GradientDescent(f, df, eta=0.15)
initial = np.array([1.0, 1.0])
gd.solve(initial)

# Grid for contours and vector field
x = np.linspace(-2, 2, 100)
y = np.linspace(-2, 2, 100)
X, Y = np.meshgrid(x, y)
Z = f(np.array((X, Y)))

# Make a single plot: contours + vector field (negative gradient) + path
plt.figure(figsize=(7, 6))

# Contours
levels = np.linspace(np.min(Z), np.max(Z), 20)
plt.contour(X, Y, Z, levels=levels)

# Vector field (steepest descent direction = -grad)
skip = 8  # subsample to avoid clutter
GX = 12*X - Y + 1
GY = -X + 2*Y + 2

# Path
plt.plot(gd.path_[:, 0], gd.path_[:, 1], marker='o', linewidth=2)
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True, linestyle=':')
plt.tight_layout()
plt.show()
