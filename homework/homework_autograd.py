import torch

# ЗАДАНИЕ 2.1
print("Задание 2.1: Простые вычисления с градиентами")
# Создайте тензоры x, y, z с requires_grad=True
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)
z = torch.tensor(4.0, requires_grad=True)

# Вычислите функцию: f(x,y,z) = x^2 + y^2 + z^2 + 2*x*y*z
f = x**2 + y**2 + z**2 + 2*x*y*z

# Найдите градиенты по всем переменным
f.backward()

# Выводим градиенты по каждому параметру
print(f"df/dx = {x.grad}")
print(f"df/dy = {y.grad}")
print(f"df/dz = {z.grad}")
print()

# проверяем результат, подставляем значения x = 2, y = 3, z = 4
# частная производная по x: 2x+2yz, df/dx=2∗2+2∗3∗4=4+24=28 - совпадает
# частная производная по y: 2y+2xz, df/dy=2∗3+2∗2∗4=6+16=22 - совпадает
# частная производная по z: 2z+2xy, df/dz=2∗4+2∗2∗3=8+12=20 - совпадает

# ЗАДАНИЕ 2.2
print("Задание 2.2: Градиент функции потерь")

x_data = torch.tensor([1.0, 2.0, 3.0, 4.0])
y_true = torch.tensor([2.0, 4.0, 6.0, 8.0])

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

y_pred = w * x_data + b
loss = ((y_pred - y_true) ** 2).mean()
loss.backward()

print(f"Градиент по w: {w.grad.item()}")
print(f"Градиент по b: {b.grad.item()}")
print()

# ВЫВОД: Полученные значения - отрицательные градиенты указывают, что для уменьшения ошибки
# параметры w и b нужно увеличивать, что означает двигаться против градиента


#ЗАДАНИЕ 2.3
print("Задание 2.3: Цепное правило")

# 1. Градиент через backward()
x1 = torch.tensor(1.0, requires_grad=True)
f1 = torch.sin(x1**2 + 1)
f1.backward()
print(f"df/dx (PyTorch backward): {x1.grad.item()}")

# 2. Градиент через torch.autograd.grad
x2 = torch.tensor(1.0, requires_grad=True)
f2 = torch.sin(x2**2 + 1)
grad_autograd = torch.autograd.grad(f2, x2, create_graph=False)[0]
print(f"df/dx (autograd.grad): {grad_autograd.item()}")


#ВЫВОД: Функция: f(x) = sin(x^2 + 1) - По цепному правилу: df/dx = cos(x^2 + 1) * 2x
# При x = 1: df/dx = cos(2) * 2 ≈ -0.8323. Оба способа в Pytorch дают этот одинаковый результат =>
# значит цепное правило работает

