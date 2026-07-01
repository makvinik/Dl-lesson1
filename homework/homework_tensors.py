import torch

#ЗАДАНИЕ 1.1
print("Задание 1.1: Создание тензоров")
# - Тензор размером 3x4, заполненный случайными числами от 0 до 1
tensor_1 = torch.rand(3, 4)
print("1. Случайный тензор 3x4:")
print(tensor_1)
print()

# - Тензор размером 2x3x4, заполненный нулями
tensor_2 = torch.zeros(2, 3, 4)
print("2. Нулевой тензор 2x3x4:")
print(tensor_2)
print()

# - Тензор размером 5x5, заполненный единицами
tensor_3 = torch.ones(5, 5)
print("3. Единичный тензор 5x5:")
print(tensor_3)
print()

# - Тензор размером 4x4 с числами от 0 до 15 (используйте reshape)
tensor_4 = torch.arange(16).reshape(4, 4)
print("4. Тензор 4x4 с числами от 0 до 15:")
print(tensor_4)


#ЗАДАНИЕ 1.2
print("Задание 1.2: Операции с тензорами")

A = torch.rand(3, 4)
B = torch.rand(4, 3)

print("A (3x4):")
print(A)
print("B (4x3):")
print(B)
print()

# - Транспонирование тензора A
A_T = A.transpose(0, 1)
print("Транспонированный A (4x3):")
print(A_T)
print()

# - Матричное умножение A и B
matmul_result = A @ B
print("Матричное умножение A @ B (3x3):")
print(matmul_result)
print()

# - Поэлементное умножение A и транспонированного B
elementwise_result = A * B.T
print("Поэлементное умножение A * B.T (3x4):")
print(elementwise_result)
print()

# - Вычислите сумму всех элементов тензора A
sum_A = A.sum()
print("Сумма всех элементов A:")
print(sum_A)


#ЗАДАНИЕ 1.3
print("Задание 1.3: Индексация и срезы")

# тензор 5x5x5 со случайными числами
tensor_5x5x5 = torch.rand(5, 5, 5)

# 1. Первая строка
first_row = tensor_5x5x5[0, :, :]
print("Первая строка:")
print(first_row)
print()

# 2. Последний столбец
last_col = tensor_5x5x5[:, :, -1]
print("Последний столбец:")
print(last_col)
print()

# 3. Подматрица 2x2x2 из центра тензора
center_2x2x2 = tensor_5x5x5[2:4, 2:4, 2:4]
print("Подматрица 2x2x2 из центра:")
print(center_2x2x2)
print()

# 4. Все элементы с чётными индексами
even_indices = tensor_5x5x5[::2, ::2, ::2]
print("Элементы с чётными индексами (0,2,4):")
print(even_indices)
print(f"Размер: {even_indices.shape}")


#ЗАДАНИЕ 1.4
print("Задание 1.4: Работа с формами")

# Создаём тензор из 24 элементов
tensor_24 = torch.arange(24)
print("Исходный тензор из 24 элементов:")
print(tensor_24)
print()

# Преобразуем в формы
shapes = [(2, 12), (3, 8), (4, 6), (2, 3, 4), (2, 2, 2, 3)]

for shape in shapes:
    reshaped = tensor_24.reshape(shape)
    print(f"Форма {shape}:")
    print(reshaped)
    print()