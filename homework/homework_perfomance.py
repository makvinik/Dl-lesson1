import torch
import time

print("ПРИМЕЧАНИЕ: код выполнен в Google Colab (GPU: Tesla T4). Локально CUDA нет.")


# ЗАДАНИЕ 3.1 - Подготовка данных
# размеры матриц
sizes = [
    (64, 1024, 1024),
    (128, 512, 512),
    (256, 256, 256)
]

# операции
operations = [
    ('matmul', lambda A, B: torch.matmul(A, B)),
    ('add', lambda A, B: A + B),
    ('mul', lambda A, B: A * B),
    ('transpose', lambda A, _: A.transpose(1, 2)),
    ('sum', lambda A, _: A.sum())
]

# ЗАДАНИЕ 3.2 - Функции измерения времени
def time_cpu(func, A, B):
    start = time.perf_counter()
    func(A, B)
    end = time.perf_counter()
    return (end - start) * 1000

def time_gpu(func, A, B):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    func(A, B)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)

# ЗАДАНИЕ 3.3 - Сравнение операций
def run_benchmark(device):
    results = {}
    for size in sizes:
        print(f"  Тестируем размер {size} на {device}...")
        # Создаём тензоры на нужном устройстве
        A = torch.randn(*size, device=device)
        B = torch.randn(*size, device=device)
        results[size] = {}
        for name, func in operations:
            if device.type == 'cuda':
                t = time_gpu(func, A, B)
            else:
                t = time_cpu(func, A, B)
            results[size][name] = t
    return results

# проверка - есть ли GPU
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f" GPU найден: {gpu_name}")
    device_gpu = torch.device('cuda')
else:
    print("GPU не найден, только CPU.")
    device_gpu = None

device_cpu = torch.device('cpu')

# Запускаем бенчмарк на CPU (всегда)
cpu_results = run_benchmark(device_cpu)

# Запускаем на GPU, если доступен
if device_gpu is not None:
    gpu_results = run_benchmark(device_gpu)
else:
    gpu_results = None

# ------------------------------------------------------------
# Вывод таблицы результатов
# ------------------------------------------------------------
print("\n" + "="*100)
print(f"{'Операция':<15} | {'Размер':<20} | {'CPU (мс)':<12} | {'GPU (мс)':<12} | {'Ускорение':<10}")
print("-"*100)

for size in sizes:
    size_str = f"{size[0]}×{size[1]}×{size[2]}"
    for name, _ in operations:
        cpu_t = cpu_results[size][name]
        if gpu_results is not None:
            gpu_t = gpu_results[size][name]
            speedup = cpu_t / gpu_t if gpu_t > 0 else float('inf')
            gpu_str = f"{gpu_t:.3f}"
            speed_str = f"{speedup:.2f}x"
        else:
            gpu_str = "N/A"
            speed_str = "N/A"
        print(f"{name:<15} | {size_str:<20} | {cpu_t:<12.3f} | {gpu_str:<12} | {speed_str:<10}")
    print("-"*100)

print("\n--- Анализ результатов ---")

if gpu_results is not None:
    for size in sizes:
        # Для каждого размера найдём операцию с максимальным ускорением
        best_op = max(operations, key=lambda op: cpu_results[size][op[0]] / gpu_results[size][op[0]])
        best_speedup = cpu_results[size][best_op[0]] / gpu_results[size][best_op[0]]
        size_str = f"{size[0]}×{size[1]}×{size[2]}"
        print(f"\nРазмер {size_str}:")
        print(f"  Максимальное ускорение у операции '{best_op[0]}': {best_speedup:.2f}x")
        # Найдём операцию с наименьшим ускорением
        worst_op = min(operations, key=lambda op: cpu_results[size][op[0]] / gpu_results[size][op[0]])
        worst_speedup = cpu_results[size][worst_op[0]] / gpu_results[size][worst_op[0]]
        print(f"  Минимальное ускорение у операции '{worst_op[0]}': {worst_speedup:.2f}x")