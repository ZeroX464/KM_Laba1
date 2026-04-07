import numpy as np
import pandas as pd
from scipy import stats

def f(x):
    return x**2 * np.cos(x)

I_true = 4 * np.pi
a, b = 0, 2*np.pi
alpha = 0.05

n_values = [1000, 5000, 10000, 50000, 100000, 1000000]

np.random.seed(42)

estimates = []
abs_errors = []
ci_lowers = []
ci_uppers = []
contains = []

for n in n_values:
    x = np.random.uniform(a, b, n)
    fx = f(x)
    
    I_est = (b - a) * np.mean(fx)
    abs_error = abs(I_est - I_true)
    
    std_fx = np.std(fx, ddof=1)
    std_I = (b - a) * std_fx / np.sqrt(n)
    
    z = stats.norm.ppf(1 - alpha/2)
    ci_lower = I_est - z*std_I
    ci_upper = I_est + z*std_I
    
    estimates.append(I_est)
    abs_errors.append(abs_error)
    ci_lowers.append(ci_lower)
    ci_uppers.append(ci_upper)
    contains.append("Да" if ci_lower <= I_true <= ci_upper else "Нет")

confidence = int((1-alpha)*100)

df = pd.DataFrame({
    'n': n_values,
    'Оценка': estimates,
    'Абс. ошибка': abs_errors,
    f'{confidence}% ДИ (нижн.)': ci_lowers,
    f'{confidence}% ДИ (верхн.)': ci_uppers,
    'Попадание': contains
})

print(f"Точное значение {I_true:.6f}")
print(df.to_string(index=False))