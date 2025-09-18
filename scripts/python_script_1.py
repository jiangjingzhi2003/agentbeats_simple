
def is_prime(num):
    if num < 2:
        return False
    if num == 2:
        return True
    if num % 2 == 0:
        return False
    for i in range(3, int(num ** 0.5) + 1, 2):
        if num % i == 0:
            return False
    return True

def sum_of_prime_squares(n):
    total = 0
    for i in range(2, n+1):
        if is_prime(i):
            total += i * i
    return total % 1000

n = 83414
print(sum_of_prime_squares(n))
