import time
import logging
import random
from functools import wraps

class RateLimitException(Exception):
    pass

def rate_limited(max_calls_per_min: int):
    """Decorator per limitare le chiamate per minuto."""
    min_interval = 60.0 / max_calls_per_min
    last_called = [0.0]

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            elapsed = time.time() - last_called[0]
            left_to_wait = min_interval - elapsed
            if left_to_wait > 0:
                time.sleep(left_to_wait)
            try:
                result = func(*args, **kwargs)
                last_called[0] = time.time()
                return result
            except Exception as e:
                last_called[0] = time.time()
                raise e
        return wrapper
    return decorator

def retry_with_backoff(retries=3, backoff_in_seconds=2):
    """Decorator per gestire retry con backoff esponenziale su errori di rete o 429/5xx."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            x = 0
            while x < retries:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    x += 1
                    if x == retries:
                        logging.error(f"Tentativi esauriti ({retries}) per {func.__name__}: {e}")
                        raise e
                    sleep_time = (backoff_in_seconds * 2 ** (x - 1)) + random.uniform(0, 1)
                    logging.warning(f"Errore in {func.__name__}: {e}. Riprovo tra {sleep_time:.2f}s (Tentativo {x}/{retries})...")
                    time.sleep(sleep_time)
        return wrapper
    return decorator
