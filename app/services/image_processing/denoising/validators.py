def validate_kernel_size(kernel_size: int) -> int:
    """
    Ensures kernel size is a positive odd integer (required for Gaussian & Median Blur).
    """
    if kernel_size < 1:
        raise ValueError("Kernel size must be a positive integer.")
    if kernel_size % 2 == 0:
        kernel_size += 1  # Make it odd
    return kernel_size


def validate_positive_int(value: int, name: str) -> int:
    """
    Ensures a parameter is a positive integer.
    """
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def validate_positive_number_as_int(value, name: str = "Value") -> int:
    """
    Ensures a parameter is a positive number (int or float), 
    and returns it as an integer (rounded if float).
    """
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an int or float, got {type(value).__name__}.")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")
    return int(round(value))
