import math


LOWER_BOUND = 1_000
UPPER_BOUND = 2_000_000
POINTS_PER_DECADE = 50
LOG_STEP = 1 / POINTS_PER_DECADE


def generate_ms():
    decades = math.log10(UPPER_BOUND / LOWER_BOUND)
    step_count = round(decades / LOG_STEP)

    values = [
        round(LOWER_BOUND * 10 ** (step * LOG_STEP))
        for step in range(step_count + 1)
    ]

    return values


if __name__ == "__main__":
    print(generate_ms())
