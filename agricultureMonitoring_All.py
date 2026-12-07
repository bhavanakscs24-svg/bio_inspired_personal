
import random
import math

random.seed(42)

# ---------------------------------
# COMMON AGRICULTURE DATA
# ---------------------------------

SOIL_MOISTURE = 30
TEMPERATURE = 32
HUMIDITY = 60
RAINFALL = 5

WATER_MIN, WATER_MAX = 0, 100
FERT_MIN, FERT_MAX = 0, 10

POP = 30
ITERATIONS = 100

# Solution = [water in litres, fertilizer in kg]


def clamp(x, low, high):
    return max(low, min(high, x))


def random_solution():
    return [
        random.uniform(WATER_MIN, WATER_MAX),
        random.uniform(FERT_MIN, FERT_MAX)
    ]


# ---------------------------------
# COMMON OBJECTIVE FUNCTION
# ---------------------------------

def cost(solution):
    water, fertilizer = solution

    # Simplified soil moisture model
    final_moisture = (
        SOIL_MOISTURE + 0.25 * water + 0.2 * RAINFALL
    )

    target_moisture = 45
    target_fertilizer = 5

    water_cost = 0.2 * water
    fertilizer_cost = 2 * fertilizer

    moisture_penalty = 5 * (
        final_moisture - target_moisture
    ) ** 2

    fertilizer_penalty = 3 * (
        fertilizer - target_fertilizer
    ) ** 2

    return (
        water_cost + fertilizer_cost
        + moisture_penalty + fertilizer_penalty
    )


def show_result(name, solution):
    water, fertilizer = solution

    print("\n", name)
    print("Water required:", round(water, 2), "litres")
    print("Fertilizer required:", round(fertilizer, 2), "kg")
    print("Minimum cost:", round(cost(solution), 4))


# ---------------------------------
# 1. GENETIC ALGORITHM (GA)
# ---------------------------------

def genetic_algorithm():
    population = [random_solution() for _ in range(POP)]

    for _ in range(ITERATIONS):
        population.sort(key=cost)

        new_population = population[:2]

        while len(new_population) < POP:
            p1 = random.choice(population[:15])
            p2 = random.choice(population[:15])

            child = [
                (p1[0] + p2[0]) / 2,
                (p1[1] + p2[1]) / 2
            ]

            if random.random() < 0.2:
                child[0] += random.uniform(-10, 10)

            if random.random() < 0.2:
                child[1] += random.uniform(-2, 2)

            child[0] = clamp(child[0], WATER_MIN, WATER_MAX)
            child[1] = clamp(child[1], FERT_MIN, FERT_MAX)

            new_population.append(child)

        population = new_population

    return min(population, key=cost)


# ---------------------------------
# 2. PARTICLE SWARM OPTIMIZATION
# ---------------------------------

def pso():
    particles = [random_solution() for _ in range(POP)]
    velocities = [[0, 0] for _ in range(POP)]

    pbest = [p[:] for p in particles]
    gbest = min(pbest, key=cost)[:]

    w, c1, c2 = 0.7, 1.5, 1.5

    for _ in range(ITERATIONS):
        for i in range(POP):
            for j in range(2):
                r1 = random.random()
                r2 = random.random()

                velocities[i][j] = (
                    w * velocities[i][j]
                    + c1 * r1 * (pbest[i][j] - particles[i][j])
                    + c2 * r2 * (gbest[j] - particles[i][j])
                )

                particles[i][j] += velocities[i][j]

            particles[i][0] = clamp(
                particles[i][0], WATER_MIN, WATER_MAX
            )
            particles[i][1] = clamp(
                particles[i][1], FERT_MIN, FERT_MAX
            )

            if cost(particles[i]) < cost(pbest[i]):
                pbest[i] = particles[i][:]

        gbest = min(pbest, key=cost)[:]

    return gbest


# ---------------------------------
# 3. ANT COLONY OPTIMIZATION (ACO)
# ---------------------------------

def aco():
    water_levels = list(range(0, 101, 5))
    fertilizer_levels = [i * 0.5 for i in range(21)]

    # Pheromone for each water-fertilizer combination
    pheromone = [
        [1.0 for _ in fertilizer_levels]
        for _ in water_levels
    ]

    evaporation = 0.3
    best = [50, 5]

    for _ in range(ITERATIONS):
        solutions = []

        for _ in range(POP):
            probabilities = []

            for i, water in enumerate(water_levels):
                for j, fertilizer in enumerate(fertilizer_levels):
                    sol = [water, fertilizer]

                    desirability = 1 / (1 + cost(sol))
                    probabilities.append(
                        pheromone[i][j] * desirability
                    )

            chosen = random.choices(
                range(len(probabilities)),
                weights=probabilities,
                k=1
            )[0]

            i = chosen // len(fertilizer_levels)
            j = chosen % len(fertilizer_levels)

            solutions.append([
                water_levels[i],
                fertilizer_levels[j]
            ])

        current = min(solutions, key=cost)

        if cost(current) < cost(best):
            best = current[:]

        # Evaporate pheromone
        for i in range(len(water_levels)):
            for j in range(len(fertilizer_levels)):
                pheromone[i][j] *= (1 - evaporation)

        # Deposit pheromone on the best solution
        wi = water_levels.index(best[0])
        fi = fertilizer_levels.index(best[1])

        pheromone[wi][fi] += 10 / (1 + cost(best))

    return best


# ---------------------------------
# 4. CUCKOO SEARCH (CS)
# ---------------------------------

def levy_flight():
    beta = 1.5

    sigma = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (
            math.gamma((1 + beta) / 2)
            * beta
            * 2 ** ((beta - 1) / 2)
        )
    ) ** (1 / beta)

    u = random.gauss(0, sigma)
    v = random.gauss(0, 1)

    return u / (abs(v) ** (1 / beta) + 1e-10)


def cuckoo_search():
    nests = [random_solution() for _ in range(POP)]
    pa = 0.25

    for _ in range(ITERATIONS):
        best = min(nests, key=cost)

        for i in range(POP):
            new = [
                nests[i][0] + levy_flight() * 5,
                nests[i][1] + levy_flight() * 0.5
            ]

            new[0] = clamp(new[0], WATER_MIN, WATER_MAX)
            new[1] = clamp(new[1], FERT_MIN, FERT_MAX)

            j = random.randrange(POP)

            if cost(new) < cost(nests[j]):
                nests[j] = new

        # Abandon some nests
        for i in range(POP):
            if random.random() < pa:
                nests[i] = random_solution()

        # Preserve the best solution
        worst = max(range(POP), key=lambda i: cost(nests[i]))
        if cost(best) < cost(nests[worst]):
            nests[worst] = best[:]

    return min(nests, key=cost)


# ---------------------------------
# 5. GREY WOLF OPTIMIZER (GWO)
# ---------------------------------

def gwo():
    wolves = [random_solution() for _ in range(POP)]

    for iteration in range(ITERATIONS):
        wolves.sort(key=cost)

        alpha = wolves[0][:]
        beta = wolves[1][:]
        delta = wolves[2][:]

        a = 2 - 2 * iteration / ITERATIONS

        new_wolves = []

        for wolf in wolves:
            new_position = []

            for j in range(2):
                positions = []

                for leader in [alpha, beta, delta]:
                    r1 = random.random()
                    r2 = random.random()

                    A = 2 * a * r1 - a
                    C = 2 * r2

                    D = abs(C * leader[j] - wolf[j])
                    positions.append(leader[j] - A * D)

                new_position.append(sum(positions) / 3)

            new_position[0] = clamp(
                new_position[0], WATER_MIN, WATER_MAX
            )
            new_position[1] = clamp(
                new_position[1], FERT_MIN, FERT_MAX
            )

            new_wolves.append(new_position)

        wolves = new_wolves

    return min(wolves, key=cost)


# ---------------------------------
# 6. PARALLEL CELLULAR ALGORITHM
# ---------------------------------

def pca():
    rows, cols = 5, 6

    grid = [
        [random_solution() for _ in range(cols)]
        for _ in range(rows)
    ]

    for _ in range(ITERATIONS):
        new_grid = [[None] * cols for _ in range(rows)]

        for r in range(rows):
            for c in range(cols):

                neighbors = [
                    grid[r][c],
                    grid[(r + 1) % rows][c],
                    grid[(r - 1) % rows][c],
                    grid[r][(c + 1) % cols],
                    grid[r][(c - 1) % cols]
                ]

                best_neighbor = min(neighbors, key=cost)

                new = [
                    grid[r][c][0] + random.random() * (
                        best_neighbor[0] - grid[r][c][0]
                    ),
                    grid[r][c][1] + random.random() * (
                        best_neighbor[1] - grid[r][c][1]
                    )
                ]

                if random.random() < 0.2:
                    new[0] += random.uniform(-5, 5)
                    new[1] += random.uniform(-1, 1)

                new[0] = clamp(new[0], WATER_MIN, WATER_MAX)
                new[1] = clamp(new[1], FERT_MIN, FERT_MAX)

                new_grid[r][c] = (
                    new if cost(new) < cost(grid[r][c])
                    else grid[r][c][:]
                )

        grid = new_grid

    return min(
        [item for row in grid for item in row],
        key=cost
    )


# ---------------------------------
# 7. GENE EXPRESSION ALGORITHM (GEA)
# Simplified binary gene encoding
# ---------------------------------

def decode_gene(bits, low, high):
    value = int("".join(map(str, bits)), 2)
    maximum = 2 ** len(bits) - 1

    return low + (high - low) * value / maximum


def encode_gene(value, low, high, length=10):
    maximum = 2 ** length - 1
    number = round((value - low) / (high - low) * maximum)

    return list(map(int, format(number, f"0{length}b")))


def decode_chromosome(chromosome):
    water = decode_gene(chromosome[:10], WATER_MIN, WATER_MAX)
    fertilizer = decode_gene(chromosome[10:], FERT_MIN, FERT_MAX)

    return [water, fertilizer]


def gene_expression_algorithm():
    population = [
        encode_gene(random.uniform(0, 100), 0, 100)
        + encode_gene(random.uniform(0, 10), 0, 10)
        for _ in range(POP)
    ]

    for _ in range(ITERATIONS):
        population.sort(
            key=lambda x: cost(decode_chromosome(x))
        )

        new_population = population[:2]

        while len(new_population) < POP:
            p1 = random.choice(population[:15])
            p2 = random.choice(population[:15])

            point = random.randint(1, 19)

            child = p1[:point] + p2[point:]

            # Gene mutation
            for i in range(len(child)):
                if random.random() < 0.02:
                    child[i] = 1 - child[i]

            new_population.append(child)

        population = new_population

    return decode_chromosome(
        min(population, key=lambda x: cost(decode_chromosome(x)))
    )


# ---------------------------------
# RUN ALL SEVEN ALGORITHMS
# ---------------------------------

algorithms = [
    ("Genetic Algorithm", genetic_algorithm),
    ("Particle Swarm Optimization", pso),
    ("Ant Colony Optimization", aco),
    ("Cuckoo Search", cuckoo_search),
    ("Grey Wolf Optimizer", gwo),
    ("Parallel Cellular Algorithm", pca),
    ("Gene Expression Algorithm", gene_expression_algorithm)
]

print("AGRICULTURE MONITORING AND OPTIMIZATION")
print("---------------------------------------")

results = []

for name, algorithm in algorithms:
    solution = algorithm()
    results.append((name, solution))
    show_result(name, solution)

best_name, best_solution = min(
    results, key=lambda item: cost(item[1])
)

print("\n---------------------------------------")
print("BEST ALGORITHM:", best_name)
print("BEST WATER:", round(best_solution[0], 2), "litres")
print("BEST FERTILIZER:", round(best_solution[1], 2), "kg")
print("LOWEST COST:", round(cost(best_solution), 4))
