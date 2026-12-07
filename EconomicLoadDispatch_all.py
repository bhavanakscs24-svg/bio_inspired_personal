
import random
import math

random.seed(42)

# ==========================================
# ECONOMIC LOAD DISPATCH - COMMON DATA
# ==========================================

DEMAND = 250

P_MIN = [50, 50, 50]
P_MAX = [200, 150, 100]

# Cost coefficients: a, b, c
A = [0.004, 0.006, 0.009]
B = [5.3, 5.5, 5.8]
C = [500, 400, 200]

POP = 30
ITERATIONS = 100


# ==========================================
# COMMON FUNCTIONS
# ==========================================

def repair(power):
    """Make generator outputs satisfy limits and demand."""

    low = -1000
    high = 1000

    # Find a shift that makes the total generation equal demand
    for _ in range(80):
        mid = (low + high) / 2

        adjusted = [
            max(P_MIN[i], min(P_MAX[i], power[i] - mid))
            for i in range(3)
        ]

        if sum(adjusted) > DEMAND:
            low = mid
        else:
            high = mid

    return [
        max(P_MIN[i], min(P_MAX[i], power[i] - high))
        for i in range(3)
    ]


def random_solution():
    power = [
        random.uniform(P_MIN[i], P_MAX[i])
        for i in range(3)
    ]
    return repair(power)


def cost(power):
    total = 0

    for i in range(3):
        total += (
            A[i] * power[i] ** 2
            + B[i] * power[i]
            + C[i]
        )

    return total


def show_result(name, power):
    print("\n", name)
    for i in range(3):
        print(
            f"Generator {i+1}: {power[i]:.2f} MW"
        )

    print("Total generation:", round(sum(power), 2), "MW")
    print("Total generation cost:", round(cost(power), 2), "$/hour")


# ==========================================
# 1. GENETIC ALGORITHM (GA)
# ==========================================

def ga():
    population = [random_solution() for _ in range(POP)]

    for _ in range(ITERATIONS):
        population.sort(key=cost)

        new_population = [x[:] for x in population[:2]]

        while len(new_population) < POP:
            p1 = random.choice(population[:15])
            p2 = random.choice(population[:15])

            child = [
                (p1[i] + p2[i]) / 2
                for i in range(3)
            ]

            if random.random() < 0.2:
                j = random.randrange(3)
                child[j] += random.uniform(-20, 20)

            new_population.append(repair(child))

        population = new_population

    return min(population, key=cost)


# ==========================================
# 2. PARTICLE SWARM OPTIMIZATION (PSO)
# ==========================================

def pso():
    particles = [random_solution() for _ in range(POP)]
    velocity = [[0.0] * 3 for _ in range(POP)]

    pbest = [p[:] for p in particles]
    gbest = min(pbest, key=cost)[:]

    w = 0.7
    c1 = 1.5
    c2 = 1.5

    for _ in range(ITERATIONS):
        for i in range(POP):
            for j in range(3):
                r1 = random.random()
                r2 = random.random()

                velocity[i][j] = (
                    w * velocity[i][j]
                    + c1 * r1 * (pbest[i][j] - particles[i][j])
                    + c2 * r2 * (gbest[j] - particles[i][j])
                )

                particles[i][j] += velocity[i][j]

            particles[i] = repair(particles[i])

            if cost(particles[i]) < cost(pbest[i]):
                pbest[i] = particles[i][:]

        gbest = min(pbest, key=cost)[:]

    return gbest


# ==========================================
# 3. ANT COLONY OPTIMIZATION (ACO)
# ==========================================

def aco():
    # Discrete feasible generator combinations
    candidates = []

    for p1 in range(50, 201, 5):
        for p2 in range(50, 151, 5):
            p3 = DEMAND - p1 - p2

            if 50 <= p3 <= 100:
                candidates.append([p1, p2, p3])

    pheromone = [1.0] * len(candidates)

    evaporation = 0.3
    alpha = 1.0
    beta = 2.0

    best = min(candidates, key=cost)

    for _ in range(ITERATIONS):
        ant_solutions = []

        minimum_cost = min(cost(x) for x in candidates)

        probabilities = []

        for i, candidate in enumerate(candidates):
            heuristic = 1 / (1 + cost(candidate) - minimum_cost)

            probabilities.append(
                (pheromone[i] ** alpha) * (heuristic ** beta)
            )

        for _ in range(POP):
            index = random.choices(
                range(len(candidates)),
                weights=probabilities,
                k=1
            )[0]

            ant_solutions.append(candidates[index])

        current = min(ant_solutions, key=cost)

        if cost(current) < cost(best):
            best = current[:]

        # Pheromone evaporation
        pheromone = [
            p * (1 - evaporation)
            for p in pheromone
        ]

        # Deposit pheromone on the best combination
        index = candidates.index(best)
        pheromone[index] += 10 / (1 + cost(best))

    return best


# ==========================================
# 4. CUCKOO SEARCH (CS)
# ==========================================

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

    best = min(nests, key=cost)[:]

    for _ in range(ITERATIONS):
        for i in range(POP):
            new = [
                nests[i][j] + 10 * levy_flight()
                for j in range(3)
            ]

            new = repair(new)

            if cost(new) < cost(nests[i]):
                nests[i] = new

        for i in range(POP):
            if random.random() < pa:
                nests[i] = random_solution()

        current = min(nests, key=cost)

        if cost(current) < cost(best):
            best = current[:]

        worst = max(range(POP), key=lambda i: cost(nests[i]))

        if cost(best) < cost(nests[worst]):
            nests[worst] = best[:]

    return best


# ==========================================
# 5. GREY WOLF OPTIMIZER (GWO)
# ==========================================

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

            for j in range(3):
                positions = []

                for leader in [alpha, beta, delta]:
                    r1 = random.random()
                    r2 = random.random()

                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2

                    D = abs(C1 * leader[j] - wolf[j])

                    positions.append(
                        leader[j] - A1 * D
                    )

                new_position.append(sum(positions) / 3)

            new_wolves.append(repair(new_position))

        wolves = new_wolves

    return min(wolves, key=cost)


# ==========================================
# 6. PARALLEL CELLULAR ALGORITHM (PCA)
# ==========================================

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
                    grid[(r+1) % rows][c],
                    grid[(r-1) % rows][c],
                    grid[r][(c+1) % cols],
                    grid[r][(c-1) % cols]
                ]

                best_neighbor = min(neighbors, key=cost)

                current = grid[r][c]

                new = [
                    current[j] + random.random() *
                    (best_neighbor[j] - current[j])
                    for j in range(3)
                ]

                if random.random() < 0.2:
                    j = random.randrange(3)
                    new[j] += random.uniform(-10, 10)

                new = repair(new)

                if cost(new) < cost(current):
                    new_grid[r][c] = new
                else:
                    new_grid[r][c] = current[:]

        grid = new_grid

    return min(
        [x for row in grid for x in row],
        key=cost
    )


# ==========================================
# 7. GENE EXPRESSION ALGORITHM (GEA)
# Simplified binary gene encoding
# ==========================================

def encode(value, low, high, bits=10):
    maximum = 2 ** bits - 1

    number = round(
        (value - low) / (high - low) * maximum
    )

    return list(map(int, format(number, f"0{bits}b")))


def decode(bits, low, high):
    number = int("".join(map(str, bits)), 2)
    maximum = 2 ** len(bits) - 1

    return low + (high - low) * number / maximum


def decode_chromosome(chromosome):
    power = []

    for i in range(3):
        gene = chromosome[i * 10:(i + 1) * 10]

        power.append(
            decode(gene, P_MIN[i], P_MAX[i])
        )

    return repair(power)


def gea():
    population = []

    for _ in range(POP):
        solution = random_solution()

        chromosome = []

        for i in range(3):
            chromosome += encode(
                solution[i], P_MIN[i], P_MAX[i]
            )

        population.append(chromosome)

    for _ in range(ITERATIONS):
        population.sort(
            key=lambda x: cost(decode_chromosome(x))
        )

        new_population = [x[:] for x in population[:2]]

        while len(new_population) < POP:
            p1 = random.choice(population[:15])
            p2 = random.choice(population[:15])

            point = random.randint(1, 29)

            child = p1[:point] + p2[point:]

            # Mutation
            for i in range(30):
                if random.random() < 0.02:
                    child[i] = 1 - child[i]

            new_population.append(child)

        population = new_population

    best = min(
        population,
        key=lambda x: cost(decode_chromosome(x))
    )

    return decode_chromosome(best)


# ==========================================
# RUN ALL SEVEN ALGORITHMS
# ==========================================

algorithms = [
    ("Genetic Algorithm", ga),
    ("Particle Swarm Optimization", pso),
    ("Ant Colony Optimization", aco),
    ("Cuckoo Search", cuckoo_search),
    ("Grey Wolf Optimizer", gwo),
    ("Parallel Cellular Algorithm", pca),
    ("Gene Expression Algorithm", gea)
]

results = []

print("ECONOMIC LOAD DISPATCH")
print("======================")
print("Total electricity demand:", DEMAND, "MW")

for name, algorithm in algorithms:
    solution = algorithm()

    results.append((name, solution))

    show_result(name, solution)

best_name, best_solution = min(
    results, key=lambda item: cost(item[1])
)

print("\n======================")
print("BEST ALGORITHM:", best_name)
show_result("BEST DISPATCH", best_solution)
