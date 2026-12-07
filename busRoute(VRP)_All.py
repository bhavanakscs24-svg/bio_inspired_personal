
import random
import math

random.seed(42)

# --------------------------------
# 1. PROBLEM INPUT
# --------------------------------

DEPOT = 0
NUM_BUSES = 3
BUS_CAPACITY = 25

# Coordinates: depot first, followed by 8 bus stops
locations = [
    (0, 0),    # Depot
    (2, 3),    # Stop 1
    (5, 4),    # Stop 2
    (1, 7),    # Stop 3
    (6, 8),    # Stop 4
    (8, 2),    # Stop 5
    (4, 1),    # Stop 6
    (9, 6),    # Stop 7
    (3, 9)     # Stop 8
]

# Passenger demand at each stop (index 0 is depot)
demand = [0, 8, 6, 10, 5, 7, 9, 4, 6]

N = len(locations) - 1
PENALTY = 1000

# --------------------------------
# 2. DISTANCE MATRIX
# --------------------------------

dist = [[0] * (N + 1) for _ in range(N + 1)]

for i in range(N + 1):
    for j in range(N + 1):
        x1, y1 = locations[i]
        x2, y2 = locations[j]
        dist[i][j] = math.sqrt(
            (x1 - x2) ** 2 + (y1 - y2) ** 2
        )


# --------------------------------
# 3. DECODE A BUS ROUTE
# --------------------------------

def decode(solution):
    routes = []
    current_route = []
    current_load = 0

    for stop in solution:
        if current_load + demand[stop] > BUS_CAPACITY:
            routes.append(current_route)
            current_route = []
            current_load = 0

        current_route.append(stop)
        current_load += demand[stop]

    if current_route:
        routes.append(current_route)

    return routes


# --------------------------------
# 4. FITNESS FUNCTION
# --------------------------------

def fitness(solution):
    routes = decode(solution)
    total_distance = 0

    for route in routes:
        previous = DEPOT

        for stop in route:
            total_distance += dist[previous][stop]
            previous = stop

        # Bus returns to depot
        total_distance += dist[previous][DEPOT]

    # Penalize solutions requiring too many buses
    if len(routes) > NUM_BUSES:
        total_distance += PENALTY * (
            len(routes) - NUM_BUSES
        )

    return total_distance


# --------------------------------
# 5. COMMON HELPER FUNCTIONS
# --------------------------------

def random_solution():
    solution = list(range(1, N + 1))
    random.shuffle(solution)
    return solution


def mutate(solution):
    child = solution[:]
    i, j = random.sample(range(N), 2)
    child[i], child[j] = child[j], child[i]
    return child


def reverse_mutation(solution):
    child = solution[:]
    i, j = sorted(random.sample(range(N), 2))
    child[i:j + 1] = reversed(child[i:j + 1])
    return child


def order_crossover(p1, p2):
    i, j = sorted(random.sample(range(N), 2))

    child = [-1] * N
    child[i:j + 1] = p1[i:j + 1]

    remaining = [x for x in p2 if x not in child]

    k = 0
    for pos in range(N):
        if child[pos] == -1:
            child[pos] = remaining[k]
            k += 1

    return child


def move_towards(solution, target, probability):
    child = solution[:]

    for i in range(N):
        if random.random() < probability and child[i] != target[i]:
            j = child.index(target[i])
            child[i], child[j] = child[j], child[i]

    return child


# --------------------------------
# 6. GENETIC ALGORITHM (GA)
# --------------------------------

def GA(iterations=150, population_size=40):
    population = [
        random_solution() for _ in range(population_size)
    ]

    for _ in range(iterations):
        population.sort(key=fitness)
        new_population = population[:2]

        while len(new_population) < population_size:
            p1, p2 = random.sample(population[:20], 2)

            child = order_crossover(p1, p2)

            if random.random() < 0.3:
                child = reverse_mutation(child)

            new_population.append(child)

        population = new_population

    return min(population, key=fitness)


# --------------------------------
# 7. PARTICLE SWARM OPTIMIZATION
# --------------------------------

def PSO(iterations=150, population_size=35):
    particles = [
        random_solution() for _ in range(population_size)
    ]

    pbest = [p[:] for p in particles]
    pbest_score = [fitness(p) for p in particles]

    gbest = pbest[pbest_score.index(min(pbest_score))][:]
    gbest_score = min(pbest_score)

    for _ in range(iterations):
        for i in range(population_size):

            child = move_towards(
                particles[i], pbest[i], 0.5
            )

            child = move_towards(child, gbest, 0.5)

            if random.random() < 0.2:
                child = mutate(child)

            particles[i] = child
            score = fitness(child)

            if score < pbest_score[i]:
                pbest[i] = child[:]
                pbest_score[i] = score

            if score < gbest_score:
                gbest = child[:]
                gbest_score = score

    return gbest


# --------------------------------
# 8. ANT COLONY OPTIMIZATION
# --------------------------------

def ACO(iterations=150, ants=30):
    pheromone = [
        [1.0] * (N + 1) for _ in range(N + 1)
    ]

    evaporation = 0.5
    alpha = 1
    beta = 3

    best = random_solution()

    for _ in range(iterations):
        solutions = []

        for _ in range(ants):
            unvisited = list(range(1, N + 1))
            solution = []
            current = DEPOT

            while unvisited:
                weights = []

                for stop in unvisited:
                    tau = pheromone[current][stop] ** alpha
                    eta = (1 / (dist[current][stop] + 0.01)) ** beta
                    weights.append(tau * eta)

                total = sum(weights)
                probabilities = [w / total for w in weights]

                chosen = random.choices(
                    unvisited, weights=probabilities, k=1
                )[0]

                solution.append(chosen)
                unvisited.remove(chosen)
                current = chosen

            solutions.append(solution)

        for i in range(N + 1):
            for j in range(N + 1):
                pheromone[i][j] *= (1 - evaporation)

        for solution in solutions:
            score = fitness(solution)

            if score < fitness(best):
                best = solution[:]

            reward = 1 / (score + 0.01)

            route_edges = []
            routes = decode(solution)

            for route in routes:
                path = [DEPOT] + route + [DEPOT]

                for k in range(len(path) - 1):
                    route_edges.append(
                        (path[k], path[k + 1])
                    )

            for i, j in route_edges:
                pheromone[i][j] += reward
                pheromone[j][i] += reward

    return best


# --------------------------------
# 9. CUCKOO SEARCH
# --------------------------------

def CS(iterations=150, population_size=35):
    nests = [
        random_solution() for _ in range(population_size)
    ]

    best = min(nests, key=fitness)

    for _ in range(iterations):
        for i in range(population_size):

            # Approximate Levy-flight movement
            child = nests[i][:]

            for _ in range(random.randint(1, 3)):
                child = reverse_mutation(child)

            if fitness(child) < fitness(nests[i]):
                nests[i] = child

            if fitness(child) < fitness(best):
                best = child[:]

        # Abandon some poor nests
        nests.sort(key=fitness)

        for i in range(population_size // 4, population_size):
            nests[i] = random_solution()

    return min(nests + [best], key=fitness)


# --------------------------------
# 10. GREY WOLF OPTIMIZER (GWO)
# --------------------------------

def GWO(iterations=150, population_size=35):
    wolves = [
        random_solution() for _ in range(population_size)
    ]

    for iteration in range(iterations):
        wolves.sort(key=fitness)

        alpha = wolves[0][:]
        beta = wolves[1][:]
        delta = wolves[2][:]

        a = 2 - 2 * iteration / iterations

        new_wolves = []

        for wolf in wolves:
            x = move_towards(
                wolf, alpha, random.random() * a
            )
            x = move_towards(
                x, beta, random.random() * a
            )
            x = move_towards(
                x, delta, random.random() * a
            )

            if random.random() < 0.2:
                x = mutate(x)

            new_wolves.append(x)

        wolves = new_wolves

    return min(wolves, key=fitness)


# --------------------------------
# 11. PARALLEL CELLULAR ALGORITHM
# --------------------------------

def PCA(iterations=150, rows=5, cols=6):
    population = [
        [random_solution() for _ in range(cols)]
        for _ in range(rows)
    ]

    for _ in range(iterations):
        new_population = [
            [None] * cols for _ in range(rows)
        ]

        for r in range(rows):
            for c in range(cols):

                neighbors = [
                    population[r][c],
                    population[(r - 1) % rows][c],
                    population[(r + 1) % rows][c],
                    population[r][(c - 1) % cols],
                    population[r][(c + 1) % cols]
                ]

                local_best = min(neighbors, key=fitness)

                child = move_towards(
                    population[r][c],
                    local_best,
                    0.6
                )

                if random.random() < 0.25:
                    child = mutate(child)

                new_population[r][c] = child

        population = new_population

    return min(
        [p for row in population for p in row],
        key=fitness
    )


# --------------------------------
# 12. GENE EXPRESSION-INSPIRED
#     EVOLUTIONARY ALGORITHM (GEA)
# --------------------------------

def GEA(iterations=150, population_size=40):
    population = [
        random_solution() for _ in range(population_size)
    ]

    for _ in range(iterations):
        population.sort(key=fitness)

        new_population = population[:3]

        while len(new_population) < population_size:
            p1, p2 = random.sample(population[:20], 2)

            # Stop sequence acts as the encoded chromosome
            child = order_crossover(p1, p2)

            if random.random() < 0.35:
                child = mutate(child)

            new_population.append(child)

        population = new_population

    return min(population, key=fitness)


# --------------------------------
# 13. DISPLAY RESULTS
# --------------------------------

algorithms = {
    "Genetic Algorithm": GA,
    "Particle Swarm Optimization": PSO,
    "Ant Colony Optimization": ACO,
    "Cuckoo Search": CS,
    "Grey Wolf Optimizer": GWO,
    "Parallel Cellular Algorithm": PCA,
    "Gene Expression Algorithm": GEA
}


def display_result(name, solution):
    routes = decode(solution)

    print("\n", name)
    print("-" * 45)

    total_distance = 0

    for i, route in enumerate(routes):
        path = [DEPOT] + route + [DEPOT]

        distance = sum(
            dist[path[j]][path[j + 1]]
            for j in range(len(path) - 1)
        )

        load = sum(demand[stop] for stop in route)
        total_distance += distance

        print(
            f"Bus {i + 1}: Depot -> "
            + " -> ".join(map(str, route))
            + " -> Depot"
        )

        print(f"Passenger load: {load}/{BUS_CAPACITY}")
        print(f"Distance: {distance:.2f} km\n")

    print(f"Total distance: {total_distance:.2f} km")

    if len(routes) > NUM_BUSES:
        print("Warning: More buses than available are required!")


# --------------------------------
# 14. RUN ALL SEVEN ALGORITHMS
# --------------------------------

for name, algorithm in algorithms.items():
    best_solution = algorithm()
    display_result(name, best_solution)
