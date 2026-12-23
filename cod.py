import random
from functools import lru_cache
from tqdm import tqdm

GENE_NAMES = [
    "correct_la_baza_goal",
    "blocaje_pe_target",
    "blocaje_pe_goal",
    "turnuri_aux_goale",
    "suma_decalaje_stive",
    "perechi_consecutive_aux",
    "mutare_pe_turn_gol",
    "asezare_exact_pe_d+1",
    "asezare_pe_turnul_target",
    "greutate_gresita_pe_goal",
    "marime_disc_mutat",
]


def main():
    # --- Parametri ---
    towers = 3
    disks = 3
    max_moves = 150         # Buget maxim de mutari pe simulare (optimul pt 5t/9d e 27)
    population_size = 60
    generations = 60
    crossover_rate = 0.7
    mutation_rate = 0.25
    elitism_count = 4
    tournament_size = 4
    stagnation_limit = 15   # Daca nu progreseaza N generatii, injecteaza diversitate
    seed = None             # Pune un intreg (ex. 42) pentru rezultate reproductibile
    # -----------------

    assert disks >= 1, "Trebuie cel putin 1 disc"
    assert towers >= 3 or (towers == 2 and disks == 1), (
        "Pentru >= 2 discuri ai nevoie de cel putin 3 turnuri"
    )

    if seed is not None:
        random.seed(seed)

    opt_moves = frame_stewart_opt(disks, towers)
    opt_label = "optim exact" if towers <= 4 else "optim Frame-Stewart"

    best_genome, best_fitness, best_moves, solved = run_ga(
        population_size=population_size,
        generations=generations,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        elitism_count=elitism_count,
        tournament_size=tournament_size,
        stagnation_limit=stagnation_limit,
        towers=towers,
        disks=disks,
        max_moves=max_moves,
        target_opt=opt_moves,
    )

    valid = verify_solution(towers, disks, best_moves) if solved else False

    visualize_solution(towers, disks, best_moves)

    print("\n================ REZULTAT ================")
    print(f"Configuratie: {towers} turnuri, {disks} discuri")
    print(f"Rezolvat:     {'DA' if solved else 'NU'} (verificat: {'OK' if valid else 'NU'})")
    print(f"Fitness:      {best_fitness:.2f}")
    print(f"Nr mutari:    {len(best_moves)} ({opt_label}: {opt_moves})")
    print(f"\nGenom evoluat ({len(best_genome)} ponderi):")
    for name, val in zip(GENE_NAMES, best_genome):
        print(f"  {name:<26}: {val:+7.3f}")
    print("==========================================")


@lru_cache(None)
def frame_stewart_opt(disks, towers):
    """Numarul minim de mutari (exact pentru k<=4, Frame-Stewart pentru k>=5)."""
    if disks == 0:
        return 0
    if disks == 1:
        return 1
    if towers <= 3:
        return 2**disks - 1
    return min(
        2 * frame_stewart_opt(t, towers) + frame_stewart_opt(disks - t, towers - 1)
        for t in range(1, disks)
    )


def extract_features(state, towers, disks, goal, moved_disk, dst):
    """Calculeaza trasaturile starii rezultate dupa mutarea discului `moved_disk` pe `dst`."""
    g = state[goal]
    correct = 0
    for i, d in enumerate(g):
        if d == disks - i:
            correct += 1
        else:
            break

    if correct == disks:
        return None  # Solutie completa

    target = disks - correct
    target_tower = -1
    blockers_on_target = 0
    empty_aux = 0
    gap_sum = 0
    consecutive_pairs = 0

    for ti in range(towers):
        t = state[ti]
        lt = len(t)
        if ti != goal and lt == 0:
            empty_aux += 1
        if lt > 0:
            prev = t[0]
            if prev == target:
                target_tower = ti
                blockers_on_target = lt - 1
            for idx in range(1, lt):
                cur = t[idx]
                if cur == target:
                    target_tower = ti
                    blockers_on_target = lt - 1 - idx
                diff = prev - cur
                gap_sum += diff - 1
                if ti != goal and diff == 1:
                    consecutive_pairs += 1
                prev = cur

    td = state[dst]
    ltd = len(td)
    blockers_on_goal = len(g) - correct
    wrong_goal_weight = sum(g[correct:]) if blockers_on_goal else 0
    moved_onto_empty = 1.0 if ltd == 1 else 0.0
    exact_stack = 1.0 if (ltd >= 2 and td[-2] == moved_disk + 1) else 0.0
    on_target_tower = 1.0 if dst == target_tower else 0.0

    return (
        correct,
        blockers_on_target,
        blockers_on_goal,
        empty_aux,
        gap_sum,
        consecutive_pairs,
        moved_onto_empty,
        exact_stack,
        on_target_tower,
        wrong_goal_weight,
        moved_disk,
    )


def simulate(weights, towers, disks, max_moves):
    """Ruleaza jocul alegand la fiecare pas mutarea legala cu scorul maxim dat de genom."""
    w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10 = weights
    state = [list(range(disks, 0, -1))] + [[] for _ in range(towers - 1)]
    goal = towers - 1
    visited = {tuple(tuple(t) for t in state)}
    last_disk = None
    moves = []

    for _ in range(max_moves):
        if len(state[goal]) == disks:
            return True, moves, state

        best_score = -1e18
        best_move = None
        best_key = None
        best_disk = None

        fb_score = -1e18
        fb_move = None
        fb_key = None
        fb_disk = None

        for src in range(towers):
            ts = state[src]
            if not ts:
                continue
            d = ts[-1]
            is_last = (d == last_disk)
            for dst in range(towers):
                if src == dst:
                    continue
                td = state[dst]
                if not td or td[-1] > d:
                    ts.pop()
                    td.append(d)
                    key = tuple(tuple(t) for t in state)
                    if key not in visited:
                        feats = extract_features(state, towers, disks, goal, d, dst)
                        if feats is None:
                            moves.append((src, dst))
                            return True, moves, state
                        score = (
                            w0 * feats[0] + w1 * feats[1] + w2 * feats[2]
                            + w3 * feats[3] + w4 * feats[4] + w5 * feats[5]
                            + w6 * feats[6] + w7 * feats[7] + w8 * feats[8]
                            + w9 * feats[9] + w10 * feats[10]
                        )
                        if not is_last:
                            if score > best_score:
                                best_score = score
                                best_move = (src, dst)
                                best_key = key
                                best_disk = d
                        else:
                            if score > fb_score:
                                fb_score = score
                                fb_move = (src, dst)
                                fb_key = key
                                fb_disk = d
                    td.pop()
                    ts.append(d)

        if best_move is not None:
            move, key, d = best_move, best_key, best_disk
        elif fb_move is not None:
            move, key, d = fb_move, fb_key, fb_disk
        else:
            break  # Nicio mutare noua nevizitata

        src, dst = move
        state[src].pop()
        state[dst].append(d)
        visited.add(key)
        moves.append(move)
        last_disk = d

    return len(state[goal]) == disks, moves, state


def evaluate_genome(weights, towers, disks, max_moves):
    """Returneaza (fitness, lista_mutari, rezolvat)."""
    solved, moves, final_state = simulate(weights, towers, disks, max_moves)
    if solved:
        # Prioritate absoluta: rezolvare + cat mai putine mutari
        return 100000.0 + (max_moves - len(moves)) * 100.0, moves, True

    g = final_state[towers - 1]
    correct = 0
    for i, d in enumerate(g):
        if d == disks - i:
            correct += 1
        else:
            break

    target = disks - correct
    blockers = 0
    for t in final_state:
        if target in t:
            blockers = len(t) - 1 - t.index(target)
            break

    blockers_goal = len(g) - correct
    fitness = correct * 1000.0 - blockers * 30.0 - blockers_goal * 40.0 - len(moves) * 0.1
    return fitness, moves, False


def create_individual():
    return [random.uniform(-10.0, 10.0) for _ in range(len(GENE_NAMES))]


def tournament_select(population, fitnesses, k):
    candidates = random.sample(range(len(population)), min(k, len(population)))
    best_idx = max(candidates, key=lambda i: fitnesses[i])
    return population[best_idx]


def make_child(parent_a, parent_b, crossover_rate, mutation_rate, sigma):
    """BLX-alpha crossover + mutatie gaussiana."""
    child = []
    for a, b in zip(parent_a, parent_b):
        if random.random() < crossover_rate:
            alpha = random.uniform(-0.2, 1.2)
            val = a + alpha * (b - a)
        else:
            val = a if random.random() < 0.5 else b
        if random.random() < mutation_rate:
            val += random.gauss(0.0, sigma)
        child.append(max(-20.0, min(20.0, val)))
    return child


def run_ga(population_size, generations, crossover_rate, mutation_rate,
           elitism_count, tournament_size, stagnation_limit,
           towers, disks, max_moves, target_opt):
    elitism_count = min(elitism_count, population_size)
    population = [create_individual() for _ in range(population_size)]
    eval_cache = {}

    best_genome = None
    best_fitness = float('-inf')
    best_moves = []
    best_solved = False
    stagnation = 0

    pbar = tqdm(total=generations, desc="Evolutie")
    for _ in range(generations):
        results = []
        for ind in population:
            key = tuple(ind)
            if key not in eval_cache:
                eval_cache[key] = evaluate_genome(ind, towers, disks, max_moves)
            results.append(eval_cache[key])

        fitnesses = [r[0] for r in results]
        ranked = sorted(range(population_size), key=lambda i: fitnesses[i], reverse=True)
        top_idx = ranked[0]

        if fitnesses[top_idx] > best_fitness:
            best_fitness = fitnesses[top_idx]
            best_genome = population[top_idx][:]
            best_moves = results[top_idx][1]
            best_solved = results[top_idx][2]
            stagnation = 0
        else:
            stagnation += 1

        pbar.set_postfix(
            solved=best_solved,
            mutari=len(best_moves),
            opt=target_opt,
            stag=stagnation,
        )
        pbar.update(1)

        # Oprire rapida daca a atins optimul
        if best_solved and len(best_moves) <= target_opt:
            break

        # Elitism real
        new_population = [population[i][:] for i in ranked[:elitism_count]]

        if stagnation >= stagnation_limit:
            # Pastreaza elita, perturba puternic jumatate si restul indivizi noi
            while len(new_population) < population_size // 2:
                base = population[ranked[random.randint(0, elitism_count - 1)]]
                new_population.append(
                    [max(-20.0, min(20.0, x + random.gauss(0.0, 3.0))) for x in base]
                )
            while len(new_population) < population_size:
                new_population.append(create_individual())
            stagnation = 0
        else:
            # Mutație mai fină după ce a găsit deja o soluție completă
            sigma = 1.5 if best_solved else 2.5
            while len(new_population) < population_size:
                p1 = tournament_select(population, fitnesses, tournament_size)
                p2 = tournament_select(population, fitnesses, tournament_size)
                new_population.append(
                    make_child(p1, p2, crossover_rate, mutation_rate, sigma)
                )

        population = new_population

    pbar.close()
    return best_genome, best_fitness, best_moves, best_solved


def verify_solution(towers, disks, moves):
    """Verifica independent legalitatea fiecarei mutari si starea finala."""
    state = [list(range(disks, 0, -1))] + [[] for _ in range(towers - 1)]
    for src, dst in moves:
        if not (0 <= src < towers and 0 <= dst < towers and src != dst):
            return False
        if not state[src]:
            return False
        d = state[src].pop()
        if state[dst] and state[dst][-1] <= d:
            return False
        state[dst].append(d)
    return state[towers - 1] == list(range(disks, 0, -1))


def visualize_solution(towers, disks, moves):
    state = [list(range(disks, 0, -1))] + [[] for _ in range(towers - 1)]
    cell_w = max(3, len(str(disks)) + 2)

    def print_state(step_label):
        print(f"\n--- {step_label} ---")
        for level in range(disks - 1, -1, -1):
            row = []
            for t in range(towers):
                val = str(state[t][level]) if level < len(state[t]) else "|"
                row.append(val.center(cell_w))
            print(" ".join(row))
        print(" ".join(f"[{t}]".center(cell_w) for t in range(towers)))

    print_state("Start")
    for i, (src, dst) in enumerate(moves, start=1):
        disk = state[src].pop()
        state[dst].append(disk)
        print_state(f"Pas {i}: {src} -> {dst} (discul {disk})")


if __name__ == '__main__':
    main()