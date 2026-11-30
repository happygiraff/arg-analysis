import numpy as np

#get tip stips and snps by tree from felsenstein_codes

def sankoff_general(tree, tip_states, bases=(0, 1), cost_matrix=None, root_state=None):
    """
    Returns
    -------
    total_cost : float
    states : dict, node ID -> state (one best reconstruction)
    num_mutations : int
    num_optimal : int, how many reconstructions share the minimum cost
    """
    num_states = len(bases)
    base_index = {b: i for i, b in enumerate(bases)}
    if cost_matrix is None:
        cost_matrix = 1.0 - np.eye(num_states)
    C = np.asarray(cost_matrix, dtype=float)

    cost = {}
    choice = {}
    count = {}   # count[u][i] = number of best reconstructions below u, given u is in state i

    for u in tree.nodes(order="postorder"):
        if tree.is_leaf(u):
            cost[u] = np.full(num_states, np.inf)
            cost[u][base_index[tip_states[u]]] = 0.0
            count[u] = (cost[u] == 0).astype(float)    # 1 for the observed state
            continue

        cost[u] = np.zeros(num_states)
        count[u] = np.ones(num_states)
        for child in tree.children(u):
            scores = C + cost[child]
            best = scores.min(axis=1)
            choice[child] = scores.argmin(axis=1)
            cost[u] += best
            # add up the counts of every child state that ties for the minimum
            ties = scores == best[:, None]
            count[u] *= (ties * count[child]).sum(axis=1)

    root = tree.root
    if root_state is None:
        root_index = int(cost[root].argmin())
        num_optimal = int(count[root][cost[root] == cost[root].min()].sum())
    else:
        root_index = base_index[root_state]
        num_optimal = int(count[root][root_index])
    total_cost = cost[root][root_index]

    states = {root: bases[root_index]}
    num_mutations = 0
    for u in tree.nodes(order="preorder"):
        if u != root:
            parent_index = base_index[states[tree.parent(u)]]
            states[u] = bases[choice[u][parent_index]]
            if states[u] != states[tree.parent(u)]:
                num_mutations += 1

    return total_cost, states, num_mutations, num_optimal



def unit_cost(bases=(0, 1)):
    """Every change costs 1. Plain (Fitch) parsimony."""
    k = len(bases)
    return 1.0 - np.eye(k)


def ts_tv_cost(bases=("A", "C", "G", "T"), transition_cost=1.0, transversion_cost=2.0):
    """DNA: transitions (A<->G, C<->T) are more common, so cheaper than transversions."""
    purines = {"A", "G"}
    k = len(bases)
    C = np.zeros((k, k))
    for i, a in enumerate(bases):
        for j, b in enumerate(bases):
            if a != b:
                same_class = (a in purines) == (b in purines)
                C[i, j] = transition_cost if same_class else transversion_cost
    return C


def asymmetric_cost(bases=(0, 1), gain_cost=2.0, loss_cost=1.0):
    """Binary: gaining the derived state (0 -> 1) costs more than losing it (1 -> 0)."""
    i0, i1 = 0, 1
    C = np.zeros((2, 2))
    C[i0, i1] = gain_cost
    C[i1, i0] = loss_cost
    return C