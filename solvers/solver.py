from util import compare_guess, vprint


class Solver:
    def __init__(self, name, key, quiet=False):
        self.filter = None
        self.key = key
        self.name = name
        self.solver = None
        self.result = {}
        self.data = []
        self.data_filtered = []
        self.is_done = False
        self.quiet = quiet

    def add_relations(self, data):
        vprint(self.quiet, f"Adding {len(data)} relations for {self.name} solver")
        self.data += data

    def construct(self, solver):
        vprint(self.quiet, f"Constructing {self.name} solver")
        self.solver = solver

    def solve(self):
        assert self.solver is not None, "Construct solvers first"
        vprint(self.quiet, f"Solving with {self.name}")
        solver = self.solver
        guess = solver(self.key)
        distance, correct = compare_guess(self.key, guess)
        vprint(self.quiet, f"Done. Correct: {correct}; distance: {distance}")
        num_rel = len(self.data)
        if num_rel in self.result:
            vprint(
                False,
                f"Warning: Overwritting old result {num_rel}{self.result[num_rel]}",
            )
        self.result |= {num_rel: (correct, distance)}
        if distance == 0:
            self.is_done = True
        vprint(self.quiet, "Done.")
        return correct, distance, guess

    def is_fully_recovered(self):
        return self.is_done

    def get_name(self):
        return self.name
