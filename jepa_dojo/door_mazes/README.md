<p align="center"><img src="../../assets/door_mazes_tasks.png" alt="One task of each level, from top to bottom: no door, one door, two doors. Left, the first image of the task. Middle, the goal image: the agent at the goal and no doors left. Right, the way the solver takes, by way of the buttons." width="60%"></p>

# Door Mazes

Door Mazes asks a world model to find its way through a maze that it has never seen. Some ways in it are closed by doors, and each door opens only when the agent steps on its button, somewhere else in the maze. The model learns from aimless play in 40 other mazes, where the agent walks into a button about once in a thousand steps.

- Every task has a maze of its own, 8 × 8 cells, with one way between any two cells. None of them is in the play.
- There are three levels, with no door, one door and two doors. On all three, a driver that knows the maze takes exactly 60 steps to the goal, the ways to the buttons included. So the levels differ in nothing but the doors.
- The policy sees only images. The goal is given as an image of the maze on arrival: the agent at the goal, and no doors left.

## What it tests

Mazes with new walls for every task test whether a model has learned how the world works, not which routes it was shown. But on such mazes without doors, a small world model trained on play already solves nearly everything with a good search: 97% of the tasks of this benchmark's first version, from images. Doors add what a model can't get from the cells around the agent: a cause and an effect at least 3 cells apart, seen a few hundred times in the whole play.

- **Remembering the play doesn't help.** Copying recorded pieces of play, moved, turned and mirrored to where the agent is, solves at most 8% of any level, even when told which button comes next. The pieces aren't the problem: with a planner that says where to go next, the same copying solves 99.8 to 100%. What is missing is the plan.
- **Looking a few cells ahead doesn't help.** A walker that sees the walls up to 2 cells away, remembers all that it has seen and is told which button comes next solves none of the tasks: those that it solves were left out. No hand-written rule solves more than 10% of a level.
- **A model that hasn't learned what a button does fails the door levels, however well it plans.** The level without doors is the control: a model that fails there can't plan, or can't see.

## Rules

| | |
|---|---|
| Maze | 8 × 8 cells with walls between them, a new random maze for every task. Positions are in cells. |
| Doors | None, one or two, by level. A closed door stops the agent like a wall. Its button is a square of the same colour, blue or yellow, in a cell at least 3 cells from the door. As soon as the agent's centre is in that cell, the button and its door are gone for good. Every door has to be opened on the way to the goal, and costs a detour. |
| Images | 64 × 64 RGB, 8 pixels per cell: white floor, black walls, a red agent, doors and buttons in colour. The goal image shows the agent at the goal and no doors left. |
| Action | A move of up to 0.25 cells along each axis, in [-1, 1]² × 0.25. The agent is a disc of radius 0.2 cells that slides along walls. |
| Success | The agent's centre within 0.5 cells of the goal's at the end of a step |
| Time limit | 90 steps. The solver takes exactly 60 on every task. |
| Task sets | `dev` and `test`, 400 tasks per level each, shipped as files in `data/` so every machine grades the same tasks (they were drawn from seeds 1001 and 1002) |
| Score | The share solved on each level, with a 95% Wilson interval, and how every task ended |

Tune on `dev` and report `test`, ideally running `test` once per method. Both sets are public, so keeping `test` clean is up to you.

### How the tasks are chosen

`tasks.py` draws a maze and a goal, puts each door somewhere on the way to the goal, and each button in a random cell far enough from its door. A task starts in a cell from which the solver takes exactly 60 steps, every door is needed, and opening it is a detour. Then it leaves out every task that a short-sighted walker solves in time: one that sees the walls up to 2 cells away, remembers what it has seen, and is told which button comes next, also if it goes against its judgement at the first, second, third or fourth fork of each part of the way. Each maze gives one task at most. Of the tasks that fit a level, 20% are kept with no door, 8% with one door and 5% with two.

### Physics

`maze.py` is plain NumPy in float64 and needs no GPU: grading a policy that does nothing on all 1,200 dev tasks takes about 20 seconds on a laptop's CPU, mostly to draw the images. Two substeps per step keep the agent from ever jumping a wall, and a post on every corner of a cell keeps it from cutting corners. `tests/test_maze.py` checks that the agent only ever crosses sides that are open at the time.

## Writing a policy

```python
# mylab/policy.py
import torch

class Policy:
    def __init__(self, n_envs, device, ckpt=None):
        self.n = n_envs

    def reset(self, goal_images):        # uint8 [B, 64, 64, 3], once at the start
        self.goal = goal_images

    def act(self, images):               # uint8 [B, 64, 64, 3], every step
        return torch.zeros(self.n, 2)    # float [B, 2] in [-1, 1]

def make_policy(n_envs, device, arg=None):
    return Policy(n_envs, device, arg)
```

```bash
python -m jepa_dojo.door_mazes.grade --policy mylab.policy --policy-arg ckpt.pt --split dev
python -m jepa_dojo.door_mazes.grade --policy mylab.policy --policy-arg ckpt.pt --split test \
    --trained-on "play 400k" --planner "CEM, 300 samples, 30 rounds, 25 steps ahead" --out results.jsonl
```

The tasks of all levels run as one batch of 1,200, level after level: rows 0–399 have no door, 400–799 one and 800–1199 two. `--level one` grades one level alone. The policy runs in its own process and gets only images. If that process imports the benchmark's internals (the mazes, the tasks, the rules or the renderer), the result lists them under `"privileged"`.

**Say how your method plans.** The same model can score anywhere from 0 to 97% depending on the planner. On this benchmark's first version, a small map model with LeWM's planner and LeWM's own settings solved 0 of 300 tasks, and 97% with a search over the cells that it imagines. So every result says what the method learned from (`--trained-on`) and how it chooses actions (`--planner`).

The result also has every task's outcome, one character per task, so two methods graded on the same tasks can be compared task by task, with McNemar's test, which tells smaller differences apart than comparing the two shares.

`baselines/search.py` is a complete example: a world model loaded from a checkpoint, with a planner that sees nothing but images.

## Training data

```bash
python -m jepa_dojo.door_mazes.play --out play.pt     # 2,000 episodes × 200 steps, under a second, about 7 MB
```

An agent wanders at random through 40 mazes, 50 episodes in each. Each action is uniform in [-1, 1]² and held for 1 to 8 steps. Every episode has two doors and their buttons in new places, so the walls repeat across episodes and the doors don't. The agent walks into a button in 379 of the 2,000 episodes, 395 times in all, which is about one step in a thousand. The play set has digest `e8a9b761eee2`, and the command tells you whether yours matches. It is plain NumPy in float64, so it should be the same bit for bit on any machine.

The file holds positions, actions, which doors are open, and the mazes. To get frames, render them with the grader's own renderer:

```python
import torch
from jepa_dojo.door_mazes.play import frames      # fine for training; keep it out of the graded policy

arrays = torch.load("play.pt")["arrays"]    # position [E,201,2], action [E,200,2], scene [E,201], open [E,64,4], ...
images = frames(arrays, 0)                   # uint8 [201, 64, 64, 3], the first episode
```

The first 500 episodes are the 100k-step size and still cover all 40 mazes.

## Results

Dev set, 400 tasks per level, 90 steps. The share solved, with a 95% interval.

| Method | Learned from | No door | One door | Two doors |
|---|---|---|---|---|
| Do nothing (`policies.do_nothing`) | nothing | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) |
| Random moves (`policies.random_moves`) | nothing | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) |
| Best hand-written rule, told which button comes next (`reference.py --rule all`)* | nothing | 0.075 (0.053–0.105) | 0.085 (0.061–0.116) | 0.095 (0.070–0.128) |
| Copying pieces of play, moved, turned and mirrored, told which button comes next† | play | 0.010 (0.004–0.025) | 0.028 (0.015–0.049) | 0.080 (0.057–0.111) |
| Shooting with the true physics, 24 steps ahead, told which button comes next† | nothing | 0.010 (0.004–0.025) | 0.040 (0.025–0.064) | 0.035 (0.021–0.058) |
| A: map world model, with a search (`baselines.search`, `A`)† | play | 0.900 (0.867–0.926) | 0.060 (0.041–0.088) | 0.005 (0.001–0.018) |
| A, trained on to draw the frames, with a search (`baselines.search`, `A-draws`)† | play | 0.983 (0.964–0.991) | 0.050 (0.033–0.076) | 0.003 (0.000–0.014) |
| B: the same, plus a predictor that looks across the whole map, with a search (`baselines.search`, `B`)† | play | 0.983 (0.964–0.991) | 0.660 (0.612–0.705) | 0.350 (0.305–0.398) |
| The same search with perfect predictions† | nothing; it knows the physics | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) |
| Solver (`reference.py`) | nothing; it knows the maze | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) |

Test set, the same way. On every level, each world model solved about as many test tasks as dev tasks (Fisher's exact test, p > 0.2 for all nine). Shooting and the search with perfect predictions weren't run on it.

| Method | Learned from | No door | One door | Two doors |
|---|---|---|---|---|
| Do nothing (`policies.do_nothing`) | nothing | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) |
| Random moves (`policies.random_moves`) | nothing | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) | 0.000 (0.000–0.010) |
| Best hand-written rule, told which button comes next (`reference.py --rule all`)* | nothing | 0.080 (0.057–0.111) | 0.083 (0.059–0.114) | 0.090 (0.066–0.122) |
| Copying pieces of play, moved, turned and mirrored, told which button comes next† | play | 0.005 (0.001–0.018) | 0.015 (0.007–0.032) | 0.075 (0.053–0.105) |
| A: map world model, with a search (`baselines.search`, `A`)† | play | 0.902 (0.869–0.928) | 0.068 (0.047–0.096) | 0.000 (0.000–0.010) |
| A, trained on to draw the frames, with a search (`baselines.search`, `A-draws`)† | play | 0.988 (0.971–0.995) | 0.072 (0.051–0.102) | 0.000 (0.000–0.010) |
| B: the same, plus a predictor that looks across the whole map, with a search (`baselines.search`, `B`)† | play | 0.968 (0.945–0.981) | 0.670 (0.622–0.714) | 0.323 (0.279–0.370) |
| Solver (`reference.py`) | nothing; it knows the maze | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) | 1.000 (0.990–1.000) |

\* It knows the walls of the cells it has come through, and someone has planned the order of the buttons for it. The best of 16 rules on each level, and no rule is the best on all three: on dev, greedy towards the goal, else follow the left wall (none, one), or the right wall (two), and on test the same with the other wall. Without being told which button comes next, no rule solves more than 1.8% of a level with doors, on either set.

† Measured with the code in which this benchmark was first built, outside this package. For the rules, that code ends every dev and test task as this grader does. For the world models, see [Running the world models](#running-the-world-models). The code for copying, for shooting and for the search with perfect predictions isn't in this package, nor is the code that trained the models.

The three world models learn from the play alone and see only images. Each was trained once, on a laptop's GPU.

- **A** is a map model with a place for each cell (254,000 parameters, 71 minutes of training). Its predictor looks at each place and its neighbours, so it can't foresee that a door far away opens. Told which button comes next, it solves 0.930, 0.870 and 0.890 of the first 100 tasks: it lacks the rule of the buttons, not the plan.
- **A, trained on to draw the frames** is A after 2,000 more steps in which it also learns to draw the frames from its maps, so that its maps keep the colours of doors and buttons.
- **B** adds to it a small predictor that sums up the whole map (87,000 parameters, 51 minutes). It learns from the thousandth of the play's steps in which the image changes most, which are found from the frames alone. It isn't told what doors and buttons are, nor which belong together, but it was designed knowing that something far from the agent can change.

All three plan with the same breadth-first search over the cells that they imagine. Because it tries thousands of imagined steps, it doubts what the model imagines: it believes that the agent can go through a side of a cell, or that a door has opened, only if at least 2 of the steps that tried it, and 40% of them, agree. Without that doubt, one false alarm opens a door in its imagination, and it plans through a door that is still closed.

The solver and the search with perfect predictions show that every task can be solved in time. Seen through B, perfect predictions still solve 1.000, 0.980 and 0.990 of the first 100 tasks, so B's eyes aren't what holds it back.

### Running the world models

`baselines/` holds the three models, each a plain `.npz` file of about 1 MB, and the search, as a policy for this grader. `--policy-arg` is `A`, `A-draws` or `B`:

```bash
python -m jepa_dojo.door_mazes.grade --policy jepa_dojo.door_mazes.baselines.search --policy-arg B --split dev \
    --step-timeout 3600 --trained-on "play 400k" --planner "breadth-first search over imagined cells, 8,000 states"
```

Every 12 steps, the search plans for all tasks, 20 at a time. For 1,200 tasks, one such step can take many minutes, so it needs a much longer `--step-timeout` than the default. On the GPU of a laptop (an M2), the original runs of all 1,200 dev tasks took about 20 minutes with A and 75 with B, which imagines many more states once something has changed. Besides the weights, a checkpoint holds what else the search needs, found from the play after training, without true positions: how to turn the model's own frame of reference into cells of its map, and how much a place far from the agent has to change for the search to notice.

A run through this grader isn't quite the original run of the rows above. The original search drew its own images from the true state, rounding them twice, and planned only for the tasks that weren't solved yet. Through the grader, it gets images rounded once, and it can't tell which tasks are solved, so it plans for all of them, which groups the tasks differently. Tiny differences in the numbers can change what a search finds, yet on the first 100 tasks of each level of seed 100, on which the search was tuned, they changed nothing. A solved 91, 7 and 0 of them, and B 99, 72 and 35, task for task the same in the original runs, in runs of the original code shown the tasks as the grader shows them, and in runs of this policy through the grader. A-draws runs the same code as A, with weights that give the original numbers. Other hardware computes slightly different numbers, so it may still end a few tasks differently.

## Files

| File | What it is |
|---|---|
| `grade.py` | The grader (`python -m jepa_dojo.door_mazes.grade`) |
| `tasks.py` | Task sampling and the success rule |
| `maze.py` | The mazes, the doors and the physics |
| `render.py` | The images |
| `play.py` | The play data generator |
| `rules.py`, `reference.py` | The solver and the hand-written rules, which know the true state, and their run on a task set |
| `policies/` | Do-nothing and random baselines |
| `baselines/` | The three world models of the results, and the search that plans with them, as a policy |
| `data/` | The dev and test task sets |
