# rail-sketch

Draws a short railway network for a city from nothing but where people live.

    python entry.py city.json network.json

- `targets.py` guesses how good the city's existing railway is, from 3 simple facts about where people live, and sets goals a safe step beyond it.
- `opt.py` looks for the least track that meets those goals: simulated annealing that moves, bends, adds, drops and reconnects links while keeping count of who lives within 1 km, how direct the trips are, and how much track is a single point of failure.
- `entry.py` runs 2 fixed seeds in 2 processes and keeps the shorter good network. Same input, same answer.

Needs Python 3.12 with numpy, scipy, networkx and numba. No internet, no stored networks, no list of places.

Written with Claude (Claude Code). The constants in `targets.py` were fitted to population data from WorldPop (CC BY 4.0) and railway data © OpenStreetMap contributors (ODbL).
