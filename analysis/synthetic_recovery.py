"""Can the inventory-HMM EM recover unmet demand it cannot see?

1. simulate all 92 days with the fitted demand model (truth known), real capacities, a data-based
   fleet and a truck operator (static overnight + dynamic daytime trucks; NOT the uniform-jump
   rebalancing the HMM assumes, so the test is harder than the model's own assumptions);
2. keep only the served trips (what a trip file would show);
3. run the same EM as on the real data and compare inferred vs true lost demand / empty time.
"""
import sys, time, json; sys.path.insert(0, '.')
import numpy as np
from sim import load_params, generate_demand, Simulation, proportional_init
from scenarios import historical_specs
from policies import TypicalValueTables, StaticOvernight, DynamicTrucks, Combined
import fit_censoring

fleet = int(sys.argv[1]) if len(sys.argv) > 1 else 25000
P = load_params(sys.argv[2] if len(sys.argv) > 2 else 'cache/params.pkl')
specs = historical_specs()
t0 = time.time()
dem = generate_demand(P, specs, seed=2026)
vt = TypicalValueTables(P, specs, cost_lost=5.0, cost_block=3.0)
pol = Combined(StaticOvernight(vt, max_moves=4000), DynamicTrucks(vt, n_trucks=20))
sim = Simulation(P, specs, dem, proportional_init(P, fleet), policy=pol).run()
print('simulated', round(time.time() - t0), 's', sim.summary(), flush=True)
trips = sim.trip_records()
truth = dict(lost=int(sim.lost.sum()), wanted=int(sim.lost.sum() + sim.served.sum()), blocked=int(sim.blocked.sum()),
             returns_wanted=int(sim.blocked.sum() + sim.returned.sum()),
             empty_share=float(sim.empty_time.sum() / (P['S'] * 92 * 24)), full_share=float(sim.full_time.sum() / (P['S'] * 92 * 24)))
truth['lost_share'] = truth['lost'] / truth['wanted']
np.savez_compressed('cache/synthetic_truth.npz', lost=sim.lost, blocked=sim.blocked, empty_time=sim.empty_time,
                    full_time=sim.full_time, served=sim.served)
print('TRUTH', json.dumps(truth), flush=True)
empty, full, dead = fit_censoring.run(n_iter=6, trips=trips, out='cache/censor_synthetic.npz',
                                      hist_path='output/synthetic_recovery_em_history.csv')
z = np.load('cache/censor_synthetic.npz')
est_lost = float((z['ratP'] * empty).sum())
print('ESTIMATE lost', round(est_lost), 'share', est_lost / (est_lost + len(trips['s'])),
      'empty_share', float(empty.sum() / (P['S'] * 92 * 24)), 'full_share', float(full.sum() / (P['S'] * 92 * 24)))
lost_st_true = sim.lost.sum(1); lost_st_est = (z['ratP'] * empty).sum((1, 2))
print('station-level corr(true lost, est lost)', np.corrcoef(lost_st_true, lost_st_est)[0, 1])
print('station-level corr(true empty h, est empty h)', np.corrcoef(sim.empty_time, empty.sum((1, 2)))[0, 1])
# docked-fleet recovery: true docked bikes at 04:00 vs HMM posterior
print('docked bikes at 04:00  true (sim, initial fleet):', fleet, ' HMM estimate (mean over days):',
      round(float(z['meanx'][:, :, 4].sum(0).mean())))
