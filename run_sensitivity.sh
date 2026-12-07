#!/bin/bash
# Sensitivity / resource sweeps (12 paired week-replications each). Run after compare_policies main.
set -e
R=12
# the two remaining pairings for the main comparison (same 36 demand streams)
python3 compare_policies.py --reps 36 --policies static+dynamic,dynamic+incentives --tag main_pairs
# penalty for a lost pickup: x0.5, x2, x4 of the default $6.12 (policies re-plan with each value)
for s in 0.5 2 4; do
  python3 compare_policies.py --reps $R --tag pen$s --cost_scale lost=$s
done
# dynamic fleet size
for n in 5 10 40; do
  python3 compare_policies.py --reps $R --policies none,dynamic --opts n_trucks=$n --tag trucks$n
done
# overnight move budget
for m in 2000 4000 10000; do
  python3 compare_policies.py --reps $R --policies none,static --opts max_moves=$m --tag moves$m
done
# incentive reward size and rider acceptance
for r in 1 4; do
  python3 compare_policies.py --reps $R --policies none,incentives,static+incentives --opts reward=$r --tag reward$r
done
python3 compare_policies.py --reps $R --policies none,incentives,static+incentives --opts acc_m=0.15,acc_c=0.075 --tag acclow
python3 compare_policies.py --reps $R --policies none,incentives,static+incentives --opts acc_m=0.5,acc_c=0.25 --tag acchigh
