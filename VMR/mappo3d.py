r"""
mappo3d.py  --  MAPPO for the nanorobot swarm in the real 3D vessel regions (env3d.py).

MAPPO = IPPO with a CENTRALISED critic.  Everything else is identical to ippo3d.py (same environment, same rewards,
same actor, same PPO update, same split, same evaluation), so any difference in results comes from the critic:
    actor   (chooses actions, used when the robots run)   the robot's OWN 17 local numbers only
    critic  (judges situations, used ONLY during training) own observation + the other two robots' observations
            + whether each of them is still active  (17 + 2 x 17 + 2 = 53 numbers)
Parameter sharing by default (one actor-critic for all robots), as is standard for MAPPO (Yu et al. 2022);
--no-share gives one actor-critic per robot.  Centralised training, decentralised execution.

Run (after tuning with tune3d.py --algo mappo):
  python mappo3d.py --regions D:\VMR\regions --out D:\VMR\results\mappo --config D:\VMR\results\tuning_mappo\best_config.json
         --seeds 5 --workers 4 --steps 1000000 --eval-every 50000 --env particle_radius_nm=300 --env target_scale=1.5
All options are the same as ippo3d.py (resume by re-running the same command, --evaluate-only, --workers, ...).
"""

from ippo3d import main

if __name__ == "__main__":
    main("mappo")
