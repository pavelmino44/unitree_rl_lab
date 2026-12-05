"""Author real-profile joint friction before the first PhysX initialization."""
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from pxr import Sdf, Usd, UsdPhysics


def author_nominal_joint_friction(roots):
    """Edit only runtime stage overrides; preserve the shared v6 USD on disk."""
    count = 0
    for root in roots:
        joints = [p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.RevoluteJoint)]
        if len(joints) != 12:
            raise RuntimeError(f'Expected 12 Go1 revolute joints below {root.GetPath()}, got {len(joints)}')
        for joint in joints:
            for name, value in (
                ('staticFrictionEffort', .15), ('dynamicFrictionEffort', .15),
                # Angular USD damping is per degree; tensor API uses per radian.
                ('viscousFrictionCoefficient', .05 * math.pi / 180.),
            ):
                joint.CreateAttribute(f'physxJointAxis:angular:{name}', Sdf.ValueTypeNames.Float).Set(value)
            count += 1
    if count == 0:
        raise RuntimeError('No real Go1 joints found before PhysX start')
    return count


class Go1RealArticulation(Articulation):
    def __init__(self, cfg):
        sim = sim_utils.SimulationContext.instance()
        if sim is None or sim.is_playing():
            raise RuntimeError('Create Go1 real articulation before starting PhysX')
        super().__init__(cfg)
        # AssetBase has spawned the USD, but the timeline has not started yet.
        roots = sim_utils.find_matching_prims(cfg.prim_path)
        count = author_nominal_joint_friction(roots)
        print(f'[GO1 REAL JOINTS] authored before PhysX start: {count} joints; dry=.15/.15; viscous=.05', flush=True)
