import mujoco

import robustnav

# A tiny model: one free box above a floor.
MINIMAL_XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_package_imports():
    assert robustnav.__doc__


def test_mujoco_version_is_pinned():
    assert mujoco.__version__ == "4.1.0"


def test_minimal_model_compiles_and_falls():
    model = mujoco.MjModel.from_xml_string(MINIMAL_XML)
    data = mujoco.MjData(model)
    z_start = data.qpos[2]
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert data.qpos[2] < z_start
