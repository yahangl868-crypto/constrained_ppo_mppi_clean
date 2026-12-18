"""从官方 Panda 模型构造 7 轴执行模型和一致的胶囊几何。"""
import itertools
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .base_task import ASSETS

PANDA = ASSETS / 'franka_emika_panda' / 'panda.xml'
BODY_NAMES = tuple(f'link{i}' for i in range(8)) + ('hand', 'left_finger', 'right_finger')
COLORS = {'box': '0.83 0.39 0.21 1', 'cylinder': '0.24 0.54 0.60 1', 'sphere': '0.74 0.53 0.21 1'}


def xml_text(vector):
    return ' '.join(f'{x:.12g}' for x in vector)


def rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def camera_for_franka():
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.20, 0, 0.47]
    camera.distance = 1.75
    camera.azimuth = 120
    camera.elevation = -25
    return camera


def geom_vertices(model, geom):
    size = model.geom_size[geom]
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        points = model.mesh_vert[start:start + count]
    else:
        points = np.array(list(itertools.product((-1., 1.), repeat=3))) * size
    return points @ rotation(model.geom_quat[geom]).T + model.geom_pos[geom]


def fit_capsule(points):
    center = points.mean(axis=0)
    _, _, vectors = np.linalg.svd(points - center, full_matrices=False)
    axis = vectors[0]
    projection = (points - center) @ axis
    radial = np.linalg.norm(points - center - projection[:, None] * axis, axis=-1)
    radius = radial.max() + 0.001
    cap = np.sqrt(radius**2 - radial**2)
    low, high = min(projection + cap), max(projection - cap)
    if low >= high:
        low = high = (low + high) / 2
    return center + low * axis, center + high * axis, radius


def build_franka(obstacles, table, goal, timestep):
    official = mujoco.MjModel.from_xml_path(str(PANDA))
    root = ET.parse(PANDA).getroot()
    root.find('compiler').set('meshdir', str(PANDA.parent / 'assets'))
    root.find('option').set('timestep', str(timestep))
    ET.SubElement(root.find('asset'), 'texture', name='sky', type='skybox', builtin='gradient',
                  rgb1='.82 .88 .93', rgb2='.65 .72 .79', width='256', height='256')
    world = root.find('worldbody')
    bodies = {b.get('name'): b for b in world.iter('body')}
    home = root.find('keyframe/key').get('qpos').split()[:7]
    root.find('keyframe/key').attrib.update(qpos=' '.join(home), ctrl=' '.join(home))
    root.remove(root.find('tendon'))
    root.remove(root.find('equality'))
    actuators = root.find('actuator')
    actuators.remove(actuators.find("general[@name='actuator8']"))
    for side, sign in (('left_finger', 1), ('right_finger', -1)):
        finger = bodies[side]
        finger.remove(finger.find('joint'))
        finger.set('pos', f'0 {0.025 * sign} 0.0584')
    for body in bodies.values():
        for geom in body.findall('geom'):
            geom.attrib.update(contype='0', conaffinity='0')
    ET.SubElement(bodies['hand'], 'site', name='tool_center', pos='0 0 0.106', size='0.009', rgba='0.1 0.7 0.8 0')
    ET.SubElement(world, 'geom', name='目标', type='sphere', pos=xml_text(goal), size='0.027',
                  rgba='0.13 0.70 0.31 0.62', contype='0', conaffinity='0', group='2')
    ET.SubElement(world, 'light', pos='0 -0.2 2.4', dir='0 0 -1', diffuse='0.7 0.7 0.7')
    ET.SubElement(world, 'light', pos='1.7 -1.6 1.3', dir='-1 1 -0.6', diffuse='0.4 0.4 0.4')
    ET.SubElement(world, 'geom', name='桌面', type='plane', pos=f'0 0 {table}', size='1.5 1.5 .025',
                  rgba='0.84 0.86 0.88 1', contype='4', conaffinity='2')
    if table < 0:
        ET.SubElement(world, 'geom', name='安装底座', type='cylinder', pos=f'0 0 {table / 2}',
                      size=f'0.105 {-table / 2}', rgba='.34 .40 .46 1', contype='0', conaffinity='0')
    for index, obs in enumerate(obstacles):
        ET.SubElement(world, 'geom', name=f'障碍{index}', type=obs['type'], pos=xml_text(obs['center']),
                      size=xml_text(obs['size']), rgba=COLORS[obs['type']], contype='4', conaffinity='2')
    contact = root.find('contact')
    capsules = []
    for i, name in enumerate(BODY_NAMES):
        indices = np.flatnonzero((official.geom_bodyid == official.body(name).id) & (official.geom_group == 3))
        pieces = [geom_vertices(official, geom) for geom in indices]
        groups = pieces if name == 'link5' else [np.concatenate(pieces)]
        for points in groups:
            a, b, radius = fit_capsule(points)
            element = f'capsule_{len(capsules)}'
            attrs = {'fromto': xml_text([*a, *b])} if np.linalg.norm(a - b) > 1e-8 else {'pos': xml_text(a)}
            kind = 'capsule' if 'fromto' in attrs else 'sphere'
            ET.SubElement(bodies[name], 'geom', name=element, type=kind, size=str(radius),
                          contype='2', conaffinity='4', group='4', rgba='.15 .62 .78 .28', mass='0', **attrs)
            capsules.append((i, element, a, b, radius))
    self_pairs = []
    for j, (index, geom, *_rest) in enumerate(capsules):
        for k, (other, reference, *_rest) in enumerate(capsules[:j]):
            # 腕部连杆、夹爪与相邻关节的结构相交属于装配关系。
            if min(index, 8) - min(other, 8) >= 3 and not (other == 0 and index <= 3):
                ET.SubElement(contact, 'pair', geom1=geom, geom2=reference)
                self_pairs.append((j, k))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return model, capsules, np.asarray(self_pairs).T
