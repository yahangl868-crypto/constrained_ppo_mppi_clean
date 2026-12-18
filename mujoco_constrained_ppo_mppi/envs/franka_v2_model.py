"""Franka v2 原生网格接触模型和确定性移动障碍。"""
from itertools import product
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..geometry.franka_spheres import nonadjacent_pairs
from .franka_model import BODY_NAMES, COLORS, PANDA, xml_text


def build_model(scene, physics):
    xml = ET.parse(PANDA).getroot()
    xml.find('compiler').set('meshdir', str(PANDA.parent / 'assets'))
    xml.find('option').set('timestep', str(physics['timestep']))
    world = xml.find('worldbody')
    bodies = {body.get('name'): body for body in world.iter('body')}
    xml.remove(xml.find('keyframe'))
    xml.remove(xml.find('tendon'))
    xml.remove(xml.find('equality'))
    actuator = xml.find('actuator')
    actuator.remove(actuator.find("general[@name='actuator8']"))
    for side, sign in (('left_finger', 1), ('right_finger', -1)):
        finger = bodies[side]
        finger.remove(finger.find('joint'))
        finger.set('pos', f'0 {sign * .025} .0584')
    names = []
    for name in BODY_NAMES:
        geoms = []
        for geom in bodies[name].findall('geom'):
            cls = geom.get('class', '')
            if cls == 'collision' or cls.startswith('fingertip_pad_collision'):
                label = f'碰撞_{name}_{len(geoms)}'
                geom.attrib.update(name=label, contype='2', conaffinity='4')
                geoms.append(label)
            else:
                geom.attrib.update(contype='0', conaffinity='0')
        if not geoms:
            raise ValueError(f'{name} 缺少官方碰撞几何')
        names.append(geoms)
    contact = xml.find('contact')
    for a, b in nonadjacent_pairs():
        for left, right in product(names[a], names[b]):
            ET.SubElement(contact, 'pair', geom1=left, geom2=right)
    ET.SubElement(bodies['hand'], 'site', name='tool_center', pos='0 0 .106', size='.009', rgba='0 0 0 0')
    ET.SubElement(xml.find('asset'), 'texture', name='sky', type='skybox', builtin='gradient',
                  rgb1='.86 .91 .96', rgb2='.69 .76 .84', width='256', height='256')
    ET.SubElement(world, 'light', pos='0 -.4 2.4', dir='0 .1 -1', diffuse='.7 .7 .7')
    ET.SubElement(world, 'light', pos='1.3 -1.4 1.4', dir='-1 1 -1', diffuse='.40 .40 .40')
    ET.SubElement(world, 'geom', name='目标', type='sphere', size='.032', rgba='.12 .74 .33 .72',
                  contype='0', conaffinity='0', group='2')
    table = physics['table_z']
    ET.SubElement(world, 'geom', name='桌面', type='plane', pos=f'0 0 {table}', size='1.5 1.5 .025',
                  rgba='.84 .87 .90 1', contype='4', conaffinity='2')
    ET.SubElement(world, 'geom', name='安装底座', type='cylinder', pos=f'0 0 {table/2}', size=f'.10 {-table/2}',
                  rgba='.36 .43 .49 1', contype='0', conaffinity='0')
    for i, obstacle in enumerate(scene['obstacles']):
        owner, local = world, xml_text(obstacle['center'])
        if 'motion' in obstacle:
            if obstacle['type'] != 'sphere':
                raise ValueError('当前往返障碍采用球形几何。')
            owner = ET.SubElement(world, 'body', name=f'往返体{i}', pos=local, mocap='true')
            local = '0 0 0'
        rgba = '0.73 0.27 0.44 1' if 'motion' in obstacle else COLORS[obstacle['type']]
        attributes = {'euler': xml_text([0, 0, obstacle['yaw']])} if obstacle.get('yaw') else {}
        ET.SubElement(owner, 'geom', name=f'障碍{i}', type=obstacle['type'], pos=local,
                      size=xml_text(obstacle['size']), contype='4', conaffinity='2', rgba=rgba, **attributes)
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
    mesh_ids = tuple(tuple(model.geom(label).id for label in body) for body in names)
    return model, mesh_ids


def moving_centers(time, centers, axes, amplitude, speed, phase, array_module):
    cycle = time[..., None] * speed / (4 * amplitude) + phase
    position = 1 - 4 * array_module.abs(array_module.mod(cycle, 1.) - .5)
    return centers + (amplitude * position)[..., None] * axes
