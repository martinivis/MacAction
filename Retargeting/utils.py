import numpy as np
import maya.cmds as cmds
import pymel.core as p
from ruamel.yaml import YAML
import os
from os.path import join
from numpy.linalg import norm
import scipy
from scipy.spatial.transform import Rotation as R
import time

mocap_path = r"E:\Macaques\S1\Capture\Hyde\Fearful_Subm\1\processed\133950\poses_over_time_133950_0_True_True.npy"



control_list = ["Monkey_MAYA2018:Monkey_ROOT_Ctrl", None,
                None, "Monkey_MAYA2018:Monkey_Spine_01Fk_Ctrl", "Monkey_MAYA2018:Monkey_Spine_03Fk_Ctrl",
              "Monkey_MAYA2018:Monkey_Spine_TopIk_Ctrl", "Monkey_MAYA2018:Monkey_Neck_TopIk_Ctrl",
                None, None, None,
              "Monkey_MAYA2018:Monkey_Head_Jaw_Ctrl", None,
                "Monkey_MAYA2018:Monkey_l_Arm_ShoulderFk_Ctrl",
                "Monkey_MAYA2018:Monkey_l_Arm_ElbowFk_Ctrl",
              "Monkey_MAYA2018:Monkey_l_Arm_WristFk_Ctrl", "Monkey_MAYA2018:Monkey_l_Finger_02_01_Ctrl", None,
                "Monkey_MAYA2018:Monkey_l_Thumb_01_01_Ctrl", None, "Monkey_MAYA2018:Monkey_r_Arm_ShoulderFk_Ctrl", "Monkey_MAYA2018:Monkey_r_Arm_ElbowFk_Ctrl",
              "Monkey_MAYA2018:Monkey_r_Arm_WristFk_Ctrl", "Monkey_MAYA2018:Monkey_r_Finger_02_01_Ctrl", None,
                "Monkey_MAYA2018:Monkey_r_Thumb_01_01_Ctrl", None,
                "Monkey_MAYA2018:Monkey_l_Leg_KneeIk_Ctrl", "Monkey_MAYA2018:Monkey_l_Leg_FootIk_Ctrl", None,
                None,
                "Monkey_MAYA2018:Monkey_r_Leg_KneeIk_Ctrl", "Monkey_MAYA2018:Monkey_r_Leg_FootIk_Ctrl", None, None,
                "Monkey_MAYA2018:Monkey_tail_01_01_Ctrl",
                "Monkey_MAYA2018:Monkey_tail_01_08_Ctrl", None]

non_used_controller_set = ["Monkey_MAYA2018:Monkey_Spine_02Fk_Ctrl",
                           "Monkey_MAYA2018:Monkey_Spine_MidIk_Ctrl",
                           "Monkey_MAYA2018:Monkey_Spine_04Fk_Ctrl",
                           "Monkey_MAYA2018:Monkey_Neck_01Fk_CtrlShape",
                           "Monkey_MAYA2018:Monkey_Neck_MidIk_Ctrl",
                           "Monkey_MAYA2018:Monkey_Neck_02Fk_CtrlShape"]
                           
# Try to use SHjnt first instead of normal joints, left first then right
joint_list = ["Monkey_MAYA2018:Monkey_ROOTSHJnt", "Monkey_MAYA2018:Monkey_l_Leg_HipSHJnt",
              "Monkey_MAYA2018:Monkey_r_Leg_HipSHJnt", "Monkey_MAYA2018:Monkey_Spine_01SHJnt",
              "Monkey_MAYA2018:Monkey_Spine_03SHJnt",
              "Monkey_MAYA2018:Monkey_Spine_TopSHJnt", "Monkey_MAYA2018:Monkey_Neck_TopSHJnt",
              "Monkey_MAYA2018:Monkey_Head_TopSHJnt", "Monkey_MAYA2018:Monkey_l_Eye_01SHJnt",
              "Monkey_MAYA2018:Monkey_r_Eye_01SHJnt",
              "Monkey_MAYA2018:Monkey_Head_JawSHJnt", "Monkey_MAYA2018:Monkey_Head_JawEndJnt",
              "Monkey_MAYA2018:Monkey_l_Arm_ShoulderSHJnt", "Monkey_MAYA2018:Monkey_l_Arm_ElbowSHJnt",
              "Monkey_MAYA2018:Monkey_l_Arm_WristSHJnt", "Monkey_MAYA2018:Monkey_l_Finger_02_01SHJnt",
              "Monkey_MAYA2018:Monkey_l_Finger_02_04SHJnt",
              "Monkey_MAYA2018:Monkey_l_Thumb_01_01SHJnt", "Monkey_MAYA2018:Monkey_l_Thumb_01_04SHJnt",
              "Monkey_MAYA2018:Monkey_r_Arm_ShoulderSHJnt", "Monkey_MAYA2018:Monkey_r_Arm_ElbowSHJnt",
              "Monkey_MAYA2018:Monkey_r_Arm_WristSHJnt", "Monkey_MAYA2018:Monkey_r_Finger_02_01SHJnt",
              "Monkey_MAYA2018:Monkey_r_Finger_02_04SHJnt",
              "Monkey_MAYA2018:Monkey_r_Thumb_01_01SHJnt", "Monkey_MAYA2018:Monkey_r_Thumb_01_04SHJnt",
              "Monkey_MAYA2018:Monkey_l_Leg_KneeSHJnt", "Monkey_MAYA2018:Monkey_l_Leg_AnkleJnt",
              "Monkey_MAYA2018:Monkey_l_Leg_ToeSHJnt",f"Monkey_MAYA2018:Monkey_body_PLY.vtx[{2460}]",  # LBigToe
              "Monkey_MAYA2018:Monkey_r_Leg_KneeSHJnt",
              "Monkey_MAYA2018:Monkey_r_Leg_AnkleJnt", "Monkey_MAYA2018:Monkey_r_Leg_ToeJnt",
              f"Monkey_MAYA2018:Monkey_body_PLY.vtx[{13432}]",  # RBigToe
              "Monkey_MAYA2018:Monkey_tail_01_01SHJnt", "Monkey_MAYA2018:Monkey_tail_01_08SHJnt",
              "Monkey_MAYA2018:Monkey_tail_01_15SHJnt"]
              
              #surface_list = [f"Monkey_MAYA2018:Monkey_body_PLY.vtx[{1623}]"]



# 1-indexed, 0 is not tracked and converts to -1 after substraction
joints_tracked = [0, 26, 31, 0, 25, 12, 0,
                  9, 7, 8,
                  0, 1,
                  13, 14, 15, 17, 18, 0, 16, # Left arm with hand
                  19, 20, 21, 23, 24, 0, 22,
                  27, 28, 30, 29,
                  32, 33, 35, 34,
                  36, 37, 38]





assert control_list.__len__() == joint_list.__len__(), "Mapping of animation controls and joints is inconsistent"

assert joint_list.__len__() == joints_tracked.__len__(), "Mapping of tracked joints to animation joints is inconsistent"


def cartesian_to_sph(vec):
    r = np.linalg.norm(vec)
    theta = np.rad2deg(np.arccos(vec[2] / r))
    phi = np.rad2deg(np.arctan2(vec[1], vec[0]))
    print("Nope")
    return np.array([r, phi, theta])


def extract_initial_world_pose_joints(animation_joints_list, ctrl_list):

    nb_joints = animation_joints_list.__len__()

    joints_abs_pos = -1 * np.ones(shape=(nb_joints, 3))

    # To retrieve the local rotation

    # Coordinate system expressed in terms of the world coordinates, (x',y',z'), so nb_joints, nb_axis, basis_change
    # w.r.t. world space
    joints_abs_rot = -1 * np.ones(shape=(nb_joints, 3, 3))

    # Joint orientation and transform make up for the local coordinate system, where here all the rotations are set to 0
    joint_orient = -1 * np.ones(shape=(nb_joints, 3))

    joint_orientation_order = {}


    # Fill absolute position and absolute rotation
    for index, joint_name in enumerate(animation_joints_list):

        # Get world positions of the joints, t= translation
        joints_abs_pos[index, :] = np.array(p.xform(joint_name, q=True, t=True, ws=True))

        # Get local coordinate systems in the form R_w_c, usefuly for immediate world localization
        # m=Matrix, probably the whole transformation with translation
        abs_rot = np.array(p.xform(joint_name, q=True, m=True, ws=True))
        joints_abs_rot[index, :, 0] = abs_rot[0:3]
        joints_abs_rot[index, :, 1] = abs_rot[4:7]
        joints_abs_rot[index, :, 2] = abs_rot[8:11]

        # Get orientation order of joints
        # Rotation order seems to be xyz for all, which probably means with respect to fix world frame
        cmds.select(joint_name)

        if 'vtx' in joint_name:
            joint_orientation_order[joint_name] = 'None'
            joint_orient[index, :] = np.zeros(3)

        else:
            joint_orientation_order[joint_name] = cmds.joint(q=True, roo=True)

            # Get joint orientation to previous joint
            # Joint orientation is with respect to previous joint.
            joint_orient[index, :] = np.array(cmds.joint(o=True, q=True))


    nb_controls = ctrl_list.__len__()

    controls_abs_pos = -1 * np.ones(shape=(nb_controls, 3))

    # To retrieve the local rotation

    # Coordinate system expressed in terms of the world coordinates, (x',y',z'), so nb_joints, nb_axis, basis_change
    # w.r.t. world space
    controls_abs_rot = -1 * np.ones(shape=(nb_controls, 3, 3))

    controls_orientation_order = {}


    for index, controller in enumerate(ctrl_list):
        if controller is not None:
            if controller:
                # Get world positions of the joints, t= translation
                controls_abs_pos[index, :] = np.array(p.xform(controller, q=True, t=True, ws=True))

                # Get local coordinate systems in the form R_w_c, usefuly for immediate world localization
                # m=Matrix, probably the whole transformation with translation
                abs_rot = np.array(p.xform(controller, q=True, m=True, ws=True))
                controls_abs_rot[index, :, 0] = abs_rot[0:3]
                controls_abs_rot[index, :, 1] = abs_rot[4:7]
                controls_abs_rot[index, :, 2] = abs_rot[8:11]

                controls_orientation_order[controller] = p.xform(q=True, roo=True)


    return [joints_abs_pos, joints_abs_rot, joint_orientation_order, joint_orient, controls_abs_pos, controls_abs_rot,
            controls_orientation_order]


def pose_2_angles_get_transform(j1_index, j2_index, frame, reverse=False):

    # Get data, first joint
    joint_name = joint_list[j1_index]
    j1_abs = np.array(p.xform(joint_name, q=True, t=True, ws=True))
    j1_rot = get_world_orientation(joint_name)
    j1_t = poses[frame, joints_tracked[j1_index] - 1, :]

    # Get data, second joint
    joint_name = joint_list[j2_index]
    j2_abs = np.array(p.xform(joint_name, q=True, t=True, ws=True))
    j2_t = poses[frame, joints_tracked[j2_index] - 1, :]

    if reverse:
        p1_2, transform = get_rotation_2_tracked_points(j1_abs, j1_t, j1_rot, j2_abs, j2_t, reverse=reverse)
        # Transform into world
        p1_2_world = local_2_world(p1_2.squeeze(), j1_abs, j1_rot)
        return p1_2_world, transform

    else:
        transform = get_rotation_2_tracked_points(j1_abs, j1_t, j1_rot, j2_abs, j2_t)

        return transform

def pose_2_angles_regular(j1_index, j2_index, frame, controller=None):

    # Get data, first joint
    joint_name = joint_list[j1_index]
    j1_abs = np.array(p.xform(joint_name, q=True, t=True, ws=True))
    j1_rot = get_world_orientation(joint_name)
    j1_t = poses[frame, joints_tracked[j1_index] - 1, :]

    # Get data, second joint
    joint_name = joint_list[j2_index]
    j2_abs = np.array(p.xform(joint_name, q=True, t=True, ws=True))
    j2_t = poses[frame, joints_tracked[j2_index] - 1, :]

    transform = get_rotation_2_tracked_points(j1_abs, j1_t, j1_rot, j2_abs, j2_t)
    euler_angles = get_local_transform_in_controller(transform, j1_index)

    if controller is not None:
        cmds.rotate(euler_angles[0], euler_angles[1], euler_angles[2], controller, r=True)
    else:
        cmds.rotate(euler_angles[0], euler_angles[1], euler_angles[2], control_list[j1_index], r=True)

def pose_3_angles_regular(j1_index, j2_index, j3_index, frame):

    j1_a = init_rig[0][j1_index, :]
    j2_a = init_rig[0][j2_index, :]
    j3_a = init_rig[0][j3_index, :]

    r1_a = init_rig[1][j1_index]

    # In tracking
    t1_a = poses[frame, joints_tracked[j1_index] - 1, :]
    t2_a = poses[frame, joints_tracked[j2_index] - 1, :]
    t3_a = poses[frame, joints_tracked[j3_index] - 1, :]

    r0_t, r0_a_t = get_rotation_3_tracked_points(j1_a, t1_a, r1_a, j2_a, t2_a, j3_a, t3_a)

    euler_angles = get_local_transform_in_controller(r0_a_t, j1_index)

    # get the joint orientation, -19.542 from lower to upper neck around local z
    # which is the same as 19.542 around x

    cmds.rotate(euler_angles[0], euler_angles[1], euler_angles[2], control_list[j1_index], r=True)

def world_2_local(X_w, t_w_c, R_w_c):
    """
    Get a point defined in world coordinates in local coordinates
    :param X_w: 3d-world position
    :param t_w_c: Camera origin in world coordinate system, dim (3,)
    :param R_w_c: Camera Rotation in world coordinate system, dim (3,3)
    :return: Point in local coordinate system, dim (3,)
    """

    # Get world origin in local coordinates
    t_c_w = -R_w_c.T @ np.expand_dims(t_w_c, axis=-1)
    # Get world rotation in camera coordinates
    R_c_w = R_w_c.T

    return (R_c_w @ np.expand_dims(X_w, axis=-1) + t_c_w).squeeze()

def local_2_world(X_l, t_w_c, R_w_c):
    """

    :param X_l: Point in local coordinate system, dim (3,)
    :param t_w_c: Camera origin in world coordinate system, dim (3,)
    :param R_w_c: Camera Rotation in world coordinate system, dim (3,3)
    :return: Point in world coordinate system, dim (3,)
    """

    return (R_w_c @ np.expand_dims(X_l, axis=-1) + np.expand_dims(t_w_c, axis=-1)).squeeze()




def get_rotation_2_tracked_points(j1_a, t1_a, r1_a, j2_a, t2_a, reverse=False):
    """
    Determine the rotation of a joint except the roll, given its relative position to another joint (not the root)
    but leaf in the animation tree and tracking tree
    :param j1_a: World Position of posed joint by ancestors
    :param t1_a:
    :param r1_a: Rotation within the tree for current joint (without new posing)
    :param j2_a: World Position of posed joint (except this new posing)
    :param t2_a:
    :return:
    """


    # Here get posed relation
    # Get description of RHip and Btail in LHip (animation model)
    j2_a_j1 = world_2_local(j2_a, j1_a, r1_a)  # (3, ) again

    # Remains the same, tracking relation
    j2_t_j1 = world_2_local(t2_a, t1_a, r1_a)  # (3, )

    # Get first two spherical angles in transformation
    _, _, _, _, _, transform = transform_sph(j2_a_j1, j2_t_j1)

    # As this transform is R_l_w, convert to R_w_l
    transform = transform.T

    if not reverse:

        return transform
    else:
        p1_2 = transform @ j2_a_j1
        return p1_2, transform


def get_rotation_3_tracked_points(j1_a, t1_a, r1_a, j2_a, t2_a, j3_a, t3_a, fix_local=[None, None]):
    """
    Retrieve rotation R_w_l
    :param j1_a: 1st Joint in animation model
    :param t1_a: 1st Joint in tracking data
    :param r1_a: 1st Joint Rotation in animation model
    :param j2_a:
    :param t2_a:
    :param j3_a:
    :param t3_a:
    :return:
    """

    # Get description of RHip and Btail in LHip (animation model)
    j2_a_j1 = world_2_local(j2_a, j1_a, r1_a)  # (3, ) again
    j3_a_j1 = world_2_local(j3_a, j1_a, r1_a)  # (3, )


    # Get tracked points in local description (offset origin to tracked point and init with animation rotation)

    j2_t_j1 = world_2_local(t2_a, t1_a, r1_a)  # (3, )
    if fix_local[0] is not None:
        j2_t_j1 = fix_local[0]

    j3_t_j1 = world_2_local(t3_a, t1_a, r1_a)  # (3, )

    if fix_local[1] is not None:
        j3_t_j1 = fix_local[1]

    r1_t = retrieve_rotation(j2_a_j1, j3_a_j1, j2_t_j1, j3_t_j1)

    r1_n = (r1_t @ r1_a)

    # no reverse in rotation necessary as this transform is already R_w_l
    return r1_n, r1_t


def get_world_non_tracked_point_via_indices(i_0, i_1, i_2, i_3, frame):


    j0_a = init_rig[0][i_0, :]  # Top Neck
    j1_a = init_rig[0][i_1, :]  # Left Eye
    j2_a = init_rig[0][i_2, :]  # Right Eye
    j3_a = init_rig[0][i_3, :]  # TopHead

    r0_a = init_rig[1][i_0]
    r1_a = init_rig[1][i_1]

    # In tracking
    t1_a = poses[frame, joints_tracked[i_1] - 1, :]
    t2_a = poses[frame, joints_tracked[i_2] - 1, :]
    t3_a = poses[frame, joints_tracked[i_3] - 1, :]

    t0_1 = get_world_non_tracked_point(j0_a, j1_a, t1_a, r1_a, j2_a, t2_a, j3_a, t3_a)

    return t0_1, r0_a

def get_world_non_tracked_point(j0_a, j1_a, t1_a, r1_a, j2_a, t2_a, j3_a, t3_a):
    """
    Retrieve the world position of j0_a when three other relatively fixed points are known.
    :param j0_a: Joint of interest in animation model
    :param j1_a: 1st Joint in animation model
    :param t1_a: 1st Joint in tracking data
    :param r1_a: 1st Joint Rotation in animation model
    :param j2_a:
    :param t2_a:
    :param j3_a:
    :param t3_a:
    :return:
    """

    r1_n, _ = get_rotation_3_tracked_points(j1_a, t1_a, r1_a, j2_a, t2_a, j3_a, t3_a)

    # Get pelvis in LHip description
    j0_a_j1 = world_2_local(j0_a, j1_a, r1_a)  # (3,)

    # Get pelvis in world
    j0_r_1 = local_2_world(j0_a_j1, t1_a, r1_n)

    return j0_r_1



def get_spherical(point):


    r = np.linalg.norm(point)
    theta = np.arccos(point[2] / r)
    phi = np.arctan2(point[1], point[0])

    return [r, theta, phi]

def save_retargeting_information(path, list_of_items):
    ruamel_file = YAML()

    dictionary = {}

    for i in range(list_of_items.__len__()):
        dictionary[i] = list_of_items[i]

    with open(os.path.join(path, "retarget_info.yaml"), "w") as f:
        ruamel_file.dump(dictionary, f)

def read_retargeting_information(path):
    # Load the config first
    ruamel_file = YAML()
    with open(os.path.join(path, "retarget_info.yaml"), "r") as f:
        yaml_file = ruamel_file.load(f)

    retarget_list = []

    for i in range(len(yaml_file)):

        retarget_list.append(yaml_file[i])

    return retarget_list

def save_init_rig(path, init_rig):

    ruamel_file = YAML()

    dictionary = {}
    for i in range(init_rig.__len__()):

        if 'numpy' in str(type(init_rig[i])):
            dictionary[i] = init_rig[i].tolist()
        else:
            dictionary[i] = init_rig[i]

    with open(join(path, "init_rig.yaml"), "w") as f:
        ruamel_file.dump(dictionary, f)


def read_init_rig(path):
    # Load the config first
    ruamel_file = YAML()
    with open(join(path, "init_rig.yaml"), "r") as f:
        yaml_file = ruamel_file.load(f)

    init_rig = []

    for i in range(len(yaml_file)):

        if isinstance(yaml_file[i], list):
            init_rig.append(np.array(yaml_file[i]))
        else:
            # Returns the dictionary but ordered
            init_rig.append(yaml_file[i])

    return init_rig

def get_spherical(point):

    r = np.linalg.norm(point)
    theta = np.arccos(point[2] / r)
    phi = np.arctan2(point[1], point[0])

    return [r, theta, phi]

def transform_sph(p1, p2):
    """
    Determine spherical coordinates to transform P2 (tracking) into P1 (animation model)
    :param p1: Position of 2nd joint in animation model (world coordinates)
    :param p2: Position of 2nd joint in tracking (world coordinates)
    :return:
    """
    # normalize the coordinates

    p1 = p1 * (1 / norm(p1))
    p2 = p2 * (1 / norm(p2))

    p1_sph = get_spherical(p1)
    p2_sph = get_spherical(p2)

    p1 = np.expand_dims(p1, axis=-1)
    p2 = np.expand_dims(p2, axis=-1)


    phi_dif = p2_sph[2] - p1_sph[2]
    theta_dif = p2_sph[1] - p1_sph[1]


    # Basically p1 - p2
    phi_dif *= -1
    theta_dif *= -1

    # Dependent on whats larger the cross product will change orientation, make sure to flip angle with it
    if theta_dif > 0:
        theta_dif *= -1

    # Rotate around z-axis

    r_z = rot_z(phi_dif)

    # Rotate p2
    p2_1 = r_z @ p2

    # Get vector cross product

    cross_theta = np.expand_dims(np.cross(p1.squeeze(), p2_1.squeeze()), axis=-1)
    cross_theta *= (1 / norm(cross_theta))

    rot_theta = rot_axis_angle(cross_theta, theta_dif)

    p2_2 = rot_theta @ p2_1


    return p1, p2, p2_1, p2_2, cross_theta, rot_theta @ r_z

def rot_z(angle_in_rad):
    sa = np.sin(angle_in_rad)
    ca = np.cos(angle_in_rad)

    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
def rot_axis_angle(axis, angle):
    # axis (3, 1)
    # angle in rad

    sa = np.sin(angle)
    ca = np.cos(angle)

    ux = axis[0, 0]
    uy = axis[1, 0]
    uz = axis[2, 0]

    return np.array([[ca + (1 - ca) * ux ** 2, ux * uy * (1 - ca) - uz * sa, ux * uz * (1 - ca) + uy * sa],
                     [uy * ux * (1 - ca) + uz * sa, ca + (1 - ca) * uy ** 2, uy * uz * (1 - ca) - ux * sa],
                     [uz * ux * (1 - ca) - uy * sa, uz * uy * (1 - ca) + ux * sa, ca + (1 - ca) * uz ** 2]])
def ztransform_sph(p1, p2):
    """
    Determine spherical coordinates to transform P2 (tracking) into P1 (animation model)
    :param p1: Position of 2nd joint in animation model (world coordinates)
    :param p2: Position of 2nd joint in tracking (world coordinates)
    :return:
    """
    # normalize the coordinates

    p1 = p1 * (1 / norm(p1))
    p2 = p2 * (1 / norm(p2))

    p1_sph = get_spherical(p1)
    p2_sph = get_spherical(p2)

    p1 = np.expand_dims(p1, axis=-1)
    p2 = np.expand_dims(p2, axis=-1)


    phi_dif = p2_sph[2] - p1_sph[2]
    theta_dif = p2_sph[1] - p1_sph[1]


    if phi_dif >= 0 and theta_dif >= 0:
        phi_dif *= -1
    elif phi_dif < 0 and theta_dif >= 0:
        phi_dif *= -1
    elif phi_dif >= 0 and theta_dif < 0:
        phi_dif *= -1
        theta_dif *= -1
    else:
        phi_dif *= -1
        theta_dif *= -1

    # Rotate around z-axis
    r_z = rot_z(phi_dif)

    # Rotate p2
    p2_1 = r_z @ p2

    # Get vector cross product
    cross_theta = np.expand_dims(np.cross(p2_1.squeeze(), p1.squeeze()), axis=-1)
    cross_theta *= (1 / norm(cross_theta))

    rot_theta = rot_axis_angle(cross_theta, theta_dif)

    p2_2 = rot_theta @ p2_1

    return p1, p2, p2_1, p2_2, cross_theta, rot_theta @ r_z

def clear_spheres():
    for i in range(50):
        try:
            cmds.delete(f"Tracked_marker_{i}")
        except Exception:
            pass

def get_angle_2_vecs(vec1, vec2):

    vec1 = vec1.squeeze()
    vec2 = vec2.squeeze()
    return np.arccos(np.dot(vec1, vec2)/(norm(vec1)*norm(vec2)))

def find_roll(J, PT, PP):
    """
    Determine the roll needed to end up at rotated 2nd joint

    :param J: Tracked 2nd joint
    :param PT: Tracked 3rd joint for roll
    :param PP: Transformed 3rd joint of animation model to determine roll to PT
    :return:
    """

    J = J.squeeze()
    PT = PT.squeeze()
    PP = PP.squeeze()

    # Norm the vectors, otherwise determinant gets way too big for no reason
    J *= (1/norm(J))
    PT *= (1/norm(PT))
    PP *= (1/norm(PP))
    # 0.0005
    for angle in np.arange(0, 2 * np.pi, 0.0005):

        # Transform PP into PT
        PP_t = rot_axis_angle(np.expand_dims(J, axis=-1), angle) @ PP

        M = np.zeros((3, 3))
        M[:, 0] = PP_t
        M[:, 1] = PT
        M[:, 2] = J

        if np.abs(np.linalg.det(M)) < 1e-3:

            # Either its angle or angle + pi
            # Get the angle which leads to smaller angle in scalar product
            mirrored_PP_t = rot_axis_angle(np.expand_dims(J, axis=-1), angle + np.pi) @ PP

            scalar_angle_1 = get_angle_2_vecs(PT, PP_t)
            scalar_angle_2 = get_angle_2_vecs(PT, mirrored_PP_t)

            if scalar_angle_1 < scalar_angle_2:
                pass
            else:
                angle += np.pi

            return angle
            break

    return None


def create_M(R_w_l, t_w_l):

    M = np.zeros(shape=(16))


    for i in range(16):

        row, col = divmod(i, 4)

        if row <3:

            if col == 3:
                M[i] = 0
            else:
                M[i] = R_w_l[row][col]

        else:
            if col == 3:
                M[i] = 1
            else:
                M[i] = t_w_l[col]

    return M.tolist()

def get_world_orientation(name):
    """
    Get world to local rotation of the given node by name
    :param name:
    :return: R_w_l rotation matrix
    """

    rot = np.zeros((3, 3))

    abs_rot = np.array(p.xform(name, q=True, m=True, ws=True))
    rot[:, 0] = abs_rot[0:3]
    rot[:, 1] = abs_rot[4:7]
    rot[:, 2] = abs_rot[8:11]


    return rot

def solve_for_angle(a, b):

    if a == 0:
        if b >0:
            return -np.pi/2
        if b < 0:
            return np.pi/2

    alpha = np.arctan(-b/a)

    return float(alpha)

def get_factors_from_vecs(z,v,w):


    # Norm the vectors just in case
    v *= 1/norm(v)
    w *= 1 / norm(w)
    z *= 1 / norm(z)


    v1, v2, v3 = v
    w1, w2, w3 = w
    z1, z2, z3 = z

    # a is sin factor
    a = (-v2*w1-v1*w2)*z1*z2+(-v1*w3-v3*w1)*z1*z3+(-v3*w2-v2*w3)*z2*z3+(v2*w2+v3*w3)*z1**2+(v1*w1+v3*w3)*z2**2 +(v1*w1+v2*w2)*z3**2

    b = (v2*w3-v3*w2)*z1+(v3*w1-v1*w3)*z2+(v1*w2-v2*w1)*z3

    return a, b
def find_roll_advanced(x1t, x2t, x2_trans):


    # Norm the vectors for scalarproduct later one
    x1t *= 1/norm(x1t)
    x2t *= 1 / norm(x2t)
    x2_trans *= 1 / norm(x2_trans)


    a, b = get_factors_from_vecs(x1t, x2t, x2_trans)

    alpha = solve_for_angle(a, b)

    rot_mat_angle_1 = rot_axis_angle(x1t, alpha)
    rot_mat_angle_2 = rot_axis_angle(x1t, alpha + np.pi)

    x2_trans_rolled_1 = rot_mat_angle_1 @ x2_trans
    x2_trans_rolled_2 = rot_mat_angle_2 @ x2_trans

    sc_ang1 = get_angle_2_vecs(x2t, x2_trans_rolled_1)
    sc_ang2 = get_angle_2_vecs(x2t, x2_trans_rolled_2)

    rot_mat_angle = rot_mat_angle_1

    if sc_ang1 < sc_ang2:
        pass
    else:
        alpha += np.pi
        rot_mat_angle = rot_mat_angle_2


    return alpha, rot_mat_angle

def transform_sph_improved(x1, x1t):


    x1 *= 1 / norm(x1)
    x1t *= 1 / norm(x1t)

    # Get the angle of the vectors in between
    angle_x1_x1t = np.arctan2(norm(np.cross(x1, x1t)), np.dot(x1, x1t))


    cross_vec = np.cross(x1, x1t)
    cross_vec *= 1 / norm(cross_vec)

    rot_mat = rot_axis_angle(np.expand_dims(cross_vec, axis=-1), angle_x1_x1t)

    return rot_mat



def retrieve_rotation(j1_a_l, j2_a_l, j1_t_l, j2_t_l, order='xyz'):
    """

    :param j1_a_l:
    :param j2_a_l:
    :param j1_a_t:
    :param j2_a_t:
    :param order:
    :return:
    """

    start_time = time.time()


    j1_a_l = np.expand_dims(j1_a_l, axis=-1)
    j2_a_l = np.expand_dims(j2_a_l, axis=-1)
    j1_t_l = np.expand_dims(j1_t_l, axis=-1)
    j2_t_l = np.expand_dims(j2_t_l, axis=-1)


    # Get first two spherical angles in transformation
    _, _, _, _, _, transform = transform_sph(j1_t_l.squeeze(), j1_a_l.squeeze())

    # Transform j2_a_l to perfectly tracked one
    PP = transform @ j2_a_l

    angle, rot_mat = find_roll_advanced(j1_t_l, j2_t_l, PP)

    # Complete transform, R_w_l transform
    complete_transform = rot_mat @ transform

    print("--- %s seconds ---" % (time.time() - start_time))

    return complete_transform


def load_mocap(path, rot_world=True, joints_for_scaling_anim=(12, 13)):
    """

    :param path:
    :param init_rig:
    :param rot_world:
    :param joints_for_scaling_anim: Default scale by left elbow wrist distance
    :return:
    """

    print(f"Scale the tracking data by {joint_list[joints_for_scaling_anim[0]]} and "
          f"{joint_list[joints_for_scaling_anim[1]]} distance."
          f"\nThat corresponds to {joints_tracked[joints_for_scaling_anim[0]]} and "
          f"{joints_tracked[joints_for_scaling_anim[1]]} in the"
          f" tracking skeleton.")
    model_dist = np.linalg.norm(init_rig[0][joints_for_scaling_anim[0], :] - init_rig[0][joints_for_scaling_anim[1], :])

    poses_array = np.load(path, allow_pickle=True)[()]

    print("Poses shape: ", poses_array.shape)

    if rot_world:
        # Transformation
        rot_x_90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

        for pose_index in range(poses_array.shape[0]):
            pose = poses_array[pose_index, :, :]
            poses_array[pose_index] = (rot_x_90.T @ pose.T).T


    limb_distances = np.zeros(shape=(poses_array.shape[0]))
    for frame in range(poses_array.shape[0]):

        # Get the model dist, remove 1-indexing
        track_dist = np.linalg.norm(poses_array[frame, joints_tracked[joints_for_scaling_anim[0] - 1], :] -
                                    poses_array[frame, joints_tracked[joints_for_scaling_anim[1] - 1], :])

        limb_distances[frame] = track_dist

    mean_limb_in_cm = limb_distances.mean() / 10

    print("Mean tracked limb distance in cm: ", mean_limb_in_cm)
    print("Model limb distance in cm: ", model_dist)

    # Scene is in centimeters!
    # Scale poses by model and tracking deviation and convert array to mm

    model_track_scale = (model_dist/mean_limb_in_cm)

    poses_array *= model_track_scale * (1/10)

    return poses_array, model_track_scale



def plot_pose(poses, frame):

    # Get current pose
    pose = poses[frame, : ,:]


    # Delete all previous spheres in the scene
    nb_markers = pose.shape[0]

    names_spheres = []
    for i in range(nb_markers):
        #names_spheres.append(f"pSphere{i+1}")
        try:
            cmds.delete(f"pSphere{i+1}")
        except Exception:
            pass

    for i in range(nb_markers):
        #if i in [25, 30, 35]:
        # Indices are given by control list not the marker set defined
        if i>=0 and i in [24, 35, 36, 37]:
            # Draw for each keypoint a sphere
            cmds.polySphere(r=3, n=f'Tracked marker {i}')
            # Position it in world by tracked values
            t = pose[i, :]
            cmds.move(float(t[0]), float(t[1]), float(t[2]), a=True)





def get_local_transform_in_controller(transform, controller_index):



    # 1. Decompose the transform into axis and angle
    transform_scipy = R.from_matrix(transform)
    transform_as_vec = R.as_rotvec(transform_scipy)

    # 2. Get representation in controller
    abs_pos_pre_posing = np.array(p.xform(joint_list[controller_index], q=True, t=True, ws=True))
    axis_in_world = local_2_world(transform_as_vec, abs_pos_pre_posing, init_rig[1][controller_index])

    # Set this to the same as world coordinate system rotation ...
    controller_rot = np.eye(3)

    # Get controller rotation, position is the same as for the shjoint
    #print(control_list[controller_index])
    controller_rot = get_world_orientation(control_list[controller_index])
    #print(controller_rot)
    controller_rot = init_rig[1][controller_index]
    #print(controller_rot)
    controller_rot = init_rig[5][controller_index]
    #print(controller_rot)

    axis_in_controller = world_2_local(axis_in_world, abs_pos_pre_posing, controller_rot)

    # 3. Make the rotation in controller axis
    rot_controller = R.from_rotvec(axis_in_controller)

    # 4. Decompose into euler angles
    e_angles_controller = rot_controller.as_euler('xyz', degrees=True)

    return e_angles_controller

def pose_monkey(poses, model_track_scale, frame=0):

    r0_t = 0

    # Reset previous controller rotations to retrieve the same pse again
    for controller in non_used_controller_set + control_list:
        cmds.rotate(0, 0, 0, controller, a=True)
        #cmds.move(0, 0, 0, controller, r=True)

        if controller == "Monkey_MAYA2018:Monkey_l_Leg_FootIk_Ctrl":

            cmds.setAttr(controller+'.translateX', 0)
            cmds.setAttr(controller + '.translateY', 0)
            cmds.setAttr(controller + '.translateZ', 0)
        elif controller == "Monkey_MAYA2018:Monkey_r_Leg_FootIk_Ctrl":

            cmds.setAttr(controller+'.translateX', 0)
            cmds.setAttr(controller + '.translateY', 0)
            cmds.setAttr(controller + '.translateZ', 0)

    for index, controller in enumerate(control_list):



        if index == 0:


            # Get pelvis in animation
            j0_a = init_rig[0][0, :]

            # Get the three joints fixed to pelvis, LHip, RHip and BTail from init rig, dim (3,)
            j1_a = init_rig[0][1, :]  # Left Hip
            j2_a = init_rig[0][2, :]  # Right Hip
            j3_a = init_rig[0][-3, :]  # BTail

            # Get their corresponding rotation
            r0_a = init_rig[1][0]
            r1_a = init_rig[1][1]
            r2_a = init_rig[1][2]
            r3_a = init_rig[1][-3]

            # Get the tracked joints, dim (3,)
            t1_a = poses[frame, joints_tracked[1]-1, :]
            t2_a = poses[frame, joints_tracked[2]-1, :]
            t3_a = poses[frame, joints_tracked[-3]-1, :]

            # joint rotation if thats the same in world coordinates description.

            ## Get Pelvis via Left Hip
            t0_1 = get_world_non_tracked_point(j0_a, j1_a, t1_a, r1_a, j2_a, t2_a, j3_a, t3_a)

            ## Get Pelvis via Right Hip
            t0_2 = get_world_non_tracked_point(j0_a, j2_a, t2_a, r2_a, j1_a, t1_a, j3_a, t3_a)

            ## Get Pelvis via Btail
            t0_3_a = get_world_non_tracked_point(j0_a, j3_a, t3_a, r3_a, j1_a, t1_a, j2_a, t2_a)



            # Set the new world position
            obj = cmds.ls('Monkey_MAYA2018:Monkey_MAIN_Ctrl', long=True)


            # Move the main control according to offset to pelvis
            main_control_pos = t0_3_a-j0_a
            cmds.move(float(main_control_pos[0]), float(main_control_pos[1]), float(main_control_pos[2]),
                      obj, wd=True, ws=True, a=True)

            # Rotate Pelvis accordingly to rotation w.r.t. btail and lhip lets say, also because j1, here lhip
            # is used for spherical coordinates, use left hip for roll
            r0_t, r0_a_t = get_rotation_3_tracked_points(j0_a, t0_3_a, r0_a, j3_a, t3_a, j1_a, t1_a)


            # This is the Rotation from animation to tracking, as R_w_l
            # 1. Decompose it into axis and angle
            r0_a_t = R.from_matrix(r0_a_t)

            #print("Rotation vector ################")
            r0_a_t_as_vec = R.as_rotvec(r0_a_t)


            # 2. Get representation in controller
            # Get representation of point in world
            axis_in_world = local_2_world(r0_a_t_as_vec, t0_3_a, r0_a)
            # Keep the world rotation
            axis_in_controller = world_2_local(axis_in_world, t0_3_a, np.eye(3))


            # 3.
            rot_controller = R.from_rotvec(axis_in_controller)


            # 4. Decompose into euler angles
            e_angles_controller = rot_controller.as_euler('xyz', degrees=True)
            #print(e_angles_controller)
            e_angles = e_angles_controller#[::-1]


            # As it's already rotated in the animation model, only rotate the tracking rotation given in the angles
            cmds.rotate(e_angles[0], e_angles[1], e_angles[2], control_list[0], r=True)

            pelv_rot = get_world_orientation(joint_list[0])



        elif controller == "Monkey_MAYA2018:Monkey_tail_01_01_Ctrl":

            btail_index = -3
            mtail_index = -2

            new_pos, transform = pose_2_angles_get_transform(btail_index, mtail_index, frame, reverse=True)
            cmds.polySphere(r=2, n='New position tail')
            cmds.move(float(new_pos[0]), float(new_pos[1]), float(new_pos[2]))
            pose_2_angles_regular(btail_index, mtail_index, frame)

        elif controller == "Monkey_MAYA2018:Monkey_tail_01_08_Ctrl":

            ## 2 angle procedure
            mtail_index = -2
            etail_index = -1

            pose_2_angles_regular(mtail_index, etail_index, frame)


def create_animation(poses, control_list, model_track_scale):
    for i in range(0, poses.shape[0], 10):
        pose_monkey(poses, model_track_scale, frame=i)

        # Insert main_control in control_list

        # Iterate all controllers and set their values to the current posed ones
        for controller in ['Monkey_MAYA2018:Monkey_MAIN_Ctrl'] + control_list:

            if controller is not None:
                # obj = cmds.ls(controller)
                cmds.setKeyframe(controller, attribute='translateX', t=[f'{i}'])
                cmds.setKeyframe(controller, attribute='translateY', t=[f'{i}'])
                cmds.setKeyframe(controller, attribute='translateZ', t=[f'{i}'])
                cmds.setKeyframe(controller, attribute='rotateX', t=[f'{i}'])
                cmds.setKeyframe(controller, attribute='rotateY', t=[f'{i}'])
                cmds.setKeyframe(controller, attribute='rotateZ', t=[f'{i}'])


init_rig = 0

# change between 0 and 40
frame = 100
