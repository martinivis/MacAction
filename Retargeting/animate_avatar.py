"""
Base Script to configure avatar animation
"""
from ruamel.yaml import YAML
import os
import sys
sys.path.append(r"L:\OneDrive - UT Cloud\Desktop\Maya_Pycharm_Proj")
import utils
import numpy as np
import maya.cmds as cmds
from scipy.spatial.transform import Rotation as R
import pymel.core as p
import copy
from scipy import interpolate
from scipy import signal
from scipy.interpolate import CubicSpline
import time

class Animation_Rigger:
    def __init__(self, rig_path, mocap_path, individual=0, load_labels_only=False, cubic_interp=False, subs=20, s=6, k=2):

        self.rig_path = rig_path
        self.mocap_path = mocap_path

        self.individual = individual

        self.load_labels_only = load_labels_only
        self.labeled_frames = []


        self.model_track_scale = 0
        self.frame = 0

        [self.joint_list, self.control_list, self.non_used_controller_set, self.joints_tracked, self.labels] = \
            utils.read_retargeting_information(rigging_path)

        self.nb_markers = self.labels.__len__()

        # Initial rig of joints and controls
        # [joints_abs_pos, joints_abs_rot, joint_orientation_order, joint_orient, controls_abs_pos, controls_abs_rot,
        #    controls_orientation_order]
        self.init_rig = utils.read_init_rig(self.rig_path)

        self.alter_retarget_info()


        self.main_control = 'Monkey_MAYA2018:Monkey_MAIN_Ctrl'
        if individual == 1:
            self.main_control = 'Monkey_MAYA2019:Monkey_MAIN_Ctrl'


        self.load_mocap(apply_cubic_spline_interp=cubic_interp, subs=subs, s=s, k=k)



    def alter_retarget_info(self):

        if self.individual == 0:
            pass
        elif self.individual == 1:


            for list_ in [self.joint_list, self.control_list, self.non_used_controller_set]:
                for index, val in enumerate(list_):

                    if isinstance(val, str):
                        if "2018" in val:
                            list_[index] = val[:14] + "9" + val[15:]

            print(self.joint_list)

            for index, val in enumerate(self.joints_tracked):
                if val != 0:
                    self.joints_tracked[index] = val + self.labels.__len__()

            print(self.joints_tracked)
            print(self.control_list)
            print(self.non_used_controller_set)


    def load_mocap(self, rot_world=True, joints_for_scaling_anim=(21, 24), apply_med_filtering=False,
                   apply_cubic_spline_interp=False, subs=20,s=6,k=2):
        """

        :param path:
        :param init_rig:
        :param rot_world:
        :param joints_for_scaling_anim: Default scale by left elbow wrist distance
        :return:
        """


        print(f"Scale the tracking data by {self.joint_list[joints_for_scaling_anim[0]]} and "
              f"{self.joint_list[joints_for_scaling_anim[1]]} distance."
              f"\nThat corresponds to {self.joints_tracked[joints_for_scaling_anim[0]]} and "
              f"{self.joints_tracked[joints_for_scaling_anim[1]]} in the"
              f" tracking skeleton.")
        model_dist = np.linalg.norm(
            self.init_rig[0][joints_for_scaling_anim[0], :] - self.init_rig[0][joints_for_scaling_anim[1], :])


        if self.load_labels_only:
            poses_array = np.load(self.mocap_path, allow_pickle=True)[()]
            # Retrieve labeled frames
            for frame in range(poses_array.shape[0]):
                if not np.all(poses_array[frame, :, :] == -1):
                    self.labeled_frames.append(frame)

        else:
            poses_array = np.load(self.mocap_path, allow_pickle=True)[()]

            if apply_med_filtering:
                poses_array = self.med_filter(poses_array)
            if apply_cubic_spline_interp:
                print("CUBIC interpolation")
                poses_array = self.cubic_spline_interp(poses_array, s=s, k=k,subs=subs)

            self.labeled_frames = [x for x in range(poses_array.shape[0])]

        print("Poses shape: ", poses_array.shape)

        if rot_world:
            # Transformation
            rot_x_90 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

            for pose_index in range(poses_array.shape[0]):
                pose = poses_array[pose_index, :, :]
                poses_array[pose_index] = (rot_x_90.T @ pose.T).T

        limb_distances = np.zeros(shape=(len(self.labeled_frames)))
        for index, frame in enumerate(self.labeled_frames):

            track_dist = np.linalg.norm(poses_array[frame, self.joints_tracked[joints_for_scaling_anim[0]] - 1, :] -
                                        poses_array[frame, self.joints_tracked[joints_for_scaling_anim[1]] - 1, :])
            limb_distances[index] = track_dist

        mean_limb_in_cm = limb_distances.mean() / 10

        print("Mean tracked limb distance in cm: ", mean_limb_in_cm)
        print("Model limb distance in cm: ", model_dist)

        # Scene is in centimeters!
        # Scale poses by model and tracking deviation and convert array to cm

        model_track_scale = (model_dist / mean_limb_in_cm)

        poses_array *= model_track_scale * (1 / 10)
        self.poses = poses_array
        self.model_track_scale = model_track_scale

    def med_filter(self, poses, kernel_size=11):


        print("-------------Start filtering poses-------------")
        altered_poses = copy.deepcopy(poses)

        for m in range(altered_poses.shape[1]):
            for c in range(3):
                # Apply med_filter over time for coordinate of a specific keypoint
                altered_poses[:, m, c] = signal.medfilt(poses[:, m, c], kernel_size=kernel_size)

        return altered_poses

    def cubic_spline_interp(self, poses, s=6, k=2, subs=20, three_dim=True):


        print("Cubic interpolation used: ", subs)

        nb_frames = poses.shape[0]

        x = np.arange(0, nb_frames, subs)

        n, d = divmod(nb_frames, subs)

        if d == 0:
            end = nb_frames - subs + 1
        else:
            end = subs * n + 1

        altered_poses = -1 * np.ones(shape=(end, poses.shape[1], poses.shape[2]))

        x_t = np.arange(0, end)

        print("END point: ", end)
        # If extrapolate is False, the last frames will not be queried
        #x_t = np.arange(0, altered_poses.shape[0]-subs)
        #x = np.arange(0, altered_poses.shape[0], subs)

        print("S is ", s)
        print("K is ", k)

        if three_dim:

            for m in range(poses.shape[1]):

                # nb frames, 3
                marker_subs_time = poses[::subs, m, :]

                # k is degree, s is smoothing
                tck, u = interpolate.splprep([marker_subs_time[:, 0], marker_subs_time[:, 1], marker_subs_time[:, 2]],
                                             s=s, k=k, u=x)
                x_knots, y_knots, z_knots = interpolate.splev(tck[0], tck)
                # evaluates at given points
                x_fine, y_fine, z_fine = interpolate.splev(x_t, tck)

                altered_poses[:, m, 0] = x_fine
                altered_poses[:, m, 1] = y_fine
                altered_poses[:, m, 2] = z_fine

        else:

            for m in range(poses.shape[1]):
                for c in range(3):
                    # Subsample pose and query for normal time sequence
                    altered_poses[:, m, c] = CubicSpline(x, poses[::subs, m, c], extrapolate=False)(x_t)

        return altered_poses


    def reset_controllers(self):
        # Reset previous controller rotations to retrieve the same pse again
        for controller in self.non_used_controller_set + self.control_list + [self.main_control]:

            if controller:
                cmds.rotate(0, 0, 0, controller, a=True)

                if controller == self.main_control:
                    cmds.setAttr(controller + '.translateX', 0)
                    cmds.setAttr(controller + '.translateY', 0)
                    cmds.setAttr(controller + '.translateZ', 0)

                #l_Leg_FootIk_Ctrl
                if controller == self.control_list[51]:

                    cmds.setAttr(controller + '.translateX', 0)
                    cmds.setAttr(controller + '.translateY', 0)
                    cmds.setAttr(controller + '.translateZ', 0)
                # r_Leg_FootIk
                elif controller == self.control_list[56]:
                    cmds.setAttr(controller + '.translateX', 0)
                    cmds.setAttr(controller + '.translateY', 0)
                    cmds.setAttr(controller + '.translateZ', 0)
                #l_Leg_Knee_Ik
                elif controller == self.control_list[50]:
                    cmds.setAttr(controller + '.translateX', 0)
                    cmds.setAttr(controller + '.translateY', 0)
                    cmds.setAttr(controller + '.translateZ', 0)
                # r_Leg_Knee_Ik
                elif controller == self.control_list[55]:
                    cmds.setAttr(controller + '.translateX', 0)
                    cmds.setAttr(controller + '.translateY', 0)
                    cmds.setAttr(controller + '.translateZ', 0)
                # Spine_TopIk_Ctrl
                elif controller == self.control_list[9]:
                    cmds.setAttr(controller + '.translateX', 0)
                    cmds.setAttr(controller + '.translateY', 0)
                    cmds.setAttr(controller + '.translateZ', 0)

                #elif controller ==

                elif "Finger" in controller:
                    for i in [1, 3, 4]:
                        finger_control = controller[:33] + str(i) + controller[33 + 1:]
                        cmds.rotate(0, 0, 0, finger_control, a=True)


    def get_world_non_tracked_point_via_indices(self, indices):

        i_0, i_1, i_2, i_3 = indices
        j0_a = self.init_rig[0][i_0, :]
        j1_a = self.init_rig[0][i_1, :]
        j2_a = self.init_rig[0][i_2, :]
        j3_a = self.init_rig[0][i_3, :]

        r0_a = self.init_rig[1][i_0]
        r1_a = self.init_rig[1][i_1]

        tr_indices = [i_1, i_2, i_3]

        for tr_ind in tr_indices:
            if self.joints_tracked[tr_ind] == 0:
                raise ValueError("The defined index hasn't been tracked")

        # In tracking
        t1_a = self.poses[self.frame, self.joints_tracked[i_1] - 1, :]
        t2_a = self.poses[self.frame, self.joints_tracked[i_2] - 1, :]
        t3_a = self.poses[self.frame, self.joints_tracked[i_3] - 1, :]

        t0_1 = utils.get_world_non_tracked_point(j0_a, j1_a, t1_a, r1_a, j2_a, t2_a, j3_a, t3_a)

        return t0_1, r0_a


    def get_local_transform_in_controller(self, transform, controller_index, overwrite_controller_rot=False):

        # 1. Decompose the transform into axis and angle
        transform_scipy = R.from_matrix(transform)
        transform_as_vec = R.as_rotvec(transform_scipy)

        # 2. Get representation in controller
        controller = self.control_list[controller_index]
        abs_pos_pre_posing = np.array(p.xform(controller, q=True, t=True, ws=True))
        axis_in_world = utils.local_2_world(transform_as_vec, abs_pos_pre_posing, self.init_rig[1][controller_index])

        # Set this to the same as world coordinate system rotation ...
        controller_rot = np.eye(3)

        # Get controller rotation, position is the same as for the shjoint
        controller_rot = utils.get_world_orientation(self.control_list[controller_index])

        controller_rot = self.init_rig[5][controller_index]

        if overwrite_controller_rot:
            #print(controller_rot)
            controller_rot = np.eye(3)
            #print(self.control_list[controller_index])
            controller_rot = utils.get_world_orientation(self.control_list[controller_index])
            #print(overwrite_controller_rot)
        axis_in_controller = utils.world_2_local(axis_in_world, abs_pos_pre_posing, controller_rot)

        # 3. Make the rotation in controller axis
        rot_controller = R.from_rotvec(axis_in_controller)

        # 4. Decompose into euler angles
        e_angles_controller = rot_controller.as_euler('xyz', degrees=True)

        return e_angles_controller


    def get_rotation_3_indices(self, rot_indices, set_controller=True, set_tracking = [None, None, None],
                               overwrite_controller_rot=False, fix_local=[None, None]):
        """

        :param rot_indices:
        :param set_controller:
        :param set_tracking: To set specific estimated tracking points
        :return:
        """

        j1, j2, j3 = rot_indices

        # Can not be used if we are having a different rotation of the joint from the init rig
        # Works for pelvis of course and for
        j1_a = self.init_rig[0][j1, :]
        j2_a = self.init_rig[0][j2, :]
        j3_a = self.init_rig[0][j3, :]

        j1_a = np.array(p.xform(self.joint_list[j1], q=True, t=True, ws=True))
        j2_a = np.array(p.xform(self.joint_list[j2], q=True, t=True, ws=True))
        j3_a = np.array(p.xform(self.joint_list[j3], q=True, t=True, ws=True))

        #r1_a = self.init_rig[1][j1]
        #print(f"Init rig rotation ", r1_a)
        r1_a = utils.get_world_orientation(self.joint_list[j1])
        #print(f"Queried rotation ", r1_a)
        tr_points = []

        for index, tr_set in enumerate(set_tracking):
            if tr_set is not None:
                tr_points.append(set_tracking[index])
            else:
                tr_points.append(self.poses[self.frame, self.joints_tracked[rot_indices[index]] - 1, :])

        r0_t, r0_a_t = utils.get_rotation_3_tracked_points(j1_a, tr_points[0], r1_a, j2_a, tr_points[1],
                                                           j3_a, tr_points[2], fix_local=fix_local)

        if set_controller:

            euler_angles = self.get_local_transform_in_controller(r0_a_t, j1, overwrite_controller_rot=overwrite_controller_rot)
            cmds.rotate(euler_angles[0], euler_angles[1], euler_angles[2], self.control_list[j1], r=True)
        else:
            return r0_a_t

    def pose_2_angles_regular(self, rot_indices, set_tracking=[None, None], controller=None, joint_names=[],
                              overwrite_joint_rotation=False):


        j1_index, j2_index = rot_indices

        # Get data, first joint
        joint_name = self.joint_list[j1_index]
        joint_name2 = self.joint_list[j2_index]

        if joint_names:
            #print("Set joint names manually")
            joint_name = joint_names[0]
            joint_name2 = joint_names[1]


        j1_abs = np.array(p.xform(joint_name, q=True, t=True, ws=True))
        j1_rot = utils.get_world_orientation(joint_name)

        if overwrite_joint_rotation:
            j1_rot = np.eye(3)

        tr_points = []

        for index, tr_set in enumerate(set_tracking):
            if tr_set is not None:
                tr_points.append(set_tracking[index])
            else:
                tr_points.append(self.poses[self.frame, self.joints_tracked[rot_indices[index]] - 1, :])

        # Get data, second joint
        j2_abs = np.array(p.xform(joint_name2, q=True, t=True, ws=True))

        transform = utils.get_rotation_2_tracked_points(j1_abs, tr_points[0], j1_rot, j2_abs, tr_points[1])
        if controller is not None:
            euler_angles = self.get_local_transform_in_controller(transform, j1_index, controller=controller)
        else:
            euler_angles = self.get_local_transform_in_controller(transform, j1_index)
        # Change to a different controller than joint list related controller
        if controller is not None:
            cmds.rotate(euler_angles[0], euler_angles[1], euler_angles[2], controller, r=True)
        else:
            cmds.rotate(euler_angles[0], euler_angles[1], euler_angles[2], self.control_list[j1_index], r=True)

        return euler_angles

    def pose_2_angles_get_transform(self, j1_index, j2_index, reverse=False, verbose=False, shift_pos=None):

        # Get data, first joint
        joint_name = self.joint_list[j1_index]

        if shift_pos is not None:
            j1_abs = shift_pos
        else:
            j1_abs = np.array(p.xform(joint_name, q=True, t=True, ws=True))

        j1_rot = utils.get_world_orientation(joint_name)
        j1_t = self.poses[self.frame, self.joints_tracked[j1_index] - 1, :]

        # Get data, second joint
        joint_name = self.joint_list[j2_index]
        j2_abs = np.array(p.xform(joint_name, q=True, t=True, ws=True))
        j2_t = self.poses[self.frame, self.joints_tracked[j2_index] - 1, :]

        if verbose:

            print("j1_t", j1_t)
            print("j2_t", j2_t)

            print(j1_index)
            print(self.joints_tracked)
            print(self.joints_tracked[j1_index])
            print(self.joints_tracked[j1_index]-1)


        if reverse:
            p1_2, transform = utils.get_rotation_2_tracked_points(j1_abs, j1_t, j1_rot, j2_abs, j2_t, reverse=reverse)
            # Transform into world
            p1_2_world = utils.local_2_world(p1_2.squeeze(), j1_abs, j1_rot)
            return p1_2_world, transform

        else:
            transform = utils.get_rotation_2_tracked_points(j1_abs, j1_t, j1_rot, j2_abs, j2_t)

            return transform

    def get_rotation_3_regular(self, rot_indices):
        """
        Basic transform estimation on 3 tracked points in initial pose and tracked pose
        :param rot_indices:
        :return:
        """

        j1_index, j2_index, j3_index = rot_indices

        j1_a = self.init_rig[0][j1_index, :]
        j2_a = self.init_rig[0][j2_index, :]
        j3_a = self.init_rig[0][j3_index, :]

        r1_a = self.init_rig[1][j1_index]

        # In tracking
        t1_a = self.poses[self.frame, self.joints_tracked[j1_index] - 1, :]
        t2_a = self.poses[self.frame, self.joints_tracked[j2_index] - 1, :]
        t3_a = self.poses[self.frame, self.joints_tracked[j3_index] - 1, :]

        r0_t, r0_a_t = utils.get_rotation_3_tracked_points(j1_a, t1_a, r1_a, j2_a, t2_a, j3_a, t3_a)

        return r0_a_t


    def arm_posing(self, shoulder_jnt_index, reduce_to_2_fix_local=False):

        sh_surf_index = shoulder_jnt_index + 1
        out_el_index = shoulder_jnt_index + 3
        in_el_index = shoulder_jnt_index + 4

        el_jnt_index = shoulder_jnt_index + 2
        out_wr_index = shoulder_jnt_index + 6
        in_wr_index = shoulder_jnt_index + 7

        wr_jnt_index = shoulder_jnt_index + 5
        meta_carp_index = shoulder_jnt_index + 9

        m_fing_jnt_index = shoulder_jnt_index + 8
        mid_tip_surface_index = shoulder_jnt_index + 11

        thumb_jnt_index = shoulder_jnt_index + 12


        indices = [shoulder_jnt_index, sh_surf_index, out_el_index, in_el_index]



        tr_l_shoul, _ = self.get_world_non_tracked_point_via_indices(indices)

        # Make the rotation
        rot_indices = [shoulder_jnt_index, out_el_index, in_el_index]


        if reduce_to_2_fix_local:
            self.get_rotation_3_indices(rot_indices, set_tracking=[tr_l_shoul, None, np.array([10, 0, 0])],
                                        fix_local=[None, np.array([-1, 0, 0], dtype=np.float64)],
                                        overwrite_controller_rot=False, set_controller=True)
        else:
            self.get_rotation_3_indices(rot_indices, set_tracking=[tr_l_shoul, None, None],
                                    overwrite_controller_rot=False, set_controller=True)



        t1_a = self.poses[self.frame, self.joints_tracked[out_el_index] - 1, :]
        t2_a = self.poses[self.frame, self.joints_tracked[in_el_index] - 1, :]
        t0_3_a = np.mean(np.vstack((t1_a, t2_a)), axis=0)

        # Make the rotation
        rot_indices = [el_jnt_index, out_wr_index, in_wr_index]
        #for ind in rot_indices:
        #    print(self.joint_list[ind])

        if reduce_to_2_fix_local:
            self.get_rotation_3_indices(rot_indices, set_tracking=[t0_3_a, None, np.array([10, 0, 0])],
                                        fix_local=[None, np.array([-1, 0, 0], dtype=np.float64)],
                                        overwrite_controller_rot=False, set_controller=True)
        else:
            self.get_rotation_3_indices(rot_indices, set_tracking=[t0_3_a, None, None],
                                        overwrite_controller_rot=False, set_controller=True)
        # Wrist posing, use 3 angles with

        indices = [wr_jnt_index, out_wr_index, meta_carp_index, in_wr_index]

        #for ind in indices:
        #    print(self.joint_list[ind])

        wrist_joint_estimate, _ = self.get_world_non_tracked_point_via_indices(indices)


        # Pose now with 3 angles
        rot_indices = [wr_jnt_index, meta_carp_index, out_wr_index]

        if reduce_to_2_fix_local:
            self.get_rotation_3_indices(rot_indices, set_tracking=[wrist_joint_estimate, None, np.array([10, 0, 0])],
                                        fix_local=[None, np.array([-1, 0, 0], dtype=np.float64)],
                                        overwrite_controller_rot=False, set_controller=True)

        else:
            self.get_rotation_3_indices(rot_indices, set_tracking=[wrist_joint_estimate, None, None],
                                        overwrite_controller_rot=False, set_controller=True)

        indices = [m_fing_jnt_index, meta_carp_index, in_wr_index, out_wr_index]

        middle_01_joint_estimate, _ = self.get_world_non_tracked_point_via_indices(indices)


        angles_m_finger = self.pose_2_angles_regular([m_fing_jnt_index, mid_tip_surface_index],
                                                     set_tracking=[middle_01_joint_estimate, None])

        for i in [1, 3, 4]:
            finger_control = copy.deepcopy(self.control_list[m_fing_jnt_index])
            finger_control = finger_control[:33] + str(i) + finger_control[33 + 1:]

            #print(finger_control)
            cmds.rotate(angles_m_finger[0], angles_m_finger[1], angles_m_finger[2], finger_control, r=True)


        indices = [thumb_jnt_index, in_wr_index, meta_carp_index, out_wr_index]


        thumb_tr_estimate, _ = self.get_world_non_tracked_point_via_indices(indices)

        self.pose_2_angles_regular([thumb_jnt_index, 34], set_tracking=[thumb_tr_estimate, None])



    def pose_leg(self, knee_indx, hip_indx):


        # Left_hip_joint
        l_h = 1
        # Right_hip_joint
        r_h = 3

        l_h_w_posed = np.array(p.xform(self.joint_list[l_h], q=True, t=True, ws=True))

        r_h_w_posed = np.array(p.xform(self.joint_list[r_h], q=True, t=True, ws=True))


        #print(l_h_w_posed)

        diff_vec = r_h_w_posed - l_h_w_posed

        t = 0.3
        # 0.3 is go to
        l_h_w_posed_star = l_h_w_posed - diff_vec * t
        r_h_w_posed_star = r_h_w_posed + diff_vec * t




        knee_jnt_index = knee_indx
        ankle_jnt_index = knee_jnt_index + 1
        foot_tip_index = knee_jnt_index + 3
        foot_big_toe_index = knee_jnt_index + 4
        hip_jnt_index = hip_indx


        if hip_indx == 2:
            shifted_hip_joint = l_h_w_posed_star
        else:
            shifted_hip_joint = r_h_w_posed_star


        p1_2_world, transform = self.pose_2_angles_get_transform(hip_jnt_index, knee_jnt_index,
                                                                 reverse=True, verbose=False, shift_pos=shifted_hip_joint)




        # Rotated knee position according to tracking
        j1_abs = p1_2_world
        j1_rot = utils.get_world_orientation(self.joint_list[knee_jnt_index])
        j1_t = self.poses[self.frame, self.joints_tracked[knee_jnt_index] - 1, :]

        # Get ankle data
        j3_index = ankle_jnt_index
        joint_name = self.joint_list[j3_index]
        j2_abs = np.array(p.xform(joint_name, q=True, t=True, ws=True))
        j2_t = self.poses[self.frame, self.joints_tracked[j3_index] - 1, :]

        lhip_orientation = utils.get_world_orientation(self.joint_list[hip_jnt_index])
        # lhip_orientation_transformed = transform @ lhip_orientation
        lhip_orientation_transformed = np.eye(3)  # lhip_orientation # @ transform.T

        knee_joint_orient = self.init_rig[3][knee_jnt_index, :]
        knee_relation = R.from_euler('xyz', knee_joint_orient, degrees=True)
        knee_orientation_transformed = lhip_orientation_transformed @ knee_relation.as_matrix().T

        # Get local vector of ankle in posed knee of init rig
        knee_t_0 = self.init_rig[0][knee_jnt_index, :]
        knee_r_0 = self.init_rig[1][knee_jnt_index]
        ankle_t_0 = self.init_rig[0][j3_index]
        local_ankle = utils.world_2_local(ankle_t_0, knee_t_0, knee_r_0)
        # Use the transformed knee orientation and position to get the ankle position of the non transformed part
        ankle_only_knee_rot = utils.local_2_world(local_ankle, p1_2_world, knee_orientation_transformed)


        p1_2, transform = utils.get_rotation_2_tracked_points(j1_abs, j1_t, j1_rot, ankle_only_knee_rot, j2_t,
                                                              reverse=True)
        # Use init rig
        # Transform into world
        p1_2_world_ankle = utils.local_2_world(p1_2.squeeze(), j1_abs, j1_rot)


        # Before Knee pose the rotation of the foot because this would not cause the pivot to dislocate from the joint
        j1_index = ankle_jnt_index
        j2_index = foot_tip_index  # toe vertex
        j3_index = foot_big_toe_index  # bigtoe vertex

        # pose_3_angles_regular(j1_index, j2_index, j3_index, frame)
        #self.get_rotation_3_regular([j1_index, j2_index, j3_index])
        # pose_2_angles_regular(j1_index, j2_index, frame)
        self.get_rotation_3_indices(rot_indices=[j1_index, j2_index, j3_index])

        # Set the new world position of the ankle
        obj = cmds.ls(self.control_list[j1_index], long=True)

        pivs = cmds.xform(self.control_list[j1_index], q=True, piv=True)[:3]
        cmds.move(float(p1_2_world_ankle[0] - pivs[0]), float(p1_2_world_ankle[1] - pivs[1]),
                  float(p1_2_world_ankle[2] - pivs[2]),
                  obj, wd=True, ws=True, a=True)

        obj = cmds.ls(self.control_list[knee_jnt_index], long=True)
        cmds.move(float(p1_2_world[0]), float(p1_2_world[1]), float(p1_2_world[2]),
                  obj, wd=True, ws=True, a=True)
        """
        """

    def pose_frame(self, frame):

        self.reset_controllers()
        self.frame = frame


        for index, controller in enumerate(self.control_list):

            if index == 0:

                ## Get Pelvis via Btail, and surface points
                indices = [0, -15, 2, 4]
                t0_3_a, _ = self.get_world_non_tracked_point_via_indices(indices)

                t1_a = self.poses[self.frame, self.joints_tracked[2] - 1, :]
                t2_a = self.poses[self.frame, self.joints_tracked[4] - 1, :]
                #print(t1_a)
                #print(t2_a)
                t0_3_a = np.mean(np.vstack((t1_a, t2_a)), axis=0)

                ## Set the new world position
                obj = cmds.ls(self.main_control, long=True)

                main_control_pos = t0_3_a - self.init_rig[0][0, :]
                cmds.move(float(main_control_pos[0]), float(main_control_pos[1]), float(main_control_pos[2]),
                          obj, wd=True, ws=True, a=True)

                ## Get rotation 3 tracked points
                # Get the rotation via btail and surface point

                #print(t0_3_a)
                self.get_rotation_3_indices([0, -15, 2], set_tracking=[t0_3_a, None, None])

            elif index == 5:
                # MBack, does have some kinematics that cause the rotation to not be exactly like it is calculated
                #print(self.joint_list[index])
                self.pose_2_angles_regular([5, 7], set_tracking=[np.array(p.xform(self.joint_list[index], q=True, t=True, ws=True)), None])




            elif index == 7:
                # Middle Back control
                # Pose in relation to vertex
                self.pose_2_angles_regular([index, index + 3])

            elif index == 9:
                # spine top ik

                #
                rot_indices = [8, 19, 34]
                rot_indices = [10, 21, 36]

                #for ind in rot_indices:
                #    print(self.joint_list[ind])

                # Get rotation of vertex in tracking
                transform = self.get_rotation_3_regular(rot_indices)

                # Get the spine top ik in world and then transform into local untransformed
                # Neck in animation
                j2 = self.init_rig[0][9, :]
                # Position of vertex in init pose
                j1 = self.init_rig[0][10, :]
                # Rotation of vertex in init pose
                r1 = self.init_rig[1][10]

                # TopIK in neck vertex in initial pose
                j2_a_j1 = utils.world_2_local(j2, j1, r1)

                # Transform the position with the transformation found, can be directly applied?
                neck_t = transform @ j2_a_j1

                # Query new world position of vertex
                j1_n = np.array(p.xform(self.joint_list[10], q=True, t=True, ws=True))


                m_spine_init_w = self.init_rig[0][7, :]
                m_spine_init_w_r = self.init_rig[1][7, :]
                j1_in_m_spine = utils.world_2_local(j1, m_spine_init_w, m_spine_init_w_r)

                m_spine_w = np.array(p.xform(self.joint_list[7], q=True, t=True, ws=True))
                m_spine_r_w = utils.get_world_orientation(self.joint_list[7])

                j1_n = utils.local_2_world(j1_in_m_spine, m_spine_w, m_spine_r_w)



                # Get world position of transformed top_ik with moved neck vertex with initial rotation, no change in vertex rotation basically
                neck_t_w = utils.local_2_world(neck_t, j1_n, r1)


                #print(self.control_list[index])
                # Move the controller to the new position
                obj = cmds.ls(self.control_list[index], long=True)
                cmds.move(float(neck_t_w[0]), float(neck_t_w[1]), float(neck_t_w[2]),
                          obj, wd=True, ws=True, a=True)


                #########################


                num_true_pts = 5

                j1_a = np.array(p.xform(self.joint_list[5], q=True, t=True, ws=True))
                j2_a = np.array(p.xform(self.joint_list[7], q=True, t=True, ws=True))
                j3_a = np.array(p.xform(self.joint_list[9], q=True, t=True, ws=True))


                x_s = np.array([j1_a[0], j2_a[0], j3_a[0]])
                y_s = np.array([j1_a[1], j2_a[1], j3_a[1]])
                z_s = np.array([j1_a[2], j2_a[2], j3_a[2]])

                # s is some smoothing factor, finds the representation with splines
                # u indicates the position of the knot in the spine x domain
                tck, u = interpolate.splprep([x_s, y_s, z_s], s=2, k=2, u=[0, 1 / 2, 1])

                x_knots, y_knots, z_knots = interpolate.splev(tck[0], tck)
                u_fine = np.linspace(0, 1, num_true_pts)
                # evaluates at given points
                x_fine, y_fine, z_fine = interpolate.splev(u_fine, tck)

                for t_index in range(0, 4):
                    j_index = 5 + t_index # 5 is the first spine joint

                    j1_t = np.array([x_fine[t_index], y_fine[t_index], z_fine[t_index]])
                    j2_t = np.array([x_fine[t_index + 1], y_fine[t_index + 1], z_fine[t_index + 1]])

                    self.pose_2_angles_regular([j_index, j_index + 1], set_tracking=[j1_t, j2_t])


                ##########################

                j2 = self.init_rig[0][21, :]

                # TopIK in neck vertex in initial pose
                j2_a_j1 = utils.world_2_local(j2, j1, r1)

                # Transform the position with the transformation found, can be directly applied?
                l_shoulder_transformed = transform @ j2_a_j1

                # Get world position of transformed top_ik with moved neck vertex with initial rotation
                l_shoulder_t_w = utils.local_2_world(l_shoulder_transformed, j1_n, r1)


                rot_indices = [7, 19, 8]
                rot_indices = [9, 21, 10]
                self.get_rotation_3_indices(rot_indices, set_tracking=[neck_t_w, l_shoulder_t_w, j1_n])

            elif index == 11:

                # Top Neck posing.

                indices = [9, 13, 15, 11]
                indices = [11, 15, 17, 13]
                #for ind in indices:
                #    print(self.joint_list[ind])
                tr_top_neck, _ = self.get_world_non_tracked_point_via_indices(indices)
                # The problem is not the initial rotation
                rot_indices = [9, 11, 13]
                rot_indices = [11, 13, 15]
                self.get_rotation_3_indices(rot_indices, set_tracking=[tr_top_neck, None, None],
                                            overwrite_controller_rot=False)

            elif index == 18:

                # Jaw joint

                # surface is 17

                # jaw joint is not tracked so get it via non tracked points.

                indices = [16, 11, 13, 15]
                indices = [18, 13, 15, 17]
                #for ind in indices:
                #    print(self.joint_list[ind])

                jaw_joint_tr, _ = self.get_world_non_tracked_point_via_indices(indices)


            elif index == 20:
                self.arm_posing(index)
            elif index == 35:
                self.arm_posing(index)
            elif index == 50:
                # Left leg
                self.pose_leg(index, 2)

            elif index == 55:
                # Right leg
                self.pose_leg(index, 4)

            elif index == 60:

                # Create spline interpolation and pose every joint
                # Get the tracking data

                btail_index = 60
                etail_index = 74

                # Right side does not need -1, because of inclusive slicing
                x_tail = self.poses[self.frame, self.joints_tracked[btail_index] - 1:self.joints_tracked[etail_index], 0]
                y_tail = self.poses[self.frame, self.joints_tracked[btail_index] - 1:self.joints_tracked[etail_index], 1]
                z_tail = self.poses[self.frame, self.joints_tracked[btail_index] - 1:self.joints_tracked[etail_index], 2]



                num_true_pts = 15

                # s is some smoothing factor, finds the representation with splines
                # u indicates the position of the knot in the spine x domain
                tck, u = interpolate.splprep([x_tail, y_tail, z_tail], s=2, k=2, u=[0, 1/2, 1])

                x_knots, y_knots, z_knots = interpolate.splev(tck[0], tck)
                u_fine = np.linspace(0, 1, num_true_pts)
                # evaluates at given points
                x_fine, y_fine, z_fine = interpolate.splev(u_fine, tck)

                for t_index in range(0, 14):

                    j_index = index + t_index

                    j1_t = np.array([x_fine[t_index], y_fine[t_index], z_fine[t_index]])
                    j2_t = np.array([x_fine[t_index+1], y_fine[t_index+1], z_fine[t_index+1]])

                    self.pose_2_angles_regular([j_index, j_index+1], set_tracking=[j1_t, j2_t])


    def plot_pose(self):

        pose = self.poses[self.frame, :, :]

        for i in range(self.nb_markers):
            try:
                string = self.labels[i].replace(' ', '_')
                cmds.delete(f'T_{string}')
            except Exception:
                pass

        for i in range(self.nb_markers):
            # if i in [25, 30, 35]:
            # Indices are given by control list not the marker set defined
            if i >= 0 and i in [29, 30, 31]:
                # Draw for each keypoint a sphere
                cmds.polySphere(r=3, n=f'T_{self.labels[i]}')
                # Position it in world by tracked values
                t = pose[i + self.individual*self.nb_markers, :]
                cmds.move(float(t[0]), float(t[1]), float(t[2]), a=True)

    def create_animation(self, start=0, end=None, step_size=1, shift=200):


        self.poses = self.poses[start:end, :, :]

        frames_for_animation = [x for x in range(0, self.poses.shape[0], step_size)]

        if self.load_labels_only:
            frames_for_animation = self.labeled_frames
            print("Frames for animation: ", frames_for_animation)

        for i in frames_for_animation:
            print(f"--------------- Posing frame {i+start} ---------------")

            start_time = time.time()
            self.pose_frame(i)


            t = i + start

            for controller in [self.main_control] + self.control_list:
                #print(controller)
                if controller:
                    # obj = cmds.ls(controller)
                    cmds.setKeyframe(controller, attribute='translateX', t=[f'{t}'])
                    cmds.setKeyframe(controller, attribute='translateY', t=[f'{t}'])
                    cmds.setKeyframe(controller, attribute='translateZ', t=[f'{t}'])
                    cmds.setKeyframe(controller, attribute='rotateX', t=[f'{t}'])
                    cmds.setKeyframe(controller, attribute='rotateY', t=[f'{t}'])
                    cmds.setKeyframe(controller, attribute='rotateZ', t=[f'{t}'])

                    if "Finger" in controller:
                        for f_ind in [1, 3, 4]:
                            finger_control = controller[:33] + str(f_ind) + controller[33 + 1:]
                            cmds.setKeyframe(finger_control, attribute='rotateX', t=[f'{t}'])
                            cmds.setKeyframe(finger_control, attribute='rotateY', t=[f'{t}'])
                            cmds.setKeyframe(finger_control, attribute='rotateZ', t=[f'{t}'])

            print("--- %s seconds ---" % (time.time() - start_time))

rigging_path = r"L:\OneDrive - UT Cloud\Desktop\Maya_Pycharm_Proj"
# Fear action used for rufin, interp = 20
mocap_path = r"E:\Macaques\S1\Capture\Hyde\Fearful_Subm\1\processed\147630\poses_over_time_147630_0_True_True.npy"
time_smooth = 15
cubic_interp = False


#Whole seq
subs = 20
s = 6
k = 1 # 3
start = 0
end = 191#191

step_size = 1

anim_rig = Animation_Rigger(rig_path=rigging_path, mocap_path=mocap_path, individual=0, load_labels_only=False,
                            cubic_interp=cubic_interp, subs=subs, s=s, k=k)

anim_rig.reset_controllers()


