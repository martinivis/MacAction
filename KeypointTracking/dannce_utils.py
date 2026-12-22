
import os
from scipy.io import loadmat, savemat
import numpy as np
import cv2
from os.path import join
from camera import System
from scipy import interpolate
import shutil, errno
from ruamel.yaml import YAML

def copyanything(src, dst):
    try:
        shutil.copytree(src, dst)
    except OSError as exc: # python >2.5
        if exc.errno in (errno.ENOTDIR, errno.EINVAL):
            shutil.copy(src, dst)
        else: raise



def copy_videos(map_list, path_to_proj, vid_proc_paths, no_copy=False, vid_format='.avi'):
    ## Copy videos and change extension

    frame_starts = [0]

    for index, vid_proc_path in enumerate(vid_proc_paths):

        # Load the nb of frames of that video, if avi or mp4, this includes directories still...
        files = [f for f in os.listdir(vid_proc_path) if vid_format in f]


        vid = cv2.VideoCapture(join(vid_proc_path, files[0]))
        nb_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_starts.append(nb_frames)

        frame_starts_as_np = int(np.array(frame_starts[:index+1]).sum())

        if not no_copy:

            for f in files:
                for c_index, cam in enumerate(map_list):

                    if f"cam{cam}" in f:
                        copyanything(join(vid_proc_path, f),
                                     join(join(path_to_proj, "videos"),
                                          rf"Camera{c_index+1}\{frame_starts_as_np}.mp4"))
                    if f"{cam}" in f:
                        copyanything(join(vid_proc_path, f),
                                     join(join(path_to_proj, "videos"),
                                          rf"Camera{c_index + 1}\{frame_starts_as_np}.mp4"))

    return frame_starts

def check_min_vol_dim(sys, vol_size):
    for ind in range(sys.nb_individuals):
        max_axis_frames = np.zeros(shape=(len(sys.frames_labeled_indices), 3))

        for index, frame in enumerate(sys.frames_labeled_indices):

            # compute the biggest difference in each axis across

            markers_3d = sys.p3dt[index, :, :]

            dist_ = np.zeros(shape=(sys.nb_markers, sys.nb_markers, 3))

            for i in range(sys.nb_markers):
                for j in range(sys.nb_markers):
                    dist_[i, j, 0] = np.abs(
                        markers_3d[i + sys.nb_markers * ind, 0] - markers_3d[j + sys.nb_markers * ind, 0])
                    dist_[i, j, 1] = np.abs(
                        markers_3d[i + sys.nb_markers * ind, 1] - markers_3d[j + sys.nb_markers * ind, 1])
                    dist_[i, j, 2] = np.abs(
                        markers_3d[i + sys.nb_markers * ind, 2] - markers_3d[j + sys.nb_markers * ind, 2])


            max_x = np.max(dist_[:, :, 0])
            max_y = np.max(dist_[:, :, 1])
            max_z = np.max(dist_[:, :, 2])

            max_axis_frames[index, 0] = max_x
            max_axis_frames[index, 1] = max_y
            max_axis_frames[index, 2] = max_z

        # print(f"Minimum axis size should be more than the max of this array: ", max_axis_frames.max(axis=0))
        print(f"The maximum for ind {ind}: ", max_axis_frames.max())

        assert max_axis_frames.max() < vol_size

def alter_configuration(path_to_proj, tr_params, nb_markers, fly=False):

    vol_size, val_size, epochs, net_type, fine_tune_weights, batch_size, nb_cams = tr_params

    ## Alter config file
    ruamel_file = YAML()

    ruamel_file.boolean_representation = ['False', 'True']
    with open(join(path_to_proj, "dannce_macaque_config.yaml"), "r") as f:
        yaml_file = ruamel_file.load(f)

    yaml_file['n_layers_locked'] = 1
    yaml_file['new_n_channels_out'] = nb_markers
    yaml_file['vol_size'] = vol_size
    yaml_file['num_validation_per_exp'] = val_size
    yaml_file['epochs'] = epochs
    yaml_file['net_type'] = net_type
    yaml_file['dannce_finetune_weights'] = fine_tune_weights
    yaml_file['batch_size'] = batch_size

    if fly:
        yaml_file['mono'] = True

    with open(join(path_to_proj, "dannce_macaque_config.yaml"), "w") as f:
        ruamel_file.dump(yaml_file, f)


def pred_weights_io_yaml(path_to_proj, weights_path):
    file_name = "io.yaml"

    ## Alter config file
    ruamel_file = YAML()
    with open(join(path_to_proj, file_name), "r") as f:
        yaml_file = ruamel_file.load(f)

    yaml_file["dannce_predict_model"] = weights_path

    with open(join(path_to_proj, file_name), "w") as f:
        ruamel_file.dump(yaml_file, f)


def alter_io_yaml(path_to_proj, vid_proc_paths, nb_ind_list, fly=False):

    file_name = "io.yaml"

    ## Alter config file
    ruamel_file = YAML()
    ruamel_file.boolean_representation = ['False', 'True']

    with open(join(path_to_proj, file_name), "r") as f:
        yaml_file = ruamel_file.load(f)

    dict_list = []

    for i in range(len(vid_proc_paths)):
        for j in range(nb_ind_list[i]):

            string = 'label3d_dannce_' + str(i) + '_'+str(j)+'.mat'

            labels_dict = {'label3d_file': string}
            dict_list.append(labels_dict)


    yaml_file["exp"] = dict_list

    if fly:
        yaml_file["mono"] = True

    with open(join(path_to_proj, file_name), "w") as f:
        ruamel_file.dump(yaml_file, f)

def init_system_and_labels(calib_path, label_path, nb_markers, nb_individuals, calib_extension, PAN=False,
                           full_label_path=None, FLY=False):
    # Load Labels
    sys = System(calib_path=calib_path, skip_frames=40, calib_format='mp4')
    sys.vid_path = label_path
    sys.nb_markers = nb_markers
    sys.nb_individuals = nb_individuals

    if calib_extension == "toml":
        sys.read_cam_params_from_toml(base_path=calib_path)
    else:
        sys.read_cam_params(extension=calib_extension)
    sys.load_labels()

    if FLY and not PAN:
        sys.p3dt = np.load(join(full_label_path, "p3ds_t.npy"))
        sys.p3dt = sys.p3dt[sys.frames_labeled_indices, :, :]
        return sys

    if PAN:
        sys.p3dt = np.load(join(full_label_path, "p3ds_t.npy"))
        # Convert to mm and only use the labeled indices
        sys.p3dt = sys.p3dt[sys.frames_labeled_indices, :, :] * 10

        return sys
    else:
        sys.lift_labels(ransac=True)
        # Convert Poses to array
        sys.convert_poses_dict_to_array()

        return sys

def interpolate_coms(sys, ind, marker=28, PAN=False):
    ## Generate COM predictions as interpolation from the 3d labels
    # Marker 28 is MSpine marker
    # Knots is (nb_frames, 3)
    if not PAN:
        knots = sys.convert_poses_for_interpolation(marker=marker, ind=ind)
    else:
        knots = sys.p3dt[:, marker+ind*sys.nb_markers, :]
        #print(knots.shape)
        #knots = np.reshape(knots, shape=(sys.p3dt.shape[0], 3))
        #print(knots.shape)

    x = sys.frames_labeled_indices
    x_t = np.arange(sys.vid_length)
    tck, u = interpolate.splprep([knots[:, 0], knots[:, 1], knots[:, 2]],
                                 s=2, k=2, u=x)
    x_knots, y_knots, z_knots = interpolate.splev(tck[0], tck)
    # evaluates at given points
    x_fine, y_fine, z_fine = interpolate.splev(x_t, tck)

    return [x_fine, y_fine, z_fine]


def write_to_dannce(path_to_proj, l_dan, map_list, sys, interp, ind, v_index, frame_starts, nb_cams, PAN=False):
    # Alter the info in l_dan
    # Iterate over the cameras to be mapped and change the entries
    for c_index, key in enumerate(map_list):

        value = c_index + 1

        print(f"Processing Camera{value}")

        length_vids = np.array(frame_starts).sum()
        start = int(np.array(frame_starts[:v_index+1]).sum())

        #frame_identifier = np.expand_dims(np.arange(start, start + sys.vid_length, 1), axis=0)
        frame_identifier = np.expand_dims(np.arange(length_vids), axis=0)

        com_np = np.zeros(shape=(length_vids, 3))
        com_np[start:start+sys.vid_length, 0] = interp[0]
        com_np[start:start+sys.vid_length, 1] = interp[1]
        com_np[start:start+sys.vid_length, 2] = interp[2]


        l_dan['com'][0, 0][0] = com_np
        l_dan['com'][0, 0][1] = frame_identifier #np.expand_dims(np.arange(sys.vid_length), axis=0)

        ## CHANGING the label data for the cams
        # Create new format
        image_points_dannce = np.zeros(shape=(sys.frames_labeled_indices.__len__(), sys.nb_markers * 2))
        frames_labeled = np.expand_dims(sys.frames_labeled_indices + start, axis=0)

        for index, frame in enumerate(sys.frames_labeled_indices):
            image_points_dannce[index, :] = sys.labels[key][
                                            ind * sys.nb_markers:ind * sys.nb_markers + sys.nb_markers,
                                            :, frame].ravel()


        l_dan['labelData'][value - 1, 0][0, 0][0] = image_points_dannce


        l_dan['labelData'][value - 1, 0][0, 0][1] = sys.p3dt[:,
                                                    ind * sys.nb_markers:ind * sys.nb_markers + sys.nb_markers,
                                                    :].reshape(sys.frames_labeled_indices.__len__(),
                                                               sys.nb_markers * 3)
        l_dan['labelData'][value - 1, 0][0, 0][2] = frames_labeled #np.expand_dims(sys.frames_labeled_indices, axis=0)
        # Just put in the same, which assumes 1ms difference and thus 1000Hz
        l_dan['labelData'][value - 1, 0][0, 0][3] = frames_labeled #np.expand_dims(sys.frames_labeled_indices, axis=0)

        ## CHANGING the camera parameters

        # K transponiert
        l_dan['params'][value - 1][0][0, 0][0] = sys.sys_dict[key].K.T
        # rd
        l_dan['params'][value - 1][0][0, 0][1] = np.expand_dims(sys.sys_dict[key].d[np.array([0, 1, 4])], axis=0)
        # td
        l_dan['params'][value - 1][0][0, 0][2] = np.expand_dims(sys.sys_dict[key].d[np.array([2, 3])], axis=0)
        # R
        l_dan['params'][value - 1][0][0, 0][3] = sys.sys_dict[key].R.T

        if PAN:
            # conversion to mm
            l_dan['params'][value - 1][0][0, 0][4] = sys.sys_dict[key].t.T * 10
        else:
            # t
            l_dan['params'][value - 1][0][0, 0][4] = sys.sys_dict[key].t.T

        ## CHANGING the sync parameters

        # Big zero matrix of total nb of frames and nb keypoints * 2
        l_dan['sync'][value - 1][0][0, 0][0] = np.zeros(shape=(length_vids, sys.nb_markers * 2))
        # Big zero matrix of total nb of frames and nb keypoints * 3
        l_dan['sync'][value - 1][0][0, 0][1] = np.zeros(shape=(length_vids, sys.nb_markers * 3))
        # Transposed normal data frames of the whole sequence, 0-indexed
        l_dan['sync'][value - 1][0][0, 0][2] = frame_identifier # np.expand_dims(np.arange(sys.vid_length), axis=1)
        # Transposed sample IDs which here are the same, sampleIds 1-indexed +fps but set to 1000 so it is simply an offset
        l_dan['sync'][value - 1][0][0, 0][3] = frame_identifier # np.expand_dims(np.arange(sys.vid_length), axis=1)

    #l_dan['camnames'] = l_dan['camnames'][:, :nb_cams]
    #l_dan['params'] = l_dan['params'][:nb_cams, :]
    #l_dan['labelData'] = l_dan['labelData'][:nb_cams, :]
    #l_dan['sync'] = l_dan['sync'][:nb_cams, :]

    savemat(join(path_to_proj, f"label3d_dannce_{v_index}_{ind}.mat"), l_dan)

def create_vid_folders(path, dic):

    for index in range(dic.__len__()):
        os.mkdir(join(path, f"Camera{index+1}"))

def alter_camera_mapping(map_list, num_views):

    if len(map_list) % num_views == 0:
        num_reps = len(map_list) // num_views
        num_extra = 0
    else:
        num_reps = len(map_list) // num_views
        num_extra = len(map_list) % num_views

    new_map_list = []

    for rep in range(num_reps):
        for n_v in range(num_views):
            new_map_list.append(map_list[n_v])

    if num_extra:
        for extra in range(num_extra):
            new_map_list.append(map_list[extra])


    return new_map_list


def switch_to_mono_weights(path_to_project):


    path_to_weights = join(join(path_to_project, "DANNCE"), "weights")

    # Delete the weights that are there first
    weights_found = [x for x in os.listdir(path_to_weights) if 'hdf5' in x]
    os.remove(join(path_to_weights, weights_found[0]))

    # Copy weights from mono to folder up the hierarchy


    prev_loc = join(join(path_to_weights, "weights.rat.AVG.MONO"), "weights.rat.AVG.6cam.hdf5")
    new_loc = join(path_to_weights, "weights.rat.AVG.6cam.hdf5")
    os.rename(prev_loc, new_loc)



def export(map_list, path_to_proj, vid_proc_paths, full_label_paths, calib_paths, label_paths, nb_markers,
           nb_individuals_list, calib_extensions, tr_params, interp_marker, PAN = False, FLY=False, vid_format='avi'):


    # Copy blueprint
    example_path = r"D:\Repositories\DANNCE\dannce\demo\blueprint"

    if FLY:
        example_path = r"D:\Repositories\DANNCE\dannce\demo\blueprint_mono"


    copyanything(example_path, path_to_proj)

    # Load the labels mat
    l_dan = loadmat(join(example_path, "label3d_dannce.mat"))


    # Create video folders for map_dic
    create_vid_folders(join(path_to_proj, "videos"), map_list)

    #if len(map_list) > tr_params[-1]:
    map_list = alter_camera_mapping(map_list, tr_params[-1])

    print("Copying Videos")
    print(map_list)
    frame_starts = copy_videos(map_list, path_to_proj, vid_proc_paths, vid_format=vid_format)

    # also change the name of mat file

    for index, vid_proc_path in enumerate(vid_proc_paths):

        print("index", index)
        print(FLY)
        print(PAN)

        # Init system and labels
        sys_full = init_system_and_labels(calib_paths[index], full_label_paths[index], nb_markers,
                                     nb_individuals_list[index], calib_extensions[index], PAN, full_label_paths[index],
                                          FLY=FLY)

        sys_red = init_system_and_labels(calib_paths[index], label_paths[index], nb_markers,
                                     nb_individuals_list[index], calib_extensions[index], PAN, full_label_paths[index],
                                         FLY=FLY)

        for ind in range(sys_red.nb_individuals):

            # COMs via full labels
            #print(sys_full.frames_labeled_indices)
            interp = interpolate_coms(sys_full, ind, marker=interp_marker, PAN=PAN)

            write_to_dannce(path_to_proj, l_dan, map_list, sys_red, interp, ind, index, frame_starts, tr_params[-1])

            # Check if the labels exceed the defined vol size
            check_min_vol_dim(sys_red, vol_size=tr_params[0])


    # Alter the training configuration
    alter_configuration(path_to_proj, tr_params, nb_markers, fly=FLY)
    # Alter io config
    alter_io_yaml(path_to_proj, vid_proc_paths, nb_individuals_list, fly=FLY)
