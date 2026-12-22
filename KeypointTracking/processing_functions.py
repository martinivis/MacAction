"""
Script for processing DLC predictions

Predictions given from multi or single animal projects will be either combined first or used directly for triangulation
or post-processing using bundle adjustment and skeleton constraints.
"""
import pandas as pd
import numpy as np
from aniposelib.cameras import CameraGroup
from aniposelib.utils import load_pose2d_fnames
import os
from os.path import join
import copy
from ruamel.yaml import YAML
import csv

from camera import System


def get_best_snapshot(tr_dir, experiment):

    """

    :param tr_dir:
    :param experiment:
    :return:
    """

    experiment_folder_name = [x for x in os.listdir(tr_dir) if experiment in x][0]

    proj_path = join(tr_dir, experiment_folder_name)

    ruamel_file = YAML()
    with open(join(proj_path, "config.yaml"), "r") as f:
        yaml_file = ruamel_file.load(f)

    # Get snapshot index
    snap_index = yaml_file['snapshotindex']

    # Get corresponding training iteration
    eval_path = join(proj_path, 'evaluation-results')
    combined_path = join(eval_path, 'iteration-0')
    eval_list = []
    with open(join(combined_path, 'CombinedEvaluation-results.csv'), newline='') as csvfile:
        spamreader = csv.reader(csvfile, delimiter=' ', quotechar='|')
        for row in spamreader:
            eval_list.append(row)

    iters = []
    tr_errs = []
    te_errs = []

    no_val_data = False
    for row_index in range(eval_list[1:].__len__()):
        iters.append(float(eval_list[row_index + 1][0].split(',')[1]))
        tr_errs.append(float(eval_list[row_index + 1][0].split(',')[4]))
        #if nb_images >= min_img_thresh:
        try:
            te_errs.append(float(eval_list[row_index + 1][0].split(',')[5]))
        except:
            no_val_data=True

    # Get the best snapshotindex
    if no_val_data:
        snap_optimal = np.argmin(np.array(tr_errs))
    else:
        snap_optimal = np.argmin(np.array(te_errs))

    print(tr_errs)
    print(te_errs)

    snapshot = int(iters[snap_optimal])


    return snapshot

def get_iters_weights(tr_dir, experiment):

    """

    :param tr_dir:
    :param experiment:
    :return:
    """

    experiment_folder_name = [x for x in os.listdir(tr_dir) if experiment in x][0]

    proj_path = join(tr_dir, experiment_folder_name)

    path_to_shuffle = join(join(proj_path, "dlc-models"), "iteration-0")
    shuffle_folder = os.listdir(path_to_shuffle)[0]

    path_to_training = join(join(path_to_shuffle, shuffle_folder), "train")

    snapshot_files = [f for f in os.listdir(path_to_training) if 'meta' in f]

    assert snapshot_files.__len__() == 1

    snapshot = int(snapshot_files[0][9:-5])



    return snapshot


def process_predictions(path, condition, calib_path, nb_markers, marker_pairs, start=0, end=None,
                        ransac=True, ba=True, nb_individuals=1, snapshot=0, PAN=False, reduced_cams=None,
                        resize=2, anipose_opt_params = [], reducing_first_animal=False, FLY=False, seq_start=0, seq_end=None, filter_by_condition=True,
                        macbig=False):
    """
    Reads in predictions and saves them as .npy file
    :param path: Path to video predictions
    :param condition: Project name/condition
    :param calib_path: Path to calibration file as .toml
    :return:
    """

    old_path = copy.deepcopy(path)
    if reducing_first_animal:

        print("Reducing to first animal")

        if nb_individuals == 1:
            # add
            path = reduce_to_single_animal(path, snapshot, condition, seq_start=seq_start, seq_end=seq_end, nb_markers=nb_markers,
                                    nb_individuals=nb_individuals)
        else:
            path = reduce_to_single_animal(path, snapshot, condition, seq_start=seq_start, seq_end=seq_end,
                                           nb_markers=nb_markers,
                                           nb_individuals=nb_individuals, nb_individuals_result=nb_individuals)


        #old_path = path

    # Read in the calibration file
    cgroup = CameraGroup.load(calib_path)

    # Make the marker_pairs a list
    marker_pairs = list(marker_pairs)


    # If multi-animal extend the marker pairs
    if nb_individuals > 1:
        print("Extending marker pairs")
        for i in range(nb_individuals):
            if i == 0:
                pass
            else:
                new_marker_pairs = copy.deepcopy(marker_pairs)
                for index, pair in enumerate(new_marker_pairs):
                    p1, p2 = pair
                    new_marker_pairs[index] = (p1 + i * nb_markers, p2 + i * nb_markers)
                marker_pairs.extend(new_marker_pairs)

    # Creates the constraints for BA
    # converts them into lists
    constraints = []
    for m in marker_pairs:
        # make it 0-indexed
        constraints.append([m[0] - 1, m[1] - 1])
    print(constraints)
    if not ba:
        constraints = []


    if not anipose_opt_params:
        # Parameters for the optimization
        scale_smooth = 4 # Alpha to increase temporal loss
        scale_length = 2 # Alpha to increase fixed limb distance loss
        scale_length_weak = 0.5
        reproj_error_threshold = 15
        reproj_loss = 'soft_l1'
        n_deriv_smooth = 1
    else:
        scale_smooth, scale_length, scale_length_weak, reproj_error_threshold, reproj_loss, n_deriv_smooth \
            = anipose_opt_params



    print(path)

    # Get all the .h5 predictions for the condition
    h5_files = os.listdir(path)

    print(h5_files)

    # Filter out .h5
    h5_files = [x for x in h5_files if '.h5' in x]

    print(condition)
    # Filter condition

    if filter_by_condition:
        h5_files = [x for x in h5_files if condition in x]
        print(h5_files)

    # Filter out snapshot
    h5_files = [x for x in h5_files if str(snapshot) in x]


    cams_for_prediction = cgroup.get_names()




    reduced = False
    if reduced_cams is not None:
        cams_for_prediction = reduced_cams
        reduced = True


        print("Hello")

        h5_filtered_files = []
        # Filter cameras out of h5 files
        for cam_name in reduced_cams:
            for h5_file in h5_files:

                if PAN:
                    if cam_name in h5_file:
                        h5_filtered_files.append(h5_file)
                else:
                    if FLY:
                        if "Cam-" + cam_name in h5_file:
                            h5_filtered_files.append(h5_file)
                    else:
                        if "cam" + cam_name in h5_file:
                            h5_filtered_files.append(h5_file)
        h5_files = h5_filtered_files


    # Reduce the camera group to only the ones needed for prediction

    new_cams = []

    for pred_cam in cams_for_prediction:
        for index, camera in enumerate(cgroup.cameras):
            if camera.name == pred_cam:
                new_cams.append(camera)

    if reduced_cams is not None:
        cgroup.cameras = new_cams

        #if camera.name in reduced_cams:
        #    continue
        #else:
        #    cgroup.cameras.remove(camera)
            #somelist.remove(item)


    print(h5_files)
    print(cgroup.get_names())

    print(h5_files.__len__())
    print(cgroup.get_names().__len__())

    # Create the save_dir
    save_dir = join(old_path, f"{condition}")
    try:
        os.mkdir(save_dir)
    except:
        print(f"Snapshot folder already exists.")

    if h5_files.__len__() != cams_for_prediction.__len__():
        with open(join(save_dir, f"lost_preds_{reduced}.txt"), 'w') as w:
            w.write("Number cameras doesn't match number predictions")

        return 0


    # Load the predictions by dictionary
    fname_dict = {}
    cam_names = cgroup.get_names()
    for cam in cams_for_prediction:

        if PAN:
            h5_file = [x for x in h5_files if f"hd_{cam}" in x][0]
        else:
            if FLY:
                h5_file = [x for x in h5_files if f"Cam-{cam}" in x][0]
            else:

                if macbig:
                    h5_file = [x for x in h5_files if f"_{cam}DLC" in x][0]
                else:
                    h5_file = [x for x in h5_files if f"cam{cam}" in x][0]

        print("path to file: ", join(path, h5_file))
        fname_dict[cam] = os.path.join(path, h5_file)

    # Load predictions
    d = load_pose2d_fnames(fname_dict, cam_names=cams_for_prediction)
    score_threshold = 0
    n_cams, n_points, n_joints, _ = d['points'].shape




    print(d['points'].shape)

    # camera, frames, joints, 2
    points = d['points']
    points *= resize

    scores = d['scores']
    bodyparts = d['bodyparts']
    # remove points that are below threshold
    points[scores < score_threshold] = np.nan
    # stitch frames and joints together
    points_flat = points.reshape(n_cams, -1, 2)
    scores_flat = scores.reshape(n_cams, -1)




    assert points.shape[0] == len(cams_for_prediction), \
        "Invalid points shape, first dim should be equal to" \
        " number of cameras ({}), but shape is {}".format(
            len(cams_for_prediction), points.shape
        )

    n_cams, n_frames, n_joints, _ = points.shape
    # constraints = np.array(constraints)
    # constraints_weak = np.array(constraints_weak)

    points_shaped = points.reshape(n_cams, n_frames * n_joints, 2)

    # Triangulation saving paths
    save_file_name_points = join(save_dir, f"poses_tr_{ransac}_{condition}_{score_threshold}_{reduced}.npy")
    save_file_name_rep_errs = join(save_dir, f"rep_errors_tr_{ransac}_{condition}_{score_threshold}_{reduced}.npy")

    skip_triang = False
    if ba:

        # check for this condition
        if os.path.isfile(save_file_name_points):
            skip_triang = True

            p3ds = np.load(save_file_name_points)
            p3ds_flat = p3ds.reshape(n_points * n_joints, 3)

    if not skip_triang:

        if ransac:
            # Make a ransac
            if not macbig:
                p3ds, picked, p2ds, errors = cgroup.triangulate_ransac(points_shaped, progress=True)
                points = p2ds.reshape(points.shape)

            else:
                # Triangulate points by our own camera implementation
                # vis_m_dict is basically 2d coordinates of that camera

                CalibSys = System(calib_path)
                CalibSys.read_cam_params_from_toml(calib_path)


                p3ds = np.zeros(shape=(n_frames, n_joints, 3))

                min_nb_triang = 5
                # Don't take into account occlusion here
                for frame in range(n_frames):
                    for marker in range(nb_markers):
                        vis_m_dict = {}
                        for cam_index, cam in enumerate(cam_names):
                            vis_m_dict[cam] = points[cam_index, frame, marker, :]
                            marker_3d_pred, _, _, _, _ = CalibSys.lift_marker(vis_labels=vis_m_dict, min_nb_triang=min_nb_triang, max_nb_triang=min_nb_triang)
                            p3ds[frame, marker, :] = marker_3d_pred

        else:
            # Make a triangulate
            p3ds = cgroup.triangulate(points_shaped, progress=False)

        # Remap it
        p3ds = p3ds.reshape((n_frames, n_joints, 3))

        # Rep errors
        p3ds_flat = p3ds.reshape(n_points * n_joints, 3)
        reprojerr_flat = cgroup.reprojection_error(p3ds_flat, points_flat, mean=True)
        reprojerr = reprojerr_flat.reshape(n_points, n_joints)

        np.save(save_file_name_points, p3ds)
        np.save(save_file_name_rep_errs, reprojerr)

    if ba:
        # Make a bundle adjust on top
        c = np.isfinite(p3ds[:, :, 0])
        if np.sum(c) < 20:
            print("warning: not enough 3D points to run optimization")
            return p3ds

        # returns nxjx3 as output
        p3ds_optmized = cgroup.optim_points(points, p3ds, constraints=constraints,
                                                 scale_smooth=scale_smooth,
                                                 scale_length=scale_length, scale_length_weak=scale_length_weak,
                                                 reproj_error_threshold=reproj_error_threshold, reproj_loss=reproj_loss,
                                                 n_deriv_smooth=n_deriv_smooth, verbose=True)


        p3ds_flat = p3ds_optmized.reshape(n_points * n_joints, 3)

        reprojerr_flat = cgroup.reprojection_error(p3ds_flat, points_flat, mean=True)

        p3ds = p3ds_flat.reshape(n_points, n_joints, 3)
        reprojerr = reprojerr_flat.reshape(n_points, n_joints)


        ba_opt_additive = f"_{scale_smooth}_{scale_length}_{scale_length_weak}_" \
                          f"{reproj_error_threshold}_{reproj_loss}_{n_deriv_smooth}"


        # Ransac, Action ID (0, 1, 2), Additive ( True, False), (Fraction, cameras), score threshold, Reduced (True/False), ba paramters

        np.save(join(save_dir, f"poses_ba_{ransac}_{condition}_{score_threshold}_{reduced}"
                     +ba_opt_additive+".npy"), p3ds_optmized)
        np.save(join(save_dir, f"rep_errors_ba_{ransac}_{condition}_{score_threshold}_{reduced}"
                     +ba_opt_additive+".npy"), reprojerr)


def reduce_to_single_animal(pred_path, snapshot, condition, seq_start=0, seq_end=None, nb_markers=42, nb_individuals=2,
                            resize=1, nb_individuals_result=0, argmaxing=True):

    """

    :param pred_path:
    :param snapshot:
    :param condition:
    :param seq_start:
    :param seq_end:
    :param nb_markers:
    :param nb_individuals:
    :param resize: Do not resize as usually done another time in ba function
    :param nb_individuals_result:
    :param argmaxing:
    :return:
    """


    nb_col_markers = nb_markers*nb_individuals
    new_folder_name = "c2sa_" + f"{snapshot}"
    new_folder_path = join(pred_path, new_folder_name)


    try:
        os.mkdir(new_folder_path)
    except:
        print(f"Coversion folder already exists.")

    # Get all h5_files in that folder
    h5_files = os.listdir(pred_path)
    h5_files = [x for x in h5_files if '.h5' in x and str(snapshot) in x]

    h5_files = [x for x in h5_files if condition in x]

    # Create new index
    body_part_list = [str(x) for x in range(nb_col_markers)]
    body_part_list_extended = [[x, x, x] for x in body_part_list]
    body_part_list_extended = [item for sublist in body_part_list_extended for item in sublist]
    coord_list = []
    for i in range(nb_col_markers):
        coord_list.append('x')
        coord_list.append('y')
        coord_list.append('likelihood')
    scorer_list = []
    for i in range(coord_list.__len__()):
        scorer_list.append("LM")
    tuples_index = list(zip(scorer_list, body_part_list_extended, coord_list))
    index = pd.MultiIndex.from_tuples(tuples_index)
    index.set_names(["scorer", "bodyparts", "coords"])

    for h5_f in h5_files:
        print(f"File processd: {h5_f}")
        file_path = join(pred_path, h5_f)
        df = pd.read_hdf(file_path)

        # Reduce sequence
        df = df[seq_start:seq_end]

        # Drop Individuals and scorers level
        df.columns.droplevel()
        df.columns.droplevel()

        df.columns = index
        df.columns.names = ["scorer", "bodyparts", "coords"]

        # Resize Labels if they originate from resized videos
        columns = df.columns
        for frame in df.index:

            if nb_individuals_result == 1:

                for m in range(nb_markers):

                    likelihoods = np.zeros(shape=nb_individuals)

                    for j in range(nb_individuals):
                        likelihoods[j] = df.at[frame, columns[j * nb_markers * 3 + 3 * m + 2]]

                    # Replace Nans to 0
                    likelihoods = np.nan_to_num(likelihoods)

                    if argmaxing:
                        individual_pos = np.argmax(likelihoods)
                    else:
                        # individual pos is 0 only if this pos is not 0 else take the other
                        # which is in this case Hyde, that is also correct, normally this must match the individual
                        if likelihoods[0]:
                            individual_pos = 0
                        else:
                            individual_pos = 1
                            # disregard case where 2nd is also nan

                    for j in range(nb_individuals):

                        if j == 0:
                            df.at[frame, columns[3 * m]] = df.at[frame, columns[
                                3 * individual_pos * nb_markers + 3 * m]] * resize
                            df.at[frame, columns[3 * m + 1]] = df.at[frame, columns[
                                3 * individual_pos * nb_markers + 3 * m + 1]] * resize
                            df.at[frame, columns[3 * m + 2]] = df.at[frame, columns[
                                3 * individual_pos * nb_markers + 3 * m + 2]]
                        else:
                            df.at[frame, columns[3 * m + 3 * j * nb_markers]] = np.NAN
                            df.at[frame, columns[3 * m + 1 + 3 * j * nb_markers]] = np.NAN

            else:
                for i in range(nb_col_markers):
                    df.at[frame, columns[3 * i]] *= resize
                    df.at[frame, columns[3 * i + 1]] *= resize

        file_save = join(new_folder_path, h5_f)
        df.to_hdf(file_save, "df", format="table", mode="w")

    return new_folder_path
