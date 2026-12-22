import processing_functions
import numpy as np
from os.path import join

# Testing it with DLC
# train_dir = r"D:\Repositories\DANNCE\dannce\macaques\Benchmarking\Humans2"


calib_path = r"E:\Macaques\S1\Calibration_1\Vicon\to_anipose\calibration.toml"

vid_index = 0  # 1

pred_paths = [r"E:\Macaques\S1\Capture\Hyde\Fearful_Subm\1\processed\resized_2_False",
              r"E:\Macaques\S1\Capture\Hyde\Walk\1\processed\resized_2_benchmark",
              r"E:\Macaques\S1\Capture\Interaction\176\processed\resized_2_False"]

pred_dir = pred_paths[vid_index]
NB_INDIVIDUALS_LIST = [1, 1, 2]

individuals = NB_INDIVIDUALS_LIST[vid_index]  # 6
adds = [True]
#adds = [True]
PAN = False

NUM_CAMS = [1, 2, 3, 4, 6, 8]
KEYFRAMES = [15, 7, 14]
METHODS = [["single", "fraq", "fraq", "fraq", "fraq", "fraq"],["single","fraq", "fraq", "fraq", "fraq", "fraq", "fraq"], ["single", "fraq", "fraq", "fraq", "fraq", "fraq"]]
FRAQS = [[0, 1/5, 2/5, 3/5, 4/5, 5/5], [0, 2/7, 3/7, 4/7, 5/7, 6/7, 7/7], [0, 3/14, 6/14, 9/14, 12/14, 14/14]]


# 0 always refers to single
fraqs = FRAQS[vid_index]

# fraqs = [0, 1/5, 2/5, 3/5, 4/5, 5/5]



nb_markers = 42

marker_pairs = ((1, 2), (2, 4), (2, 5), (3, 4), (3, 5), (3, 6), (6, 9), (9, 10), (9,11), (9, 12), (12, 13), (13, 14),
                (13, 15), (14, 15), (14, 16), (15, 17), (16, 17), (17, 18), (17, 19), (16, 19), (19, 20),
                (12, 21), (21, 22),
                (21, 23), (22, 23), (22, 24), (23, 25), (24, 25), (25, 26), (25, 27), (24, 27), (27, 28),
                (12, 29),
                (29, 40), (40, 30),
 (40, 35),
 (30, 31),
 (31, 32),
 (32, 33),
 (32, 34),
 (35, 36),
 (36, 37),
 (37, 38),
 (37, 39),
 (40, 41),
 (41, 42))

# Create array of specific size and fill in the points
# and also the marker distances, per config
mean_dist_pc = -1 * np.ones(shape=(len(adds), len(fraqs), len(NUM_CAMS), individuals))
mean_std_pc = -1 * np.ones(shape=(len(adds), len(fraqs), len(NUM_CAMS), individuals))



cam_list = ['C', 'F', 'E', 'A', 'H', 'B', 'D', 'G']

ba = True
ransac = True
reducing_cams = True


scale_smooth = 4 # Alpha to increase temporal loss
scale_length = 2 # Alpha to increase fixed limb distance loss
scale_length_weak = 0.5
reproj_error_threshold = 15
reproj_loss = 'soft_l1'
n_deriv_smooth = 1



#scale_smooth_array = np.arange(0, 50, 5)#15)
#scale_length_array = np.arange(0, 50, 5)

scale_smooth_array = np.arange(4, 6, 3)
scale_length_array = np.arange(2, 3, 4)

scale_length_array = np.arange(0, 5, 0.5)
#scale_smooth_array = np.arange(0, 8, 0.5)
scale_smooth_array = np.arange(8, 12, 0.5)


scale_length_array = np.arange(0, 1, 2)
scale_smooth_array = np.arange(15, 16, 2)

#scale_length_array = np.arange(0, 1, 2)
#scale_smooth_array = np.arange(0, 1, 2)

for add_index, add in enumerate(adds):
    if add:
        reducing_to_first_animal = True
        tr_dir = r"D:\Training\DLC\Benchmarking\Macaques_additive"
    else:
        tr_dir = r"D:\Training\DLC\Benchmarking\Macaques"
        reducing_to_first_animal = False
    for fraq_index, fraq in enumerate(fraqs):
        for cam_index, num_cams in enumerate(NUM_CAMS):
            experiment_name = f"{vid_index}_{add}_{fraq:.3f}_{num_cams}"

            cur_dir = join(pred_dir, experiment_name)


            reduced_cams = None
            if reducing_cams:
                if num_cams < 2:
                    continue
                elif num_cams == NUM_CAMS[-1]: # already did this then, but usually interesting
                    reduced_cams = None
                else:
                    reduced_cams = cam_list[:num_cams]

            print(f"Processing {experiment_name}")

            if add:
                # Take the weights that remained

                try:
                    snapshot = processing_functions.get_iters_weights(tr_dir, experiment_name)
                except:

                    # check in folder for prediction of the condition...

                    # If there are more than one weight
                    # Check for evaluation results to resolve the issue
                    snapshot = processing_functions.get_best_snapshot(tr_dir, experiment_name)
            else:
                # Take best snapshot out of eval results
                snapshot = processing_functions.get_best_snapshot(tr_dir, experiment_name)

            print(snapshot)

            print(reduced_cams)


            if reducing_to_first_animal:
                new_folder_name = processing_functions.reduce_to_single_animal(pred_dir, snapshot, experiment_name, nb_individuals=individuals)


            if ba:

                for scale_smooth in scale_smooth_array:
                    for scale_length in scale_length_array:

                        anipose_opt_params = [scale_smooth, scale_length, scale_length_weak, reproj_error_threshold, reproj_loss,
                                              n_deriv_smooth]

                        # for ind in range(individuals):
                        processing_functions.process_predictions(pred_dir, experiment_name, calib_path, nb_markers=nb_markers,
                                                         nb_individuals=individuals, marker_pairs=marker_pairs,
                                                         ransac=ransac, ba=ba, snapshot=snapshot, PAN=PAN,
                                                         reduced_cams=reduced_cams, reducing_first_animal=reducing_to_first_animal,
                                                         anipose_opt_params=anipose_opt_params)

            else:
                # for ind in range(individuals):
                processing_functions.process_predictions(pred_dir, experiment_name, calib_path, nb_markers=nb_markers,
                                                         nb_individuals=individuals, marker_pairs=marker_pairs,
                                                         ransac=ransac, ba=ba, snapshot=snapshot, PAN=PAN,
                                                         reduced_cams=reduced_cams,
                                                         reducing_first_animal=reducing_to_first_animal)

