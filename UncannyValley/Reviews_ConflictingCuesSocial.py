import os
from os.path import join
import review_utils
import pandas as pd
from scipy.io import loadmat
import numpy as np
import h5py
import matplotlib.pyplot as plt
# Path to stimuli

base_path_stimuli = r"L:\OneDrive - UT Cloud\Shared\Animation_validation\Uncanny\Experiment\STIMULI"

save_path = r"L:\OneDrive - UT Cloud\Shared\Animation_validation\Uncanny\Experiment\ANALYSIS\reviews"
conflicting_cues_df = join(save_path, "conflictingcues_df.csv")

path_saliency_maps = r"L:\OneDrive - UT Cloud\Backups\PhD_Documents\Papers\MacAction - Paper\PaperFinal\PlosBiology\Review\General\SaliencyMaps\itti_koch_saliency_maps"
saliency_files = os.listdir(path_saliency_maps)

###
images_path = join(base_path_stimuli, "images")
videos_path = join(base_path_stimuli, "30fps_h264")

images = [x for x in os.listdir(images_path)]
videos = [x for x in os.listdir(videos_path) if '.mp4' in x]


### Load them in?
imgs = review_utils.load_images(images_path, images)
vids = review_utils.load_videos(videos_path, videos)




### Create a datatable
# Create dataframe
df_review = pd.DataFrame(columns=[
    "Edge_Count",
    "RMS",
    "Low_SF",
    "High_SF",
    "SF_Ratio",

    "Saliency_Peak",
    "Saliency_Entropy",
    "Salient_Area_50",
    "Salient_Area_65",
    "Salient_Area_80",

    "Action",
    "View",
    "Video",
    "Render"
])



actions = ["fear", "walk"]
renders = ["wireframe","gray", "color", "fur", "real"]
views = ["B", "C", "D", "E", "F", "G", "H"]
vid_conds = ['png', 'mp4']


iter = 0
for action_index, action in enumerate(actions):
    for view_index, view in enumerate(views):
        for dyn_index, dyn in enumerate(vid_conds):
            for rend_index, render in enumerate(renders):



                if dyn == 'png':
                    cond_string = f'lm_{action}_{view}_{render}'

                    stimulus_index = review_utils.find_index_by_substring(images, cond_string)


                    stimulus = imgs[stimulus_index]

                    # edges counted, and the density is just the number divided by the area
                    edge_count, edge_density = review_utils.compute_edge_count_image(stimulus)

                    rms = review_utils.compute_rms_image(stimulus)

                    low_sf, high_sf, sf_ratio = review_utils.compute_spatial_frequency_energy(stimulus)

                    ### Saliency

                    saliency_index = review_utils.find_index_by_substring(
                        saliency_files,
                        cond_string
                    )

                    saliency_fname = saliency_files[saliency_index]

                    salmap_path = join(path_saliency_maps, saliency_fname)

                    mat = loadmat(salmap_path)

                    smap = mat["bigMap"]

                    smap = review_utils.normalize_saliency_map(smap)

                    debug_saliency = False

                    if debug_saliency:
                        review_utils.plot_saliency_overlay(stimulus, smap)

                        plt.figure(figsize=(6, 5))
                        plt.imshow(smap, cmap="jet")
                        plt.colorbar()
                        plt.title(f"Saliency map: {cond_string}")
                        plt.axis("off")
                        plt.show()

                    sal_stats = review_utils.summarize_saliency_map(smap)

                    saliency_peak = sal_stats["saliency_peak"]
                    saliency_entropy = sal_stats["saliency_entropy"]
                    salient_area_50 = sal_stats["salient_area_ratio_50"]
                    salient_area_65 = sal_stats["salient_area_ratio_65"]
                    salient_area_80 = sal_stats["salient_area_ratio_80"]



                else:
                    cond_string = f'lummatch_{action}_{view}_{render}.mp4'

                    stimulus_index = review_utils.find_index_by_substring(videos, cond_string)

                    stimulus = vids[stimulus_index]

                    # Same here but across frames, mean
                    edge_count, edge_density = review_utils.compute_edge_count_video(stimulus)

                    rms = review_utils.compute_rms_video(stimulus)

                    low_sf, high_sf, sf_ratio = review_utils.compute_spatial_frequency_video(stimulus)

                    ### Saliency videos

                    saliency_index = review_utils.find_index_by_substring(
                        saliency_files,
                        cond_string[:-4]
                    )

                    saliency_fname = saliency_files[saliency_index]

                    salmap_path = join(path_saliency_maps, saliency_fname)

                    with h5py.File(salmap_path, "r") as f:
                        saliency_maps = np.array(f["saliency_video"])

                    # Normalize each frame independently
                    normalized_maps = []

                    for frame_map in saliency_maps:
                        frame_map = review_utils.normalize_saliency_map(frame_map)

                        normalized_maps.append(frame_map)

                    saliency_maps = np.stack(normalized_maps)


                    #saliency_maps = np.transpose(saliency_maps, (2, 0, 1))

                    sal_stats = review_utils.summarize_saliency_video(saliency_maps)

                    saliency_peak = sal_stats["saliency_peak"]
                    saliency_entropy = sal_stats["saliency_entropy"]
                    salient_area_50 = sal_stats["salient_area_ratio_50"]
                    salient_area_65 = sal_stats["salient_area_ratio_65"]
                    salient_area_80 = sal_stats["salient_area_ratio_80"]


                df_review.loc[len(df_review)] = [
                    edge_count,
                    rms,
                    low_sf,
                    high_sf,
                    sf_ratio,

                    saliency_peak,
                    saliency_entropy,
                    salient_area_50,
                    salient_area_65,
                    salient_area_80,

                    action,
                    view,
                    dyn,
                    render
                ]

                iter +=1
                print(iter)


### Write the dataframe to file

df_review.to_csv(conflicting_cues_df)

0





